"""Standalone Zalo AI Bot — listens via getUpdates and replies to any question using AI."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import signal
import sys
from collections import defaultdict, deque
from pathlib import Path

import aiohttp
from aiohttp import web
from dotenv import load_dotenv

from ai_client import AIClient, AIClientError, DEFAULT_SYSTEM_PROMPT
from zalo_client import (
    IncomingMessage,
    ZaloBotApiClient,
    ZaloBotApiError,
    ZaloBotAuthError,
    ZaloBotConnectionError,
    ZaloBotError,
    parse_incoming_messages,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_LOGGER = logging.getLogger("zalo_ai_bot")

HELP_TEXT = (
    "Xin chào! Mình là trợ lý AI trên Zalo.\n"
    "Bạn cứ nhắn bất kỳ câu hỏi nào hoặc gửi ảnh (kèm câu hỏi nếu muốn), mình sẽ trả lời ngay.\n\n"
    "Tính năng & lệnh hỗ trợ:\n"
    "- Hỏi bằng ảnh: gửi thẳng ảnh cho bot (giải bài tập, đọc chữ, nhận diện, mô tả ảnh)\n"
    "- Tạo ảnh / logo: nhắn \"tạo ảnh ...\", \"vẽ ...\", \"tạo logo ...\" hoặc dùng lệnh /img <mô tả>\n"
    "- /reset hoặc /new: Xóa lịch sử hội thoại để bắt đầu chủ đề mới\n"
    "- /help: Xem hướng dẫn"
)

_IMAGE_CMD_RE = re.compile(
    r"^/(?:img|image|anh|ve|logo|draw)(?:\s+([\s\S]+))?$",
    re.IGNORECASE,
)
_IMAGE_NATURAL_RE = re.compile(
    r"^(?:(?:hãy|giúp\s+(?:tôi|mình|em)|làm\s+ơn|nhờ\s+(?:bạn|bot))\s+)?"
    r"(?:"
    r"(?:tạo|vẽ|thiết\s+kế|sinh)\s+(?:giúp\s+)?(?:cho\s+(?:tôi|mình|em|anh|chị)\s+)?"
    r"(?:(?:một|1)\s+)?(?:bức\s+)?(?:ảnh|hình\s+ảnh|hình|tranh|logo|avatar|poster|banner)\b[\s,:;-]*(.+)"
    r"|(?:vẽ)\s+(?:giúp\s+)?(?:cho\s+(?:tôi|mình|em|anh|chị)\s+)?(.+)"
    r"|(?:draw|generate\s+(?:an?\s+)?image|create\s+(?:an?\s+)?(?:image|logo))\s+(.+)"
    r")$",
    re.IGNORECASE | re.DOTALL,
)


def extract_image_prompt(text: str) -> str | None:
    """Return the image prompt if the message asks to generate an image, else None."""
    cleaned = text.strip()
    cmd_match = _IMAGE_CMD_RE.match(cleaned)
    if cmd_match:
        return (cmd_match.group(1) or "").strip()

    nat_match = _IMAGE_NATURAL_RE.match(cleaned)
    if nat_match:
        # Keep the full request (e.g. "tạo logo quán cà phê") so style words like "logo" aren't lost
        return cleaned
    return None


def strip_bot_mention(text: str, bot_names: list[str]) -> str:
    """Remove leading @bot mentions (commonly added in Zalo group chats)."""
    cleaned = text.strip()
    for name in bot_names:
        if not name:
            continue
        pattern = rf"^@{re.escape(name)}\b[\s,:;-]*"
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


class ZaloAIBot:
    """Long-polling Zalo Bot that routes questions to an AI provider."""

    def __init__(
        self,
        zalo: ZaloBotApiClient,
        ai: AIClient,
        poll_timeout: int = 30,
        parse_mode: str | None = None,
    ) -> None:
        self.zalo = zalo
        self.ai = ai
        self.poll_timeout = poll_timeout
        self.parse_mode = parse_mode or None
        self.bot_id: str | None = None
        self.bot_names: list[str] = []
        self._seen_ids: deque[str] = deque(maxlen=1000)
        self._seen_set: set[str] = set()
        self._chat_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._stop_event = asyncio.Event()

    def stop(self) -> None:
        """Signal the polling loop to stop gracefully."""
        self._stop_event.set()

    def _mark_seen(self, message_id: str) -> bool:
        """Return True if message_id is new, False if already processed."""
        if message_id in self._seen_set:
            return False
        if len(self._seen_ids) == self._seen_ids.maxlen:
            oldest = self._seen_ids.popleft()
            self._seen_set.discard(oldest)
        self._seen_ids.append(message_id)
        self._seen_set.add(message_id)
        return True

    async def handle_message(self, msg: IncomingMessage) -> None:
        """Process a single incoming Zalo text or photo message and send the AI reply."""
        if not self._mark_seen(msg.message_id):
            return

        cleaned_text = strip_bot_mention(msg.text, self.bot_names) if msg.text else ""
        if not cleaned_text and not msg.photo_url:
            return

        sender_label = msg.sender_name or msg.sender_id or "user"
        if msg.photo_url:
            _LOGGER.info(
                "Ảnh mới [%s] từ %s (caption=%r)",
                msg.chat_id,
                sender_label,
                cleaned_text[:80],
            )
            lock = self._chat_locks[msg.chat_id]
            async with lock:
                await self._handle_incoming_photo(msg.chat_id, msg.photo_url, cleaned_text)
            return

        _LOGGER.info(
            "Tin nhắn mới [%s] từ %s: %s",
            msg.chat_id,
            sender_label,
            cleaned_text[:120],
        )

        lock = self._chat_locks[msg.chat_id]
        async with lock:
            cmd = cleaned_text.lower().split()[0]
            if cmd in ("/start", "/help"):
                await self._safe_send(msg.chat_id, HELP_TEXT)
                return
            if cmd in ("/reset", "/new"):
                self.ai.reset_history(msg.chat_id)
                await self._safe_send(
                    msg.chat_id,
                    "Đã xóa lịch sử trò chuyện. Bạn muốn hỏi gì tiếp theo?",
                )
                return

            image_prompt = extract_image_prompt(cleaned_text)
            if image_prompt is not None:
                if not image_prompt:
                    await self._safe_send(
                        msg.chat_id,
                        "Bạn hãy nhập mô tả ảnh sau lệnh nhé. Ví dụ:\n/img logo quán cà phê tối giản màu nâu kem",
                    )
                    return
                await self._handle_image_request(msg.chat_id, image_prompt)
                return

            await self.zalo.send_chat_action(msg.chat_id, "typing")
            try:
                reply = await self.ai.ask(msg.chat_id, cleaned_text)
            except AIClientError as err:
                _LOGGER.error("Lỗi gọi AI API: %s", err)
                await self._safe_send(
                    msg.chat_id,
                    "Xin lỗi, hệ thống AI đang gặp sự cố tạm thời. Bạn vui lòng thử lại sau nhé!",
                )
                return

            await self._safe_send(msg.chat_id, reply)

    async def _handle_incoming_photo(
        self, chat_id: str, photo_url: str, caption: str
    ) -> None:
        await self.zalo.send_chat_action(chat_id, "typing")
        try:
            image_bytes, mime_type = await self.zalo.download_file(photo_url)
        except ZaloBotError as err:
            _LOGGER.error("Không thể tải ảnh từ Zalo (%s): %s", photo_url, err)
            await self._safe_send(
                chat_id,
                "Xin lỗi, mình không tải được ảnh bạn vừa gửi. Bạn thử gửi lại nhé!",
            )
            return

        try:
            reply = await self.ai.ask_with_image(
                chat_id=chat_id,
                image_bytes=image_bytes,
                mime_type=mime_type,
                caption=caption,
            )
        except AIClientError as err:
            _LOGGER.error("Lỗi phân tích ảnh AI: %s", err)
            await self._safe_send(
                chat_id,
                "Xin lỗi, hệ thống AI đang gặp sự cố khi xem ảnh. Bạn thử lại sau nhé!",
            )
            return

        await self._safe_send(chat_id, reply)

    async def _handle_image_request(self, chat_id: str, prompt: str) -> None:
        await self._safe_send(chat_id, "🎨 Đang tạo ảnh, bạn chờ vài giây nhé...")
        try:
            generated = await self.ai.generate_image(prompt)
        except AIClientError as err:
            _LOGGER.error("Lỗi tạo ảnh AI: %s", err)
            await self._safe_send(
                chat_id,
                "Xin lỗi, hiện chưa thể tạo ảnh lúc này. Bạn thử lại sau ít phút nhé!",
            )
            return

        ext = "png" if "png" in generated.mime_type else "jpg"
        caption = f"🖼️ Ảnh theo yêu cầu: {prompt[:180]}"
        try:
            await self.zalo.send_photo_bytes(
                chat_id=chat_id,
                image_bytes=generated.image_bytes,
                filename=f"ai_image.{ext}",
                caption=caption,
                content_type=generated.mime_type,
            )
            _LOGGER.info(
                "Đã gửi ảnh [%s] (%d bytes, %s)",
                chat_id,
                len(generated.image_bytes),
                generated.mime_type,
            )
        except ZaloBotError as err:
            _LOGGER.warning("Upload ảnh thất bại (%s), thử gửi bằng URL...", err)
            if generated.source_url:
                try:
                    await self.zalo.send_photo_url(
                        chat_id=chat_id,
                        photo_url=generated.source_url,
                        caption=caption,
                    )
                    _LOGGER.info("Đã gửi ảnh qua URL [%s]", chat_id)
                    return
                except ZaloBotError as url_err:
                    _LOGGER.error("Gửi ảnh qua URL cũng thất bại: %s", url_err)
            await self._safe_send(
                chat_id,
                "Đã tạo xong ảnh nhưng gửi lên Zalo bị lỗi. Bạn thử lại nhé!",
            )

    async def _safe_send(self, chat_id: str, text: str) -> None:
        try:
            await self.zalo.send_message(
                chat_id=chat_id, text=text, parse_mode=self.parse_mode
            )
            _LOGGER.info("Đã trả lời [%s] (%d ký tự)", chat_id, len(text))
        except ZaloBotError as err:
            _LOGGER.error("Không thể gửi tin nhắn tới %s: %s", chat_id, err)

    def _spawn_handler(self, msg: IncomingMessage) -> None:
        task = asyncio.create_task(self.handle_message(msg))
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)

    async def run(self) -> None:
        """Validate bot token and start the long-polling loop."""
        bot_info = await self.zalo.get_me()
        self.bot_id = str(bot_info.get("id") or "")
        self.bot_names = [
            str(bot_info.get("display_name") or "").strip(),
            str(bot_info.get("account_name") or "").strip(),
        ]
        _LOGGER.info(
            "Bot đã sẵn sàng: %s (%s) | ID: %s | AI: %s (%s, %d key) | Image: %s",
            bot_info.get("display_name") or "Zalo Bot",
            bot_info.get("account_name") or "",
            self.bot_id,
            self.ai.provider,
            self.ai.model,
            self.ai.key_count,
            self.ai.image_provider,
        )
        _LOGGER.info("Đang lắng nghe tin nhắn Zalo... (Nhấn Ctrl+C để dừng)")

        offset: int | None = None
        backoff = 2

        while not self._stop_event.is_set():
            try:
                raw_updates = await self.zalo.get_updates(
                    timeout=self.poll_timeout, offset=offset
                )
                backoff = 2
            except ZaloBotAuthError as err:
                _LOGGER.error("Bot Token không hợp lệ: %s", err)
                raise
            except ZaloBotApiError as err:
                if "webhook" in str(err).lower():
                    _LOGGER.warning(
                        "Phát hiện Webhook đang bật, tự động tắt webhook để dùng getUpdates..."
                    )
                    try:
                        await self.zalo.delete_webhook()
                        _LOGGER.info("Đã tắt webhook thành công.")
                    except ZaloBotError as del_err:
                        _LOGGER.error("Không thể tắt webhook: %s", del_err)
                        await asyncio.sleep(backoff)
                else:
                    _LOGGER.warning("Lỗi Zalo API khi poll: %s", err)
                    await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            except ZaloBotConnectionError as err:
                _LOGGER.warning("Mất kết nối tạm thời (%s), thử lại sau %ds...", err, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue

            if not raw_updates:
                continue

            messages = parse_incoming_messages(raw_updates, bot_id=self.bot_id)
            for msg in messages:
                if msg.update_id is not None:
                    offset = max(offset or 0, msg.update_id + 1)
                self._spawn_handler(msg)

        if self._active_tasks:
            _LOGGER.info("Đang hoàn tất %d tác vụ đang xử lý...", len(self._active_tasks))
            await asyncio.gather(*self._active_tasks, return_exceptions=True)


def _load_config() -> dict[str, str]:
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)

    bot_token = os.getenv("ZALO_BOT_TOKEN", "").strip()
    if not bot_token:
        _LOGGER.error("Thiếu ZALO_BOT_TOKEN trong file .env")
        sys.exit(1)

    provider = os.getenv("AI_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        raw_keys = os.getenv("GEMINI_API_KEYS", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
        api_key = raw_keys
        default_model = "gemini-3.5-flash-lite"
        key_name = "GEMINI_API_KEYS"
        hint = "Lấy miễn phí tại https://aistudio.google.com/apikey"
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEYS", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
        default_model = "gpt-4o-mini"
        key_name = "OPENAI_API_KEYS"
        hint = "Lấy tại https://platform.openai.com/api-keys (hoặc dùng Groq/DeepSeek/OpenRouter)"
    else:
        _LOGGER.error("AI_PROVIDER='%s' không hợp lệ. Chỉ hỗ trợ 'gemini' hoặc 'openai'.", provider)
        sys.exit(1)

    if not api_key or api_key.startswith("PASTE_"):
        _LOGGER.error(
            "Chưa cấu hình %s trong file .env!\n  -> Mở file %s và điền %s (%s).",
            key_name,
            env_path,
            key_name,
            hint,
        )
        sys.exit(1)

    return {
        "bot_token": bot_token,
        "provider": provider,
        "api_key": api_key,
        "model": os.getenv("AI_MODEL", "").strip() or default_model,
        "openai_base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
        "system_prompt": os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT).strip(),
        "poll_timeout": os.getenv("POLL_TIMEOUT", "30").strip(),
        "max_history_turns": os.getenv("MAX_HISTORY_TURNS", "10").strip(),
        "parse_mode": os.getenv("ZALO_PARSE_MODE", "").strip(),
        "image_provider": os.getenv("IMAGE_PROVIDER", "pollinations").strip(),
        "image_model": os.getenv("IMAGE_MODEL", "gemini-2.5-flash-image").strip(),
        "port": os.getenv("PORT", "").strip(),
    }


async def _start_health_server(port: int, bot: ZaloAIBot) -> web.AppRunner:
    """Start a lightweight HTTP healthcheck server (required for Render Web Service)."""
    app = web.Application()

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "bot_id": bot.bot_id,
                "ai_provider": bot.ai.provider,
                "ai_model": bot.ai.model,
                "active_key": f"{bot.ai.current_key_number}/{bot.ai.key_count}",
                "image_provider": bot.ai.image_provider,
            }
        )

    app.router.add_get("/", handle_health)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/healthz", handle_health)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    _LOGGER.info("HTTP healthcheck server đang mở tại http://0.0.0.0:%d/health", port)
    return runner


async def main() -> None:
    """Application entrypoint."""
    cfg = _load_config()

    async with aiohttp.ClientSession() as session:
        zalo = ZaloBotApiClient(session, cfg["bot_token"])
        ai = AIClient(
            session=session,
            provider=cfg["provider"],
            api_key=cfg["api_key"],
            model=cfg["model"],
            system_prompt=cfg["system_prompt"],
            openai_base_url=cfg["openai_base_url"],
            max_history_turns=int(cfg["max_history_turns"]),
            image_provider=cfg["image_provider"],
            image_model=cfg["image_model"],
        )
        bot = ZaloAIBot(
            zalo=zalo,
            ai=ai,
            poll_timeout=int(cfg["poll_timeout"]),
            parse_mode=cfg["parse_mode"] or None,
        )

        health_runner: web.AppRunner | None = None
        if cfg["port"].isdigit():
            health_runner = await _start_health_server(int(cfg["port"]), bot)

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, bot.stop)
            except NotImplementedError:
                # Windows event loop does not implement add_signal_handler
                pass

        try:
            await bot.run()
        except KeyboardInterrupt:
            bot.stop()
            _LOGGER.info("Đã dừng bot.")
        finally:
            if health_runner is not None:
                await health_runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nĐã dừng Zalo AI Bot.")
