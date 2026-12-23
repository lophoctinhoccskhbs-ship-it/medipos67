"""Async AI client supporting Google Gemini and OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import base64
import logging
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import aiohttp

_LOGGER = logging.getLogger("zalo_ai_bot.ai")

FAILOVER_STATUS_CODES = {401, 403, 404, 429, 500, 502, 503, 504}

DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI thông minh, thân thiện và hữu ích trên Zalo. "
    "Trả lời chính xác, tự nhiên, ngắn gọn, dễ đọc bằng tiếng Việt "
    "(hoặc theo ngôn ngữ người dùng hỏi). Không dùng bảng Markdown phức tạp."
)

IMAGE_PROMPT_SYSTEM = (
    "You are an expert AI image prompt engineer. Convert the user's request "
    "(which may be in Vietnamese or any language) into a vivid, concise English "
    "prompt suitable for an AI image generator. Preserve any exact brand names "
    "or text requested in quotes. Output ONLY the English prompt, no explanations."
)


@dataclass(slots=True)
class GeneratedImage:
    """Result of an AI image generation request."""

    image_bytes: bytes
    mime_type: str = "image/jpeg"
    source_url: str | None = None
    revised_prompt: str = ""


class AIClientError(Exception):
    """Raised when an AI provider call fails."""


class AIClient:
    """Conversational AI client with per-chat rolling history, key failover, and image generation."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        provider: str,
        api_key: str | list[str],
        model: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        openai_base_url: str = "https://api.openai.com/v1",
        max_history_turns: int = 10,
        timeout: int = 60,
        image_provider: str = "pollinations",
        image_model: str = "gemini-2.5-flash-image",
    ) -> None:
        self._session = session
        self.provider = provider.strip().lower()
        if isinstance(api_key, str):
            raw_keys = [k.strip() for k in api_key.split(",") if k.strip()]
        else:
            raw_keys = [k.strip() for k in api_key if k and k.strip()]
        self._api_keys: list[str] = raw_keys or [""]
        self._key_index: int = 0
        self.model = model.strip()
        self.system_prompt = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
        self._openai_base_url = openai_base_url.rstrip("/")
        self._max_messages = max(0, max_history_turns) * 2
        self._timeout = timeout
        self.image_provider = image_provider.strip().lower() or "pollinations"
        self.image_model = image_model.strip() or "gemini-2.5-flash-image"
        self._histories: dict[str, deque[dict[str, str]]] = defaultdict(
            lambda: deque(maxlen=self._max_messages or None)
        )

    @property
    def key_count(self) -> int:
        return len(self._api_keys)

    @property
    def current_key_number(self) -> int:
        return self._key_index + 1

    async def _post_gemini_with_failover(
        self, model: str, payload: dict[str, Any], timeout: int
    ) -> dict[str, Any]:
        """POST to Gemini generateContent, failing over across configured API keys."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        total = len(self._api_keys)
        last_error: str = "Unknown error"

        for attempt in range(total):
            idx = (self._key_index + attempt) % total
            key = self._api_keys[idx]
            try:
                async with asyncio.timeout(timeout):
                    async with self._session.post(
                        url, params={"key": key}, json=payload
                    ) as resp:
                        data = await resp.json(content_type=None)
                        if resp.status < 400:
                            if idx != self._key_index:
                                _LOGGER.info(
                                    "Đã chuyển sang Gemini API key #%d/%d thành công.",
                                    idx + 1,
                                    total,
                                )
                                self._key_index = idx
                            return data if isinstance(data, dict) else {}

                        err_msg = (
                            data.get("error", {}).get("message")
                            if isinstance(data, dict)
                            else f"HTTP {resp.status}"
                        )
                        last_error = f"Gemini API error ({resp.status}): {err_msg}"
                        if resp.status in FAILOVER_STATUS_CODES and attempt + 1 < total:
                            next_idx = (idx + 1) % total
                            _LOGGER.warning(
                                "Gemini API key #%d/%d lỗi HTTP %d (%s) -> thử key #%d/%d...",
                                idx + 1,
                                total,
                                resp.status,
                                str(err_msg)[:120],
                                next_idx + 1,
                                total,
                            )
                            continue
                        raise AIClientError(last_error)
            except AIClientError:
                raise
            except (TimeoutError, aiohttp.ClientError, ValueError) as err:
                last_error = f"Failed to call Gemini API: {err}"
                if attempt + 1 < total:
                    _LOGGER.warning(
                        "Gemini API key #%d/%d gặp lỗi kết nối (%s) -> thử key tiếp theo...",
                        idx + 1,
                        total,
                        err,
                    )
                    continue
                raise AIClientError(last_error) from err

        raise AIClientError(last_error)

    async def _post_openai_with_failover(
        self, endpoint_path: str, payload: dict[str, Any], timeout: int
    ) -> dict[str, Any]:
        """POST to an OpenAI-compatible endpoint, failing over across configured API keys."""
        url = f"{self._openai_base_url}/{endpoint_path.lstrip('/')}"
        total = len(self._api_keys)
        last_error: str = "Unknown error"

        for attempt in range(total):
            idx = (self._key_index + attempt) % total
            key = self._api_keys[idx]
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            try:
                async with asyncio.timeout(timeout):
                    async with self._session.post(
                        url, headers=headers, json=payload
                    ) as resp:
                        data = await resp.json(content_type=None)
                        if resp.status < 400:
                            if idx != self._key_index:
                                _LOGGER.info(
                                    "Đã chuyển sang OpenAI API key #%d/%d thành công.",
                                    idx + 1,
                                    total,
                                )
                                self._key_index = idx
                            return data if isinstance(data, dict) else {}

                        err_msg = (
                            data.get("error", {}).get("message")
                            if isinstance(data, dict)
                            else f"HTTP {resp.status}"
                        )
                        last_error = f"OpenAI API error ({resp.status}): {err_msg}"
                        if resp.status in FAILOVER_STATUS_CODES and attempt + 1 < total:
                            next_idx = (idx + 1) % total
                            _LOGGER.warning(
                                "OpenAI API key #%d/%d lỗi HTTP %d (%s) -> thử key #%d/%d...",
                                idx + 1,
                                total,
                                resp.status,
                                str(err_msg)[:120],
                                next_idx + 1,
                                total,
                            )
                            continue
                        raise AIClientError(last_error)
            except AIClientError:
                raise
            except (TimeoutError, aiohttp.ClientError, ValueError) as err:
                last_error = f"Failed to call OpenAI API: {err}"
                if attempt + 1 < total:
                    _LOGGER.warning(
                        "OpenAI API key #%d/%d gặp lỗi kết nối (%s) -> thử key tiếp theo...",
                        idx + 1,
                        total,
                        err,
                    )
                    continue
                raise AIClientError(last_error) from err

        raise AIClientError(last_error)

    def reset_history(self, chat_id: str) -> None:
        """Clear conversation history for a chat."""
        self._histories.pop(chat_id, None)

    async def ask(self, chat_id: str, user_text: str) -> str:
        """Send a user message with chat history and return the AI reply."""
        history = list(self._histories[chat_id]) if self._max_messages > 0 else []

        if self.provider == "gemini":
            reply = await self._ask_gemini(history, user_text)
        elif self.provider == "openai":
            reply = await self._ask_openai(history, user_text)
        else:
            raise AIClientError(
                f"Unsupported AI_PROVIDER '{self.provider}'. Use 'gemini' or 'openai'."
            )

        reply = reply.strip()
        if not reply:
            raise AIClientError("AI returned an empty response.")

        if self._max_messages > 0:
            self._histories[chat_id].append({"role": "user", "content": user_text})
            self._histories[chat_id].append({"role": "assistant", "content": reply})

        return reply

    async def ask_with_image(
        self,
        chat_id: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        caption: str = "",
    ) -> str:
        """Analyze or answer a question about an incoming photo."""
        prompt = caption.strip() or (
            "Hãy xem bức ảnh này: nếu trong ảnh có câu hỏi, bài tập, chữ viết "
            "hoặc thông tin cần giải thích thì hãy đọc và trả lời đầy đủ, rõ ràng; "
            "nếu là ảnh thông thường thì mô tả ngắn gọn và nhận xét hữu ích bằng tiếng Việt."
        )
        history = list(self._histories[chat_id]) if self._max_messages > 0 else []
        b64_data = base64.b64encode(image_bytes).decode("ascii")

        if self.provider == "gemini":
            contents: list[dict[str, Any]] = []
            for turn in history:
                role = "model" if turn["role"] == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": turn["content"]}]})
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": mime_type, "data": b64_data}},
                    ],
                }
            )
            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": self.system_prompt}]},
                "contents": contents,
            }
            data = await self._post_gemini_with_failover(
                self.model, payload, timeout=self._timeout
            )
            try:
                parts = data["candidates"][0]["content"]["parts"]
                reply = "".join(
                    p.get("text", "") for p in parts if not p.get("thought")
                ).strip()
            except (KeyError, IndexError, TypeError) as err:
                raise AIClientError(f"Unexpected Gemini vision response: {data}") from err
        elif self.provider == "openai":
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self.system_prompt},
                *history,
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64_data}"},
                        },
                    ],
                },
            ]
            payload = {"model": self.model, "messages": messages}
            data = await self._post_openai_with_failover(
                "chat/completions", payload, timeout=self._timeout
            )
            try:
                reply = str(data["choices"][0]["message"]["content"]).strip()
            except (KeyError, IndexError, TypeError) as err:
                raise AIClientError(f"Unexpected OpenAI vision response: {data}") from err
        else:
            raise AIClientError(
                f"Unsupported AI_PROVIDER '{self.provider}'. Use 'gemini' or 'openai'."
            )

        if not reply:
            raise AIClientError("AI returned an empty vision response.")

        if self._max_messages > 0:
            history_note = f"[Người dùng gửi ảnh] {caption.strip()}" if caption.strip() else "[Người dùng gửi một bức ảnh]"
            self._histories[chat_id].append({"role": "user", "content": history_note})
            self._histories[chat_id].append({"role": "assistant", "content": reply})

        return reply

    async def _ask_gemini(
        self, history: list[dict[str, str]], user_text: str
    ) -> str:
        contents: list[dict[str, Any]] = []
        for turn in history:
            role = "model" if turn["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": turn["content"]}]})
        contents.append({"role": "user", "parts": [{"text": user_text}]})

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": self.system_prompt}]},
            "contents": contents,
        }

        data = await self._post_gemini_with_failover(
            self.model, payload, timeout=self._timeout
        )

        try:
            candidates = data.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            return "".join(
                part.get("text", "")
                for part in parts
                if not part.get("thought")
            )
        except (KeyError, IndexError, TypeError) as err:
            raise AIClientError(f"Unexpected Gemini response format: {data}") from err

    async def _ask_openai(
        self, history: list[dict[str, str]], user_text: str
    ) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            *history,
            {"role": "user", "content": user_text},
        ]
        payload = {
            "model": self.model,
            "messages": messages,
        }
        data = await self._post_openai_with_failover(
            "chat/completions", payload, timeout=self._timeout
        )

        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as err:
            raise AIClientError(f"Unexpected OpenAI response format: {data}") from err

    async def enhance_image_prompt(self, user_prompt: str) -> str:
        """Translate and enrich a Vietnamese/freeform image prompt into English."""
        try:
            if self.provider == "gemini":
                payload = {
                    "systemInstruction": {"parts": [{"text": IMAGE_PROMPT_SYSTEM}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                }
                data = await self._post_gemini_with_failover(
                    self.model, payload, timeout=20
                )
                parts = data["candidates"][0]["content"]["parts"]
                enhanced = "".join(
                    p.get("text", "") for p in parts if not p.get("thought")
                ).strip()
                if enhanced:
                    return enhanced
            elif self.provider == "openai":
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": IMAGE_PROMPT_SYSTEM},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                data = await self._post_openai_with_failover(
                    "chat/completions", payload, timeout=20
                )
                enhanced = str(data["choices"][0]["message"]["content"]).strip()
                if enhanced:
                    return enhanced
        except Exception:  # pylint: disable=broad-except
            pass
        return user_prompt

    async def generate_image(self, prompt: str) -> GeneratedImage:
        """Generate an image using the configured image_provider."""
        enhanced_prompt = await self.enhance_image_prompt(prompt)

        if self.image_provider == "gemini":
            return await self._generate_gemini_image(enhanced_prompt)
        if self.image_provider == "openai":
            return await self._generate_openai_image(enhanced_prompt)
        if self.image_provider == "auto":
            try:
                return await self._generate_gemini_image(enhanced_prompt)
            except AIClientError:
                return await self._generate_pollinations(enhanced_prompt)
        return await self._generate_pollinations(enhanced_prompt)

    async def _generate_pollinations(self, prompt: str) -> GeneratedImage:
        encoded = quote(prompt[:800], safe="")
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; ZaloAIBot/1.0)",
            "Accept": "image/*,*/*;q=0.8",
        }
        attempts = [(1024, 1024, 60), (768, 768, 60)]
        last_err: str = "Unknown error"

        for idx, (width, height, req_timeout) in enumerate(attempts, start=1):
            seed = random.randint(1, 999_999_999)
            url = (
                f"https://image.pollinations.ai/prompt/{encoded}"
                f"?width={width}&height={height}&nologo=true&seed={seed}"
            )
            try:
                async with asyncio.timeout(req_timeout):
                    async with self._session.get(url, headers=headers) as resp:
                        if resp.status >= 400:
                            last_err = f"Pollinations image API error ({resp.status})"
                            _LOGGER.warning("Pollinations lần %d lỗi: %s", idx, last_err)
                            continue
                        image_bytes = await resp.read()
                        content_type = resp.headers.get("Content-Type", "image/jpeg").split(";")[0]
                        if image_bytes and content_type.startswith("image/"):
                            return GeneratedImage(
                                image_bytes=image_bytes,
                                mime_type=content_type,
                                source_url=url,
                                revised_prompt=prompt,
                            )
                        last_err = f"Pollinations returned non-image ({content_type})"
            except (TimeoutError, aiohttp.ClientError) as err:
                last_err = f"Failed to generate image via Pollinations: {err}"
                _LOGGER.warning("Pollinations lần %d lỗi: %s", idx, err)

        raise AIClientError(last_err)

    async def _generate_gemini_image(self, prompt: str) -> GeneratedImage:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        }
        data = await self._post_gemini_with_failover(
            self.image_model, payload, timeout=max(self._timeout, 90)
        )

        try:
            parts = data["candidates"][0]["content"]["parts"]
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    raw = base64.b64decode(inline["data"])
                    mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                    return GeneratedImage(
                        image_bytes=raw,
                        mime_type=mime,
                        revised_prompt=prompt,
                    )
        except (KeyError, IndexError, TypeError, ValueError) as err:
            raise AIClientError(f"Unexpected Gemini Image response: {err}") from err

        raise AIClientError("Gemini did not return any image in the response.")

    async def _generate_openai_image(self, prompt: str) -> GeneratedImage:
        payload = {
            "model": self.image_model or "gpt-image-1",
            "prompt": prompt,
            "size": "1024x1024",
            "response_format": "b64_json",
        }
        data = await self._post_openai_with_failover(
            "images/generations", payload, timeout=max(self._timeout, 90)
        )

        try:
            item = data["data"][0]
            if item.get("b64_json"):
                return GeneratedImage(
                    image_bytes=base64.b64decode(item["b64_json"]),
                    mime_type="image/png",
                    revised_prompt=item.get("revised_prompt") or prompt,
                )
            if item.get("url"):
                async with self._session.get(item["url"]) as img_resp:
                    return GeneratedImage(
                        image_bytes=await img_resp.read(),
                        mime_type="image/png",
                        source_url=item["url"],
                        revised_prompt=item.get("revised_prompt") or prompt,
                    )
        except (KeyError, IndexError, TypeError, ValueError) as err:
            raise AIClientError(f"Unexpected OpenAI Image response: {err}") from err

        raise AIClientError("OpenAI did not return any image.")
