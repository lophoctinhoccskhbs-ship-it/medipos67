"""Async API client for Zalo Bot Platform (https://bot.zaloplatforms.com/docs/)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import aiohttp

API_BASE_URL = "https://bot-api.zaloplatforms.com"
DEFAULT_TIMEOUT = 15
MAX_TEXT_LENGTH = 2000


class ZaloBotError(Exception):
    """Base exception for Zalo Bot errors."""


class ZaloBotConnectionError(ZaloBotError):
    """Raised when connecting to Zalo Bot API fails."""


class ZaloBotAuthError(ZaloBotError):
    """Raised when the bot token is invalid or unauthorized."""


class ZaloBotApiError(ZaloBotError):
    """Raised when Zalo Bot API returns ok=false or an HTTP error."""

    def __init__(self, message: str, error_code: int | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(slots=True)
class IncomingMessage:
    """Normalized incoming text or image message from Zalo Bot Platform."""

    message_id: str
    chat_id: str
    text: str = ""
    photo_url: str = ""
    chat_type: str = ""
    sender_id: str = ""
    sender_name: str = ""
    update_id: int | None = None


def _extract_photo_url(msg: dict[str, Any]) -> str:
    """Extract an image URL from a Zalo message dict."""
    for key in ("photo_url", "image_url", "photo", "url"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip().startswith(("http://", "https://")):
            return val.strip()

    attachments = msg.get("attachments")
    if isinstance(attachments, list):
        for att in attachments:
            if not isinstance(att, dict):
                continue
            payload = att.get("payload") if isinstance(att.get("payload"), dict) else {}
            for candidate in (payload.get("url"), att.get("url"), payload.get("thumbnail")):
                if isinstance(candidate, str) and candidate.strip().startswith(("http://", "https://")):
                    return candidate.strip()
    return ""


def split_message(text: str, limit: int = MAX_TEXT_LENGTH) -> list[str]:
    """Split a message into chunks of at most `limit` characters."""
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit + 1)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, limit + 1)
        if split_at <= 0:
            split_at = limit
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return [c for c in chunks if c]


def parse_incoming_messages(
    result: Any, bot_id: str | None = None
) -> list[IncomingMessage]:
    """Extract normalized text messages from a `getUpdates` result payload."""
    if not result:
        return []

    if isinstance(result, dict) and isinstance(result.get("updates"), list):
        items = result["updates"]
    elif isinstance(result, list):
        items = result
    elif isinstance(result, dict):
        items = [result]
    else:
        return []

    messages: list[IncomingMessage] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        event_name = str(item.get("event_name") or "")
        # If event_name is present, only handle message events (text, image, etc.)
        if event_name and "message" not in event_name and "text" not in event_name and "image" not in event_name:
            continue

        msg = item.get("message")
        if not isinstance(msg, dict):
            msg = item

        raw_text = msg.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            raw_text = msg.get("caption")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        photo_url = _extract_photo_url(msg)

        if not text and not photo_url:
            continue

        chat = msg.get("chat") if isinstance(msg.get("chat"), dict) else {}
        sender = (
            msg.get("from")
            if isinstance(msg.get("from"), dict)
            else item.get("sender")
            if isinstance(item.get("sender"), dict)
            else {}
        )

        sender_id = str(sender.get("id") or "")
        if sender.get("is_bot") is True:
            continue
        if bot_id and sender_id and sender_id == str(bot_id):
            continue

        chat_id = str(
            chat.get("id")
            or msg.get("chat_id")
            or sender_id
            or ""
        ).strip()
        if not chat_id:
            continue

        message_id = str(
            msg.get("message_id")
            or item.get("update_id")
            or f"{chat_id}:{msg.get('date', '')}:{text[:32]}"
        )

        raw_update_id = item.get("update_id")
        update_id: int | None = None
        if isinstance(raw_update_id, int):
            update_id = raw_update_id
        elif isinstance(raw_update_id, str) and raw_update_id.isdigit():
            update_id = int(raw_update_id)

        messages.append(
            IncomingMessage(
                message_id=message_id,
                chat_id=chat_id,
                text=text,
                photo_url=photo_url,
                chat_type=str(chat.get("chat_type") or ""),
                sender_id=sender_id,
                sender_name=str(
                    sender.get("display_name")
                    or sender.get("name")
                    or sender.get("account_name")
                    or ""
                ),
                update_id=update_id,
            )
        )

    return messages


class ZaloBotApiClient:
    """Async HTTP client for Zalo Bot Platform."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        bot_token: str,
        base_url: str = API_BASE_URL,
    ) -> None:
        self._session = session
        token = bot_token.strip()
        if token.startswith("bot") and ":" in token and token[3:].split(":", 1)[0].isdigit():
            token = token[3:]
        self._bot_token = token
        self._base_url = base_url.rstrip("/")

    def _endpoint(self, method: str) -> str:
        return f"{self._base_url}/bot{self._bot_token}/{method}"

    async def _post_json(
        self,
        method: str,
        payload: dict[str, Any] | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> Any:
        url = self._endpoint(method)
        try:
            async with asyncio.timeout(timeout):
                async with self._session.post(url, json=payload or {}) as resp:
                    if resp.status in (401, 403):
                        raise ZaloBotAuthError("Invalid or unauthorized Zalo Bot token")
                    try:
                        data = await resp.json(content_type=None)
                    except (aiohttp.ContentTypeError, ValueError) as err:
                        if resp.status >= 400:
                            raise ZaloBotApiError(
                                f"HTTP {resp.status} from Zalo Bot API",
                                error_code=resp.status,
                            ) from err
                        raise ZaloBotApiError(
                            f"Invalid JSON response from Zalo Bot API: {err}"
                        ) from err
        except (TimeoutError, aiohttp.ClientError) as err:
            raise ZaloBotConnectionError(
                f"Failed to connect to Zalo Bot API ({method}): {err}"
            ) from err

        if not isinstance(data, dict):
            raise ZaloBotApiError("Unexpected response format from Zalo Bot API")

        if not data.get("ok", False):
            error_code = data.get("error_code")
            description = data.get("description") or f"API error on {method}"
            if method == "getUpdates" and error_code == 408:
                return None
            if error_code in (401, 403):
                raise ZaloBotAuthError(description)
            raise ZaloBotApiError(description, error_code=error_code)

        return data.get("result")

    async def get_me(self) -> dict[str, Any]:
        """Validate bot token and return bot profile."""
        try:
            result = await self._post_json("getMe")
        except ZaloBotApiError as err:
            if err.error_code in (400, 404):
                raise ZaloBotAuthError(str(err)) from err
            raise
        return result if isinstance(result, dict) else {}

    async def get_updates(
        self, timeout: int = 30, offset: int | None = None
    ) -> Any:
        """Fetch recent updates using long polling."""
        payload: dict[str, Any] = {"timeout": timeout}
        if offset is not None:
            payload["offset"] = offset
        return await self._post_json(
            "getUpdates", payload=payload, timeout=timeout + 10
        )

    async def delete_webhook(self) -> Any:
        """Delete an active webhook so getUpdates long polling can work."""
        return await self._post_json("deleteWebhook")

    async def send_chat_action(self, chat_id: str, action: str = "typing") -> None:
        """Best-effort typing indicator; silently ignored if unsupported."""
        try:
            await self._post_json(
                "sendChatAction",
                payload={"chat_id": str(chat_id), "action": action},
                timeout=5,
            )
        except ZaloBotError:
            pass

    async def send_message(
        self,
        chat_id: str,
        text: str,
        parse_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """Send a text message, automatically splitting if longer than 2000 chars."""
        chunks = split_message(text, MAX_TEXT_LENGTH)
        if not chunks:
            raise ValueError("Message text must not be empty")

        results: list[dict[str, Any]] = []
        for chunk in chunks:
            payload: dict[str, Any] = {
                "chat_id": str(chat_id),
                "text": chunk,
            }
            if parse_mode:
                payload["parse_mode"] = parse_mode
            result = await self._post_json("sendMessage", payload=payload)
            if isinstance(result, dict):
                results.append(result)
        return results

    async def send_photo_url(
        self,
        chat_id: str,
        photo_url: str,
        caption: str | None = None,
    ) -> dict[str, Any]:
        """Send a photo by public HTTPS URL."""
        payload: dict[str, Any] = {
            "chat_id": str(chat_id),
            "photo": photo_url,
        }
        if caption:
            payload["caption"] = caption[:MAX_TEXT_LENGTH]
        result = await self._post_json("sendPhoto", payload=payload, timeout=30)
        return result if isinstance(result, dict) else {}

    async def send_photo_bytes(
        self,
        chat_id: str,
        image_bytes: bytes,
        filename: str = "image.jpg",
        caption: str | None = None,
        content_type: str = "image/jpeg",
    ) -> dict[str, Any]:
        """Upload raw image bytes and send as a photo."""
        form = aiohttp.FormData()
        form.add_field("chat_id", str(chat_id))
        if caption:
            form.add_field("caption", caption[:MAX_TEXT_LENGTH])
        form.add_field(
            "photo",
            image_bytes,
            filename=filename,
            content_type=content_type,
        )

        url = self._endpoint("sendPhoto")
        try:
            async with asyncio.timeout(DEFAULT_TIMEOUT * 3):
                async with self._session.post(url, data=form) as resp:
                    if resp.status in (401, 403):
                        raise ZaloBotAuthError("Invalid or unauthorized Zalo Bot token")
                    data = await resp.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError, ValueError) as err:
            raise ZaloBotConnectionError(
                f"Failed to upload photo to Zalo Bot API: {err}"
            ) from err

        if not isinstance(data, dict) or not data.get("ok", False):
            error_code = data.get("error_code") if isinstance(data, dict) else None
            description = (
                data.get("description")
                if isinstance(data, dict)
                else "Invalid response from Zalo Bot API"
            )
            raise ZaloBotApiError(
                description or "sendPhoto failed", error_code=error_code
            )

        result = data.get("result")
        return result if isinstance(result, dict) else {}

    async def download_file(
        self, url: str, max_bytes: int = 15 * 1024 * 1024
    ) -> tuple[bytes, str]:
        """Download an image/file from a URL (e.g. Zalo CDN photo_url)."""
        try:
            async with asyncio.timeout(DEFAULT_TIMEOUT * 2):
                async with self._session.get(url) as resp:
                    if resp.status >= 400:
                        raise ZaloBotApiError(
                            f"Failed to download photo (HTTP {resp.status})",
                            error_code=resp.status,
                        )
                    content_type = (
                        resp.headers.get("Content-Type", "image/jpeg")
                        .split(";")[0]
                        .strip()
                        or "image/jpeg"
                    )
                    data = await resp.read()
        except (TimeoutError, aiohttp.ClientError) as err:
            raise ZaloBotConnectionError(f"Failed to download photo: {err}") from err

        if not data:
            raise ZaloBotApiError("Downloaded photo is empty")
        if len(data) > max_bytes:
            raise ZaloBotApiError("Downloaded photo exceeds size limit")
        if not content_type.startswith("image/"):
            content_type = "image/jpeg"
        return data, content_type
