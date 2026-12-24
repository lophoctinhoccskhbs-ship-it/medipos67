"""Unit tests for Zalo AI Bot."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp

from ai_client import AIClient, GeneratedImage
from bot import HELP_TEXT, ZaloAIBot, extract_image_prompt, strip_bot_mention
from zalo_client import (
    IncomingMessage,
    ZaloBotApiClient,
    parse_incoming_messages,
    split_message,
)


def _make_response(status: int = 200, json_data: Any = None):
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


class TestZaloClient(unittest.TestCase):
    def test_split_message(self) -> None:
        self.assertEqual(split_message(""), [])
        self.assertEqual(split_message("Xin chào"), ["Xin chào"])
        long_msg = ("A" * 1200) + "\n" + ("B" * 1200)
        chunks = split_message(long_msg, limit=2000)
        self.assertEqual(chunks, ["A" * 1200, "B" * 1200])

    def test_parse_incoming_messages_single_and_filters(self) -> None:
        payload = {
            "event_name": "message.text.received",
            "update_id": 42,
            "message": {
                "message_id": "m1",
                "chat": {"id": "chat_123", "chat_type": "GROUP"},
                "from": {"id": "user_9", "display_name": "Nam", "is_bot": False},
                "text": "@Bot AI Logo Thời tiết hôm nay thế nào?",
            },
        }
        msgs = parse_incoming_messages(payload, bot_id="2643052456884806748")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].chat_id, "chat_123")
        self.assertEqual(msgs[0].message_id, "m1")
        self.assertEqual(msgs[0].update_id, 42)
        self.assertEqual(msgs[0].sender_name, "Nam")

        # Ignore messages sent by the bot itself
        self_msg = {
            "event_name": "message.text.received",
            "message": {
                "message_id": "m2",
                "chat": {"id": "chat_123"},
                "from": {"id": "2643052456884806748", "is_bot": True},
                "text": "Echo",
            },
        }
        self.assertEqual(
            parse_incoming_messages(self_msg, bot_id="2643052456884806748"), []
        )

    def test_get_updates_408_returns_none(self) -> None:
        session = MagicMock(spec=aiohttp.ClientSession)
        session.post = MagicMock(
            return_value=_make_response(
                408, {"ok": False, "error_code": 408, "description": "Request timeout"}
            )
        )
        client = ZaloBotApiClient(session, "123:abc")
        self.assertIsNone(asyncio.run(client.get_updates(timeout=2)))


class TestAIClientAndBot(unittest.TestCase):
    def test_strip_bot_mention(self) -> None:
        self.assertEqual(
            strip_bot_mention("@Bot AI Logo: 1 + 1 bằng mấy?", ["Bot AI Logo", "bot.BhbbHSBk"]),
            "1 + 1 bằng mấy?",
        )
        self.assertEqual(
            strip_bot_mention("@bot.BhbbHSBk xin chào", ["Bot AI Logo", "bot.BhbbHSBk"]),
            "xin chào",
        )

    def test_gemini_ask_and_history(self) -> None:
        session = MagicMock(spec=aiohttp.ClientSession)
        session.post = MagicMock(
            return_value=_make_response(
                200,
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "Thủ đô của Việt Nam là Hà Nội."}]}}
                    ]
                },
            )
        )
        ai = AIClient(
            session=session,
            provider="gemini",
            api_key="test_key",
            model="gemini-2.5-flash",
        )
        reply = asyncio.run(ai.ask("c1", "Thủ đô Việt Nam là gì?"))
        self.assertEqual(reply, "Thủ đô của Việt Nam là Hà Nội.")

        # Second turn should include previous history
        asyncio.run(ai.ask("c1", "Dân số khoảng bao nhiêu?"))
        last_payload = session.post.call_args.kwargs["json"]
        self.assertEqual(len(last_payload["contents"]), 3)
        self.assertEqual(last_payload["contents"][0]["role"], "user")
        self.assertEqual(last_payload["contents"][1]["role"], "model")

        ai.reset_history("c1")
        asyncio.run(ai.ask("c1", "Câu hỏi mới"))
        reset_payload = session.post.call_args.kwargs["json"]
        self.assertEqual(len(reset_payload["contents"]), 1)

    def test_gemini_api_key_failover(self) -> None:
        session = MagicMock(spec=aiohttp.ClientSession)
        session.post = MagicMock(
            side_effect=[
                _make_response(429, {"error": {"message": "Quota exceeded"}}),
                _make_response(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "Trả lời từ key 2"}]}}]},
                ),
            ]
        )
        ai = AIClient(
            session=session,
            provider="gemini",
            api_key="key1,key2,key3",
            model="gemini-3.5-flash-lite",
        )
        self.assertEqual(ai.key_count, 3)
        self.assertEqual(ai.current_key_number, 1)
        reply = asyncio.run(ai.ask("c_failover", "Xin chào"))
        self.assertEqual(reply, "Trả lời từ key 2")
        self.assertEqual(ai.current_key_number, 2)
        self.assertEqual(session.post.call_count, 2)
        self.assertEqual(session.post.call_args_list[0].kwargs["params"], {"key": "key1"})
        self.assertEqual(session.post.call_args_list[1].kwargs["params"], {"key": "key2"})

    def test_openai_api_key_failover(self) -> None:
        session = MagicMock(spec=aiohttp.ClientSession)
        session.post = MagicMock(
            side_effect=[
                _make_response(429, {"error": {"message": "Rate limit"}}),
                _make_response(200, {"choices": [{"message": {"content": "OK từ OpenAI key 2"}}]}),
            ]
        )
        ai = AIClient(
            session=session,
            provider="openai",
            api_key="sk-1,sk-2",
            model="gpt-4o-mini",
        )
        reply = asyncio.run(ai.ask("c_oai", "hi"))
        self.assertEqual(reply, "OK từ OpenAI key 2")
        self.assertEqual(ai.current_key_number, 2)

    def test_openai_ask(self) -> None:
        session = MagicMock(spec=aiohttp.ClientSession)
        session.post = MagicMock(
            return_value=_make_response(
                200,
                {"choices": [{"message": {"content": "2 + 2 = 4"}}]},
            )
        )
        ai = AIClient(
            session=session,
            provider="openai",
            api_key="sk-test",
            model="gpt-4o-mini",
        )
        reply = asyncio.run(ai.ask("c2", "2 + 2 = ?"))
        self.assertEqual(reply, "2 + 2 = 4")

    def test_bot_handle_message_commands_and_dedup(self) -> None:
        zalo = MagicMock(spec=ZaloBotApiClient)
        zalo.send_message = AsyncMock(return_value=[{"message_id": "r1"}])
        zalo.send_chat_action = AsyncMock(return_value=None)

        ai = MagicMock(spec=AIClient)
        ai.ask = AsyncMock(return_value="Xin chào! Mình giúp gì được cho bạn?")
        ai.reset_history = MagicMock()

        bot = ZaloAIBot(zalo=zalo, ai=ai)
        bot.bot_names = ["Bot AI Logo", "bot.BhbbHSBk"]

        msg = IncomingMessage(
            message_id="msg_1",
            chat_id="chat_1",
            text="@Bot AI Logo Xin chào",
            sender_name="Minh",
        )
        asyncio.run(bot.handle_message(msg))
        ai.ask.assert_awaited_once_with("chat_1", "Xin chào")
        zalo.send_message.assert_awaited_once_with(
            chat_id="chat_1",
            text="Xin chào! Mình giúp gì được cho bạn?",
            parse_mode=None,
        )

        # Duplicate message_id should be ignored
        asyncio.run(bot.handle_message(msg))
        self.assertEqual(ai.ask.await_count, 1)

        # /help command
        help_msg = IncomingMessage(message_id="msg_2", chat_id="chat_1", text="/help")
        asyncio.run(bot.handle_message(help_msg))
        self.assertEqual(zalo.send_message.call_args.kwargs["text"], HELP_TEXT)

        # /reset command
        reset_msg = IncomingMessage(message_id="msg_3", chat_id="chat_1", text="/reset")
        asyncio.run(bot.handle_message(reset_msg))
        ai.reset_history.assert_called_once_with("chat_1")

    def test_extract_image_prompt(self) -> None:
        self.assertEqual(extract_image_prompt("/img con mèo dễ thương"), "con mèo dễ thương")
        self.assertEqual(extract_image_prompt("/logo quán cà phê"), "quán cà phê")
        self.assertEqual(extract_image_prompt("/img"), "")
        self.assertEqual(
            extract_image_prompt("tạo ảnh hoàng hôn trên biển"),
            "tạo ảnh hoàng hôn trên biển",
        )
        self.assertEqual(
            extract_image_prompt("vẽ cho tôi logo tiệm bánh ngọt"),
            "vẽ cho tôi logo tiệm bánh ngọt",
        )
        self.assertIsNone(extract_image_prompt("Thủ đô Việt Nam là gì?"))

    def test_bot_handle_image_request(self) -> None:
        zalo = MagicMock(spec=ZaloBotApiClient)
        zalo.send_message = AsyncMock(return_value=[{"message_id": "r1"}])
        zalo.send_photo_bytes = AsyncMock(return_value={"message_id": "p1"})
        zalo.send_photo_url = AsyncMock(return_value={"message_id": "p2"})

        ai = MagicMock(spec=AIClient)
        ai.generate_image = AsyncMock(
            return_value=GeneratedImage(
                image_bytes=b"\xff\xd8\xff\xe0fakejpeg",
                mime_type="image/jpeg",
                source_url="https://image.pollinations.ai/prompt/cat",
                revised_prompt="cute cat",
            )
        )

        bot = ZaloAIBot(zalo=zalo, ai=ai)
        msg = IncomingMessage(
            message_id="msg_img_1",
            chat_id="chat_1",
            text="tạo ảnh con mèo phi hành gia",
        )
        asyncio.run(bot.handle_message(msg))
        ai.generate_image.assert_awaited_once_with("tạo ảnh con mèo phi hành gia")
        zalo.send_photo_bytes.assert_awaited_once()

    def test_parse_and_handle_incoming_photo(self) -> None:
        payload = {
            "event_name": "message.image.received",
            "message": {
                "message_id": "img_10",
                "chat": {"id": "chat_9", "chat_type": "PRIVATE"},
                "from": {"id": "u1", "display_name": "An", "is_bot": False},
                "photo_url": "https://zalo-file-cdn.za.lo/pic.jpg",
                "caption": "Đây là hoa gì?",
            },
        }
        msgs = parse_incoming_messages(payload, bot_id="2643052456884806748")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].photo_url, "https://zalo-file-cdn.za.lo/pic.jpg")
        self.assertEqual(msgs[0].text, "Đây là hoa gì?")

        zalo = MagicMock(spec=ZaloBotApiClient)
        zalo.send_chat_action = AsyncMock(return_value=None)
        zalo.download_file = AsyncMock(return_value=(b"\xff\xd8\xffimg", "image/jpeg"))
        zalo.send_message = AsyncMock(return_value=[{"message_id": "r_img"}])

        ai = MagicMock(spec=AIClient)
        ai.ask_with_image = AsyncMock(return_value="Đây là hoa hướng dương.")

        bot = ZaloAIBot(zalo=zalo, ai=ai)
        asyncio.run(bot.handle_message(msgs[0]))
        zalo.download_file.assert_awaited_once_with("https://zalo-file-cdn.za.lo/pic.jpg")
        ai.ask_with_image.assert_awaited_once_with(
            chat_id="chat_9",
            image_bytes=b"\xff\xd8\xffimg",
            mime_type="image/jpeg",
            caption="Đây là hoa gì?",
        )
        zalo.send_message.assert_awaited_once_with(
            chat_id="chat_9", text="Đây là hoa hướng dương.", parse_mode=None
        )


if __name__ == "__main__":
    unittest.main()
