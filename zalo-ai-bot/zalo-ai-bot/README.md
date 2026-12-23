# Zalo AI Bot (Python độc lập)

Bot Zalo hỏi đáp tự do bằng AI (**Google Gemini** hoặc **OpenAI / OpenAI-compatible**), chạy trực tiếp bằng Python trên máy tính hoặc server mà **không cần Home Assistant**.

## Tính năng

- Kết nối trực tiếp **Zalo Bot Platform** qua `getUpdates` (tự động tắt webhook nếu bị xung đột).
- **Hỏi gì trả lời đấy** với AI (mặc định `gemini-3.5-flash-lite`, hỗ trợ xoay vòng nhiều API Key dự phòng cho cả Gemini lẫn OpenAI/Groq/DeepSeek/OpenRouter/Ollama).
- **Sẵn sàng deploy lên Render Web Service**: tự động mở cổng HTTP `$PORT` (`/health`, `/`) khi biến môi trường `PORT` được đặt, kèm file `render.yaml`.
- **Nhớ ngữ cảnh hội thoại** theo từng đoạn chat / nhóm chat (mặc định 10 lượt gần nhất).
- Tự động chia nhỏ câu trả lời dài quá 2000 ký tự theo giới hạn của Zalo.
- Tự động bỏ `@tên_bot` khi được tag trong nhóm chat Zalo.
- **Xem & trả lời ảnh gửi lên**: gửi trực tiếp hình ảnh (có hoặc không kèm câu hỏi/caption), bot tự động đọc chữ, giải bài tập hoặc mô tả & trả lời bằng Gemini Vision.
- **Tạo ảnh / thiết kế logo bằng AI**: nhắn tự nhiên như `"tạo ảnh ..."`, `"vẽ ..."`, `"tạo logo ..."` hoặc dùng lệnh `/img <mô tả>`, `/logo <mô tả>`, `/ve <mô tả>`.
- Hỗ trợ lệnh nhanh:
  - `/img <mô tả>` (hoặc `/anh`, `/ve`, `/logo`): Tạo và gửi ảnh trực tiếp trên Zalo.
  - `/help` hoặc `/start`: Xem hướng dẫn.
  - `/reset` hoặc `/new`: Xóa lịch sử hội thoại để hỏi chủ đề mới.

## Cách chạy nhanh

### Bước 1: Điền AI API Key vào file `.env`

File `.env` đã điền sẵn `ZALO_BOT_TOKEN` của bot **Bot AI Logo** (`bot.BhbbHSBk`). Bạn chỉ cần điền thêm API Key của AI:

- **Dùng Google Gemini (miễn phí, khuyên dùng):**
  1. Vào [Google AI Studio](https://aistudio.google.com/apikey) để tạo API Key.
  2. Mở file `.env` và dán key vào dòng `GEMINI_API_KEY=...`.

- **Hoặc dùng OpenAI / Groq / DeepSeek / OpenRouter:**
  1. Đổi `AI_PROVIDER=openai` trong `.env`.
  2. Điền `OPENAI_API_KEY=...` (và chỉnh `OPENAI_BASE_URL`, `AI_MODEL` nếu dùng nhà cung cấp tương thích OpenAI).

### Bước 2: Cài thư viện (nếu máy chưa có)

```bash
pip install -r requirements.txt
```

### Bước 3: Chạy bot

```bash
python bot.py
```

Hoặc trên Windows, bấm đúp vào file `start.bat`.

## Deploy lên Render Web Service

1. Push thư mục dự án lên GitHub (**không commit file `.env`** — `.gitignore` đã tự chặn `.env`).
2. Trên Render, chọn **New -> Blueprint** (dùng sẵn `render.yaml`) hoặc **New -> Web Service**:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python bot.py`
   - **Health Check Path:** `/health`
3. Thêm các biến môi trường trong mục **Environment** của Render:
   - `ZALO_BOT_TOKEN`
   - `GEMINI_API_KEYS` (danh sách key phân cách bằng dấu phẩy)
   - `AI_MODEL=gemini-3.5-flash-lite`
   - `IMAGE_PROVIDER=pollinations`
4. Lưu ý: Nếu dùng gói Render Free, Render sẽ tự ngủ sau 15 phút không có HTTP request — bạn có thể dùng dịch vụ ping miễn phí (như UptimeRobot / cron-job.org) ping vào `https://<ten-app>.onrender.com/health` mỗi 10 phút để giữ bot thức 24/7.

## Cách trò chuyện với Bot trên Zalo

- **Chat 1-1:** Nhắn tin trực tiếp cho bot **Bot AI Logo** (`bot.BhbbHSBk`).
- **Trong nhóm Zalo:** Mời bot vào nhóm, sau đó **@tag tên bot** hoặc **Reply** tin nhắn của bot để đặt câu hỏi.
