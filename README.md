# Hệ thống Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring - AES)

> **Đồ án môn học Trí tuệ Nhân tạo (TTNT)**  
> Ứng dụng Desktop **100% Python** (`ttkbootstrap`) chạy trực tiếp trên máy cá nhân, sử dụng kiến trúc AI lai: **DeBERTa-v3-base** (huấn luyện trên tập dữ liệu Kaggle ASAP + ASAP++, chạy cục bộ) để chấm điểm tổng và 3 tiêu chí thành phần (*Ngữ pháp, Từ vựng, Độ mạch lạc*) kết hợp **Google Gemini API** (có **Local Fallback** khi offline) để sinh giải thích chi tiết & gợi ý sửa lỗi.

---

## Tài liệu dự án

- [docs/SYSTEM_SPECIFICATION.md](./docs/SYSTEM_SPECIFICATION.md) — Đặc tả hệ thống, bài toán AI/NLP, kiến trúc Desktop, cấu trúc CSV và hợp đồng hàm.
- [docs/roadmap.md](./docs/roadmap.md) — Lộ trình 6 Milestone (M1 → M6) và quản trị rủi ro.
- [docs/taskboard.md](./docs/taskboard.md) — Bảng theo dõi 41 đầu việc, checklist QA và nhật ký thực nghiệm QWK/RMSE.
- [docs/agents.md](./docs/agents.md) — Quy tắc kiến trúc & ngữ cảnh cho AI Agent.
- [docs/session_log.md](./docs/session_log.md) — Nhật ký liên tục qua các phiên làm việc.

---

## Cấu trúc thư mục

```text
TTNT/
├── main.py                      # Ứng dụng Desktop ttkbootstrap (chạy: python main.py)
├── scorer.py                    # Suy luận DeBERTa-v3 cục bộ (CUDA / ONNX-CPU / PyTorch)
├── feedback.py                  # Gemini API Score-grounded Feedback + Local Fallback
├── file_parser.py               # Trích xuất văn bản .txt, .docx, .pdf & thống kê từ
├── db.py                        # Lưu trữ ketqua_chamdiem.csv chuẩn Excel (utf-8-sig)
├── prompts_asap.json            # Danh sách 8 bộ đề ASAP (kèm khoảng điểm gốc)
├── requirements.txt             # Thư viện cho ứng dụng chạy trên máy
├── .env.example                 # Mẫu cấu hình GEMINI_API_KEY
├── docs/                        # Tài liệu dự án (SYSTEM_SPECIFICATION, roadmap, taskboard, agents, session_log)
├── models/                      # Đặt trọng số DeBERTa-v3 tải từ Colab/Kaggle
├── dataset/                     # Đặt dữ liệu Kaggle ASAP & nhãn ASAP++
├── demo_samples/                # Bài luận mẫu .txt/.docx/.pdf để kiểm thử & demo
└── training/                    # Mã nguồn EDA, Baselines, Fine-tune DeBERTa-v3 & Export ONNX
```

---

## Cài đặt và Khởi chạy nhanh trên máy cá nhân

1. **Tạo môi trường ảo và cài thư viện (Python 3.10+):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Cấu hình biến môi trường (tùy chọn cho giải thích Gemini AI):**
   ```powershell
   Copy-Item .env.example .env
   ```
   Mở `.env` và điền `GEMINI_API_KEY`. Nếu chưa có khóa API hoặc máy không có mạng, ứng dụng vẫn chấm chuẩn 4 điểm cục bộ và dùng **Local Fallback**.

3. **Đặt trọng số mô hình đã huấn luyện:**
   Chép thư mục trọng số đã huấn luyện từ Colab/Kaggle (`deberta_aes_onnx/` hoặc `deberta_aes/`) vào thư mục `models/`. Xem hướng dẫn tại [models/README.md](./models/README.md).

4. **Chạy ứng dụng Desktop:**
   ```powershell
   python main.py
   ```
