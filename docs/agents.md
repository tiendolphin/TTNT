# AGENTS.md — Quy tắc & Ngữ cảnh cho AI Agent

> Tài liệu này định nghĩa bối cảnh dự án, ràng buộc kiến trúc, chuẩn lập trình và quy trình làm việc mà mọi AI coding agent phải tuân thủ khi hỗ trợ phát triển dự án **Tự động Chấm điểm Bài luận Tiếng Anh (AES)**.

---

## 1. Bối cảnh & Nguồn chân lý (Single Source of Truth)

- **Dự án:** Hệ thống Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring - AES) — Đồ án môn Trí tuệ Nhân tạo (TTNT).
- **Mô hình vận hành:** Ứng dụng Desktop **100% Python** (`ttkbootstrap` + lưu trữ CSV cục bộ), chạy trực tiếp trên máy cá nhân chỉ bằng lệnh `python main.py` (tham chiếu phong cách gọn nhẹ của thư mục mẫu `DemoProject/`).
- **Tài liệu bắt buộc đọc trước khi chỉnh sửa code:**
  1. [SYSTEM_SPECIFICATION.md](./SYSTEM_SPECIFICATION.md) — Kiến trúc, bài toán AI/NLP (ASAP + ASAP++), hợp đồng module, cấu trúc CSV và giao diện 4 Tab.
  2. [roadmap.md](./roadmap.md) — Lộ trình 6 Milestone (M1–M6), cổng kiểm duyệt và quản trị rủi ro.
  3. [taskboard.md](./taskboard.md) — Danh sách tác vụ theo mã (`T1.1` → `T6.6`) và tiến độ hiện tại.
  4. [session_log.md](./session_log.md) — Bối cảnh phiên làm việc gần nhất và đầu việc kế tiếp.

> [!CAUTION]
> Thư mục `DemoProject/` chỉ là **dự án tham khảo** (nhận diện khuôn mặt) của người dùng. **TUYỆT ĐỐI KHÔNG** chỉnh sửa, xóa hoặc di chuyển bất kỳ tệp nào trong `DemoProject/`.

---

## 2. Ràng buộc Kiến trúc Bắt buộc (Hard Guardrails)

1. **Giữ kiến trúc 100% Python Desktop App:**
   - KHÔNG tự ý thêm Web server (FastAPI, Flask, Next.js, React, Streamlit) hay cơ sở dữ liệu dạng server/SQLite trừ khi người dùng yêu cầu thay đổi rõ ràng.
   - Ứng dụng phải khởi chạy được trực tiếp bằng `python main.py` trên Windows (tương thích PyCharm Run).

2. **An toàn đa luồng cho Tkinter / `ttkbootstrap` (Thread-Safety):**
   - Mọi tác vụ nặng (nạp mô hình DeBERTa-v3, đọc nhiều tệp `.docx`/`.pdf`, chạy suy luận AI, gọi Gemini API) **BẮT BUỘC** chạy trong `threading.Thread(daemon=True)`.
   - **TUYỆT ĐỐI KHÔNG** gọi trực tiếp phương thức cập nhật widget Tkinter (`Treeview.insert`, `Progressbar`, `Label.config`, `messagebox`) từ worker thread. Luôn đưa về luồng giao diện chính qua `root.after(0, callback)`.

3. **Lưu trữ CSV chuẩn Excel Việt Nam (`db.py`):**
   - Tệp lưu trữ chính là `ketqua_chamdiem.csv` (16 cột chuẩn như Mục 6 của `SYSTEM_SPECIFICATION.md`).
   - Luôn dùng `encoding="utf-8-sig"`, `newline=""`, và `quoting=csv.QUOTE_ALL` để mở trực tiếp trên Microsoft Excel Windows không lỗi phông tiếng Việt và không vỡ cột khi nhận xét chứa dấu phẩy/xuống dòng.
   - Luôn bắt ngoại lệ `PermissionError` khi Excel đang khóa file CSV và thông báo thân thiện thay vì crash app.
   - Chức năng **"Xuất CSV báo cáo"** chỉ xuất **14 cột sạch** (loại bỏ `Chi_Tiet_JSON` và `Noi_Dung_Bai_Luan`).

4. **Kiến trúc AI Lai & Đảm bảo hoạt động Offline:**
   - **DeBERTa-v3-base** (chạy cục bộ — ưu tiên `CUDA` → `ONNX Runtime INT8 CPU` → `PyTorch CPU`) là **nguồn chấm điểm duy nhất** (*deterministic*) cho 4 đầu ra (`overall`, `grammar`, `vocabulary`, `coherence` thang 0–10 + quy đổi thang gốc ASAP).
   - **Gemini API** (`google-genai`, `gemini-2.5-flash`) chỉ dùng để sinh lời giải thích & gợi ý sửa theo cơ chế *Score-grounded Prompting* (JSON Schema cố định) — **không tự chấm lại điểm**.
   - **Local Fallback bắt buộc:** Mọi lỗi mạng, thiếu `GEMINI_API_KEY`, timeout (> 15s) hoặc giới hạn tần suất (HTTP 429) đều phải tự động chuyển mượt sang nhận xét cục bộ, không làm gián đoạn luồng chấm bài đơn hay lô.

5. **Tính nghiêm ngặt khoa học cho Đồ án TTNT (ASAP & ASAP++):**
   - Toàn bộ các mô hình đối chứng (Baseline 1: TF-IDF + Linguistic + Ridge/LightGBM, Baseline 2: `bert-base-uncased`, Proposed: `deberta-v3-base`) phải dùng **cùng một bộ chia 5-Fold Stratified CV và Cross-Prompt LOPO** cố định từ `dataset/processed/asap_prepared.csv`.
   - KHÔNG xóa stopwords, KHÔNG stemming/lemmatization và KHÔNG tự động sửa chính tả bài luận đầu vào trước khi chấm.
   - Luôn xử lý thực thể ẩn danh đặc thù của ASAP (`@PERSON1`, `@ORGANIZATION1`, `@CAPS1`...) trong tiền xử lý tập huấn luyện để giảm lệch miền (*domain shift*).
   - Báo cáo đủ các độ đo: **Mean QWK** (theo thang điểm gốc từng bộ đề ASAP), **RMSE**, **MAE** (thang 0–10), **Pearson $r$**, **Spearman $\rho$**.

6. **Bảo mật & Vệ sinh kho mã nguồn:**
   - KHÔNG hardcode `GEMINI_API_KEY` vào bất kỳ file `.py` nào; luôn đọc qua `python-dotenv` từ `.env`.
   - KHÔNG commit `.env`, dữ liệu Kaggle gốc (`dataset/`), trọng số nặng (`models/`), hay `ketqua_chamdiem.csv`.

---

## 3. Quy chuẩn Lập trình (Coding Conventions)

- **Phiên bản Python:** Python 3.10+ (dùng type hints chuẩn như `float | None`, `list[str]`, `@dataclass`).
- **Tách biệt trách nhiệm (Separation of Concerns):**
  - `file_parser.py`: Chỉ xử lý đọc file `.txt`/`.docx`/`.pdf` và thống kê văn bản; không import Tkinter hay model AI.
  - `scorer.py`: Chỉ nạp mô hình & chạy suy luận 4 điểm; không import Tkinter hay gọi Gemini.
  - `feedback.py`: Chỉ gọi Gemini API & sinh Local Fallback; không phụ thuộc GUI.
  - `db.py`: Chỉ quản lý đọc/ghi/xóa/xuất CSV; không phụ thuộc GUI.
  - `main.py`: Chỉ chứa giao diện `ttkbootstrap`, biểu đồ `matplotlib` và điều phối luồng gọi 4 module trên.
- **Xử lý lỗi rõ ràng:** Định nghĩa các lớp ngoại lệ riêng (ví dụ `FileParseError`, `ModelNotLoadedError`) kèm thông báo tiếng Việt dễ hiểu cho giáo viên.
- **Ngôn ngữ:** Comment code và thông báo UI dùng **tiếng Việt** rõ ràng; tên biến, hàm, lớp và khóa JSON dùng **tiếng Anh** chuẩn `snake_case` / `PascalCase` (riêng tiêu đề cột CSV dùng tiếng Việt không dấu theo Mục 6 của đặc tả để giáo viên dễ đọc trên Excel).

---

## 4. Quy trình Làm việc của Agent (Workflow)

1. **Đầu phiên:** Đọc `session_log.md` và `taskboard.md` để nắm đúng vị trí hiện tại và mục tiêu phiên.
2. **Khi triển khai task:**
   - Bám sát hợp đồng hàm trong Mục 7 của `SYSTEM_SPECIFICATION.md`.
   - Chạy kiểm thử tự động / CLI với cả dữ liệu hợp lệ và ca ngoại lệ (file rỗng, PDF ảnh quét, tắt mạng/không có API key) trước khi báo hoàn thành.
3. **Cuối phiên / Sau khi xong nhóm task:**
   - Đánh dấu `[x]` và cập nhật số đếm Dashboard trong `taskboard.md`.
   - Nếu có thay đổi thiết kế/hợp đồng dữ liệu, cập nhật đồng bộ `SYSTEM_SPECIFICATION.md`.
   - Ghi thêm 1 mục tóm tắt vào `session_log.md` (file đã sửa, quyết định đã chốt, bước tiếp theo).
