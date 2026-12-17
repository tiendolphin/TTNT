# Lộ trình Triển khai Dự án (Project Roadmap)

> **Dự án:** Hệ thống Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring - AES)  
> **Kiến trúc:** Ứng dụng Desktop 100% Python (`ttkbootstrap` + CSV `db.py` + Local `DeBERTa-v3` ONNX + Gemini API Fallback)  
> **Tài liệu liên quan:** [Đặc tả hệ thống (`SYSTEM_SPECIFICATION.md`)](./SYSTEM_SPECIFICATION.md) | [Bảng theo dõi tác vụ (`taskboard.md`)](./taskboard.md)

---

## 1. Tổng quan Lộ trình & Phụ thuộc giữa các Giai đoạn

Lộ trình được chia thành **6 Giai đoạn (Milestones M1 → M6)**, đề xuất triển khai trong **6 tuần** (có thể co giãn linh hoạt theo tiến độ đồ án môn Trí tuệ Nhân tạo).

> [!TIP]
> **Mẹo tối ưu thời gian:** Giai đoạn **M4 (Xây dựng module lõi trên máy)** có thể triển khai **song song** với **M2–M3 (Huấn luyện trên Colab/Kaggle)** bằng cách tạo trước một bộ chấm giả lập (*mock scorer*) tuân thủ đúng giao diện `ScoreResult` trong `scorer.py`. Khi huấn luyện xong ở M3, chỉ cần chép thư mục trọng số vào `models/` là toàn bộ ứng dụng chạy thật ngay!

```mermaid
flowchart LR
    M1["M1: Dữ liệu & EDA\n(Tuần 1)\nASAP + ASAP++ sạch\n5-fold & LOPO"]
    M2["M2: Mô hình Baselines\n(Tuần 2)\nTF-IDF/LightGBM\n& BERT-base"]
    M3["M3: DeBERTa-v3 & ONNX\n(Tuần 3)\nMulti-Task QWK ≥ 0.78\nExport INT8 CPU"]
    M4["M4: Module lõi cục bộ\n(Tuần 3 - 4)\nfile_parser, scorer,\nfeedback, db.py"]
    M5["M5: Desktop GUI\n(Tuần 5)\nmain.py ttkbootstrap\n4 Tab + Biểu đồ"]
    M6["M6: Kiểm thử & Báo cáo\n(Tuần 6)\nQA Demo trên máy\nSlide & Báo cáo TTNT"]

    M1 --> M2
    M2 --> M3
    M1 --> M4
    M3 --> M4
    M4 --> M5
    M5 --> M6
```

---

## 2. Bảng tổng hợp các Cột mốc (Milestones)

| Milestone | Thời lượng dự kiến | Mục tiêu trọng tâm | Sản phẩm bàn giao (Deliverables) | Tiêu chí hoàn thành (Milestone Gate / DoD) |
| :---: | :---: | :--- | :--- | :--- |
| **M1** | Tuần 1 | Chuẩn bị dữ liệu ASAP + ASAP++, EDA & chia tập cố định | `training/01_eda_and_prepare_data.ipynb`, `dataset/processed/`, `prompts_asap.json` | Gộp đủ 8 bộ ASAP + nhãn ASAP++ (~12.976 mẫu), chuẩn hóa 4 điểm $[0,1]$, không rò rỉ dữ liệu giữa 5-fold & LOPO. |
| **M2** | Tuần 2 | Xây dựng 2 Baseline đối chứng định lượng | `training/losses_and_metrics.py`, `training/02_train_baselines.py`, bảng kết quả CSV | Có đủ kết quả **QWK, RMSE, MAE, Pearson $r$** cho Baseline 1 (TF-IDF + LightGBM/Ridge) và Baseline 2 (BERT-base). |
| **M3** | Tuần 3 | Huấn luyện mô hình chính `DeBERTa-v3-base` & Tối ưu chạy CPU | `training/03_train_deberta_v3.py`, `training/export_onnx.py`, `models/deberta_aes_onnx/` | DeBERTa-v3 vượt cả 2 Baseline trên 5-fold Mean QWK (mục tiêu ≥ 0.78), có kết quả Cross-prompt LOPO, bản ONNX INT8 chạy CPU < 3.5s/bài. |
| **M4** | Tuần 3 – 4 | Lập trình các module xử lý cục bộ trên máy | `file_parser.py`, `scorer.py`, `feedback.py`, `db.py`, `.env.example`, `requirements.txt` | Đọc tốt `.txt`/`.docx`/`.pdf`, chấm 4 điểm cục bộ ổn định, gọi Gemini JSON + Fallback offline mượt, lưu/xuất `ketqua_chamdiem.csv` không lỗi font Excel. |
| **M5** | Tuần 5 | Xây dựng giao diện Desktop `ttkbootstrap` chạy 1 lệnh | `main.py` (4 Tab, cửa sổ chi tiết, biểu đồ `matplotlib`, đa luồng an toàn) | Mở PyCharm bấm Run `main.py` lên ngay; chấm đơn lẻ & chấm hàng loạt nhiều file mượt, không đơ giao diện, double-click xem chi tiết + Xuất CSV hoạt động chuẩn. |
| **M6** | Tuần 6 | Kiểm thử ngoại lệ, đánh giá định tính LLM & Báo cáo TTNT | Bộ bài luận test mẫu, bảng đánh giá 30–50 mẫu Gemini, Báo cáo & Slide TTNT | Vượt 100% kịch bản kiểm thử demo (online, offline, PDF scan, file lỗi, mở Excel); hoàn thiện báo cáo khoa học & slide bảo vệ. |

---

## 3. Chi tiết từng Giai đoạn

### Giai đoạn 1 (M1): Khám phá dữ liệu & Chuẩn hóa ASAP + ASAP++
- **Mục tiêu:** Hiểu sâu đặc thù bộ dữ liệu Kaggle ASAP (8 bộ đề, thang điểm lệch nhau, thẻ ẩn danh `@PERSON1`...) và ánh xạ chính xác bộ nhãn đa tiêu chí ASAP++ về 4 đầu ra (`overall`, `grammar`, `vocabulary`, `coherence`).
- **Đầu ra bắt buộc:**
  - Bộ dữ liệu sạch đã chuẩn hóa Min-Max về $[0, 1]$ kèm cột trọng số mặt nạ (`w_overall`, `w_grammar`, `w_vocab`, `w_coherence`).
  - File chỉ mục chia tập cố định (`folds.csv`) dùng chung cho **toàn bộ** mô hình ở M2 và M3 để so sánh công bằng tuyệt đối.
  - File `prompts_asap.json` chứa đủ 8 đề bài ASAP cùng `raw_min`, `raw_max`.
  - Biểu đồ EDA (phân bố điểm, độ dài từ theo từng set) lưu sẵn dạng ảnh PNG để đưa thẳng vào báo cáo đồ án.

### Giai đoạn 2 (M2): Xây dựng các Mô hình Cơ sở (Baselines)
- **Mục tiêu:** Thiết lập thước đo chuẩn (QWK, RMSE, MAE, Pearson $r$, Spearman $\rho$) và có 2 mốc so sánh rõ ràng trước khi tối ưu mô hình sâu.
- **Đầu ra bắt buộc:**
  - `losses_and_metrics.py` kiểm thử chuẩn công thức QWK (khớp với `cohen_kappa_score(..., weights='quadratic')`).
  - Kết quả thực nghiệm **Baseline 1** (TF-IDF + đặc trưng ngôn ngữ thủ công + Ridge/LightGBM) và **Baseline 2** (`bert-base-uncased` Multi-Task) trên cùng 5-fold CV.

### Giai đoạn 3 (M3): Huấn luyện `DeBERTa-v3-base` Multi-Task & Xuất ONNX
- **Mục tiêu:** Đạt độ chính xác chấm điểm cao nhất ở cả 4 đầu ra, chứng minh khả năng Cross-prompt (LOPO), và thu gọn trọng số chạy mượt trên laptop CPU.
- **Đầu ra bắt buộc:**
  - Checkpoint `DeBERTa-v3-base` tốt nhất theo Validation Mean QWK (huấn luyện trên Colab/Kaggle GPU).
  - Bảng so sánh toàn diện: `TF-IDF/LightGBM` vs `BERT-base` vs `DeBERTa-v3-base` (và thí nghiệm ablation kiểm chứng tác dụng của Weighted Masked Loss / Sliding Window).
  - Thư mục `models/deberta_aes_onnx/` (đã lượng tử hóa INT8) kiểm chứng độ lệch QWK so với bản gốc < 0.005 và thời gian suy luận trên CPU máy cá nhân ≤ 3.5 giây/bài.

### Giai đoạn 4 (M4): Xây dựng Các Module Lõi Cục bộ
- **Mục tiêu:** Hiện thực hóa toàn bộ tầng nghiệp vụ bằng Python thuần, độc lập với giao diện để dễ unit-test.
- **Đầu ra bắt buộc:**
  - `file_parser.py`: Đọc `.txt`, `.docx`, `.pdf`; bắt chuẩn lỗi PDF ảnh quét và file vượt 5MB.
  - `scorer.py`: Nạp ONNX/PyTorch tự động (ưu tiên CUDA, fallback ONNX-CPU), hỗ trợ Sliding Window cho bài > 768 tokens.
  - `feedback.py`: Kết nối `google-genai` (*Score-grounded Prompting* + JSON Schema) và **Local Fallback** khi offline/lỗi 429/chưa có API Key.
  - `db.py`: Khởi tạo, ghi nối, đọc, cập nhật nhận xét, xóa và xuất sạch 14 cột trên `ketqua_chamdiem.csv` (`utf-8-sig`, `QUOTE_ALL`).

### Giai đoạn 5 (M5): Xây dựng Ứng dụng Desktop (`main.py` — `ttkbootstrap`)
- **Mục tiêu:** Hoàn thiện phần mềm chạy trực tiếp trên máy cá nhân với trải nghiệm mượt, trực quan như `DemoProject` nhưng đầy đủ tính năng chấm luận đơn & lô.
- **Đầu ra bắt buộc:**
  - Cửa sổ chính 4 Tab (*Chấm bài đơn lẻ*, *Chấm hàng loạt*, *Lịch sử & Xuất CSV*, *Cài đặt & Hệ thống*).
  - Nạp mô hình AI ở nền lúc khởi động (app bật ngay < 1 giây).
  - Chấm hàng loạt nhiều file `.txt`/`.docx`/`.pdf` kèm `Progressbar`, nút Dừng, bảng `Treeview`, thống kê lô và cửa sổ chi tiết (`Toplevel`) có nhúng biểu đồ `matplotlib`.

### Giai đoạn 6 (M6): Kiểm thử End-to-End, Đánh giá Định tính & Hoàn thiện Báo cáo
- **Mục tiêu:** Đảm bảo không có lỗi bất ngờ lúc demo trực tiếp trước giảng viên và có đầy đủ dẫn chứng khoa học trong báo cáo TTNT.
- **Đầu ra bắt buộc:**
  - Kiểm thử toàn bộ các tình huống ngoại lệ (offline hoàn toàn, PDF scan, file lỗi trong lô, file Excel đang mở `ketqua_chamdiem.csv`, bài tiếng Việt/quá ngắn/rất dài).
  - Bảng đánh giá định tính nhận xét Gemini trên 30–50 bài mẫu (tính nhất quán với điểm số, độ chính xác lỗi trích dẫn).
  - Báo cáo đồ án TTNT + Slide bảo vệ + bộ 5–10 bài luận mẫu (`.txt`/`.docx`/`.pdf`) chuẩn bị sẵn để trình diễn trực tiếp.

---

## 4. Quản trị Rủi ro & Phương án Dự phòng (Risk Register)

| Mức độ | Rủi ro có thể gặp | Dấu hiệu nhận biết | Phương án giảm thiểu / Dự phòng |
| :---: | :--- | :--- | :--- |
| **Cao** | Google Colab ngắt kết nối GPU giữa chừng khi đang train 5-fold / LOPO | Mất phiên Colab sau vài giờ, mất trọng số chưa lưu | Lưu checkpoint sau mỗi epoch và mỗi fold thẳng vào **Google Drive** (hoặc dùng Kaggle Notebook có 30 giờ GPU/tuần và chạy chế độ Save & Run All). |
| **Cao** | Khó khớp ID bài luận giữa file ASAP gốc và bộ nhãn ASAP++ | Số lượng mẫu bị hụt sau khi `merge` | Kiểm tra khóa `essay_id` và `essay_set` ngay ở M1; ghi log tỷ lệ khớp trên từng bộ 1–8; nếu bộ nào thiếu vài mẫu thì đặt trọng số mặt nạ $w = 0$ thay vì xóa bài. |
| **Trung bình** | DeBERTa-v3 chạy trên CPU máy cá nhân bị chậm hoặc tốn RAM (> 2GB) | Chấm 1 bài mất > 8 giây hoặc giật lag máy | Xuất **ONNX Runtime INT8** (`export_onnx.py`); giới hạn `intra_op_num_threads`; nếu máy yếu vẫn có tùy chọn dùng `microsoft/deberta-v3-small` (~44M tham số) chạy nhanh gấp đôi. |
| **Trung bình** | Gemini API bị giới hạn tần suất (HTTP 429) khi chấm hàng loạt nhiều file | Lô 20 file bị lỗi từ file thứ 10 trở đi | Mặc định **tắt** tự động gọi Gemini ở chế độ Chấm hàng loạt (chấm điểm siêu nhanh toàn lô bằng DeBERTa local, rồi bấm *"✨ Tạo giải thích Gemini"* cho bài cần xem); nếu bật cho cả lô thì chèn độ trễ 2–4 giây/bài + tự động chuyển **Local Fallback** khi lỗi 429. |
| **Thấp** | Lỗi giao diện Tkinter bị treo hoặc văng do cập nhật widget từ luồng phụ | Lỗi `RuntimeError: main thread is not in main loop` | Tuân thủ chặt quy tắc mọi cập nhật UI từ `threading.Thread` đều đi qua `root.after(0, callback)`. |
| **Thấp** | File `ketqua_chamdiem.csv` bị khóa do người dùng đang mở trong Excel | Lỗi `PermissionError` khi bấm Chấm bài | Bắt ngoại lệ `PermissionError` trong `db.py` và hiện `messagebox` nhắc đóng Excel, giữ nguyên kết quả trên màn hình để bấm lưu lại. |

---

## 5. Cách sử dụng Roadmap kết hợp Taskboard

1. Mở [taskboard.md](./taskboard.md) để cập nhật dấu tick (`[x]`) sau mỗi đầu việc hoàn thành.
2. Cuối mỗi tuần (hoặc cuối mỗi giai đoạn M1–M6), đối chiếu lại cột **Tiêu chí hoàn thành (Milestone Gate)** trong bảng Mục 2 của file này trước khi chuyển sang giai đoạn tiếp theo.
3. Khi chạy thực nghiệm AI ở M2–M3, ghi lại chỉ số QWK / RMSE vào bảng **Nhật ký thực nghiệm** ở cuối [taskboard.md](./taskboard.md) để tổng hợp thẳng vào báo cáo đồ án TTNT.
