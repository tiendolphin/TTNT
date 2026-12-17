# Bảng Theo dõi Tiến độ (Taskboard)

> **Dự án:** Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring - AES)  
> **Tài liệu liên quan:** [Đặc tả hệ thống (`SYSTEM_SPECIFICATION.md`)](./SYSTEM_SPECIFICATION.md) | [Lộ trình tổng thể (`roadmap.md`)](./roadmap.md) | [Quy tắc Agent (`agents.md`)](./agents.md) | [Nhật ký phiên (`session_log.md`)](./session_log.md)  
> **Cập nhật lần cuối:** 2026-12-17

---

## 1. Bảng Tổng quan Tiến độ (Dashboard)

> Đánh dấu `[x]` vào các mục bên dưới và cập nhật số lượng hoàn thành tại bảng này để theo dõi tiến độ tổng thể.

| Giai đoạn | Tên Milestone | Hoàn thành | Trạng thái | Cổng kiểm duyệt (Gate) |
| :---: | :--- | :---: | :---: | :--- |
| **M0** | Khởi tạo dự án & Tài liệu đặc tả | `3 / 3` | ✅ Hoàn tất | Có `SYSTEM_SPECIFICATION.md`, `roadmap.md`, `taskboard.md`, `agents.md`, `session_log.md` |
| **M1** | Dữ liệu ASAP + ASAP++ & EDA | `7 / 7` | ✅ Hoàn tất | Bộ dữ liệu chuẩn hóa 4 mục tiêu + chia 5-fold & LOPO |
| **M2** | Huấn luyện 2 Mô hình Baseline | `5 / 5` | ✅ Hoàn tất | Có bảng QWK/RMSE của TF-IDF/LightGBM & BERT-base |
| **M3** | Huấn luyện `DeBERTa-v3` & Xuất ONNX | `0 / 6` | ⬜ Chưa bắt đầu | Mean QWK ≥ 0.78, bản ONNX INT8 chạy CPU < 3.5s/bài |
| **M4** | Lập trình các Module Lõi Cục bộ | `0 / 7` | ⬜ Chưa bắt đầu | `file_parser`, `scorer`, `feedback`, `db` chạy pass unit test |
| **M5** | Giao diện Desktop `ttkbootstrap` (`main.py`) | `0 / 7` | ⬜ Chưa bắt đầu | Chạy `python main.py` mượt đủ 4 Tab + Xuất CSV |
| **M6** | Kiểm thử thực tế, QA Demo & Báo cáo TTNT | `0 / 6` | ⬜ Chưa bắt đầu | Pass 100% kịch bản demo & hoàn tất báo cáo/slide |
| **TỔNG** | **Toàn dự án** | **`15 / 41`** | **🔄 Đang triển khai (37%)** | — |

**Quy ước nhãn ưu tiên:**
- `[P0]` **Bắt buộc:** Phải hoàn thành để hệ thống chạy được và đủ điều kiện bảo vệ đồ án.
- `[P1]` **Quan trọng:** Nâng cao chất lượng học thuật và trải nghiệm demo (điểm cộng cao).
- `[P2]` **Mở rộng:** Tối ưu thêm nếu dư thời gian.

---

## 2. Chi tiết Tác vụ theo từng Giai đoạn

### M0: Khởi tạo & Đặc tả Hệ thống
- [x] `T0.1` `[P0]` Brainstorming yêu cầu và hoàn thiện [SYSTEM_SPECIFICATION.md](./SYSTEM_SPECIFICATION.md) (kiến trúc Desktop 100% Python tương tự `DemoProject`).
- [x] `T0.2` `[P0]` Lập lộ trình tổng thể và quản trị rủi ro tại [roadmap.md](./roadmap.md).
- [x] `T0.3` `[P0]` Lập bảng quản lý tác vụ chi tiết tại [taskboard.md](./taskboard.md).

---

### M1: Dữ liệu ASAP + ASAP++ & Tiền xử lý (Tuần 1)
- [x] `T1.1` `[P0]` Khởi tạo cấu trúc thư mục dự án (`models/`, `dataset/`, `training/`), tạo `.gitignore`, `.env.example` và `requirements.txt` cơ bản.
- [x] `T1.2` `[P0]` Tải bộ dữ liệu Kaggle ASAP (`training_set_rel3.tsv`) và bộ nhãn thành phần **ASAP++** (Sets 1–6) đặt vào `dataset/`.
- [x] `T1.3` `[P0]` Tạo `prompts_asap.json` chứa đầy đủ 8 bộ đề ASAP (`asap_set_id`, `code`, `title`, `prompt_text`, `raw_min`, `raw_max`).
- [x] `T1.4` `[P0]` Viết `training/01_eda_and_prepare_data.ipynb`: thống kê số bài, độ dài từ, phân bố điểm gốc của 8 bộ đề và lưu biểu đồ EDA cho báo cáo.
- [x] `T1.5` `[P0]` Ghép nhãn ASAP + ASAP++, ánh xạ về 4 mục tiêu (`overall`, `grammar`, `vocabulary`, `coherence`), chuẩn hóa Min-Max $[0, 1]$ và sinh 4 cột trọng số mặt nạ (`w_*`).
- [x] `T1.6` `[P0]` Viết hàm chuẩn hóa thẻ ẩn danh ASAP (`@PERSON1`, `@ORGANIZATION1`, `@LOCATION1`, `@DATE1`, `@CAPS1`, `@NUM1`...) thành từ tự nhiên, giữ nguyên lỗi chính tả/dấu câu gốc.
- [x] `T1.7` `[P0]` Chia tập cố định **5-Fold Stratified CV** (theo `essay_set` + mức điểm) và danh sách **LOPO** (8 tập Cross-prompt), xuất file `dataset/processed/asap_prepared.csv` để mọi mô hình dùng chung.

---

### M2: Độ đo & Các Mô hình Baseline Đối chứng (Tuần 2)
- [x] `T2.1` `[P0]` Viết `training/losses_and_metrics.py`: cài đặt chuẩn **QWK** (kèm hàm quy đổi ngược về thang điểm nguyên từng prompt), **RMSE**, **MAE**, **Pearson $r$**, **Spearman $\rho$**, và hàm mất mát **Weighted Masked Smooth L1 + Batch Pearson Loss**.
- [x] `T2.2` `[P0]` Kiểm thử đơn vị `losses_and_metrics.py` với dữ liệu giả để xác nhận QWK, quy đổi thang điểm và masked loss tính toán chính xác 100%.
- [x] `T2.3` `[P0]` Viết và chạy **Baseline 1** trong `training/02_train_baselines.py`: trích xuất `TF-IDF` (word + char n-grams) + đặc trưng ngôn ngữ thủ công → huấn luyện **Ridge Regression** & **LightGBM** trên 5-fold CV.
- [x] `T2.4` `[P1]` Viết và chạy **Baseline 2** trên Colab/Kaggle GPU: fine-tune `bert-base-uncased` Multi-Task (`max_length = 512`) trên cùng 5-fold CV.
- [x] `T2.5` `[P0]` Tổng hợp bảng kết quả thực nghiệm của Baseline 1 và Baseline 2 (Mean QWK trên 8 prompt, RMSE thang 0–10, Pearson $r$ cho 3 tiêu chí) vào Mục 4 bên dưới.

---

### M3: Huấn luyện `DeBERTa-v3-base` Multi-Task & Xuất ONNX (Tuần 3)
- [ ] `T3.1` `[P0]` Viết `training/03_train_deberta_v3.py`: kiến trúc `microsoft/deberta-v3-base` + Attention-masked Mean Pooling + Multi-Task Regression Head (4 đầu ra Sigmoid), hỗ trợ `max_length = 768`, Mixed Precision `fp16` và Gradient Accumulation.
- [ ] `T3.2` `[P0]` Huấn luyện `DeBERTa-v3-base` theo kịch bản **5-Fold Stratified CV** trên Colab/Kaggle GPU, lưu checkpoint tốt nhất theo Validation Mean QWK vào Google Drive.
- [ ] `T3.3` `[P1]` Chạy đánh giá **Cross-Prompt LOPO** (giữ lại từng bộ đề chưa thấy) để đo năng lực chấm đề bài tự do phục vụ báo cáo TTNT.
- [ ] `T3.4` `[P1]` Chạy phân tích lỗi (*Error Analysis*): kiểm tra 10–15 bài có sai số lớn nhất giữa máy và giám khảo (bài dài, lạc đề, lỗi viết tắt...) để ghi nhận trong báo cáo.
- [ ] `T3.5` `[P0]` Viết và chạy `training/export_onnx.py`: chuyển đổi checkpoint tốt nhất sang ONNX + lượng tử hóa **INT8**, kiểm chứng độ sụt giảm QWK < 0.005 so với bản PyTorch gốc.
- [ ] `T3.6` `[P0]` Tải thư mục trọng số (`models/deberta_aes_onnx/` + tokenizer) về máy cá nhân và đo tốc độ suy luận thực tế trên CPU (mục tiêu ≤ 3.5 giây/bài, RAM ≤ 1.5 GB).

---

### M4: Xây dựng Các Module Lõi Chạy Cục bộ trên Máy (Tuần 3 – 4)
- [ ] `T4.1` `[P0]` Viết `file_parser.py`: hỗ trợ trích xuất văn bản sạch từ `.txt`, `.docx` (`python-docx`) và `.pdf` (`PyMuPDF`), kèm tính thống kê (`word_count`, `sentence_count`, `avg_sentence_length`, `TTR`).
- [ ] `T4.2` `[P0]` Bổ sung kiểm tra ngoại lệ trong `file_parser.py`: giới hạn ≤ 5MB, từ chối file rỗng / sai định dạng, phát hiện PDF dạng ảnh quét (< 20 ký tự trích xuất) với thông báo lỗi rõ ràng.
- [ ] `T4.3` `[P0]` Viết `scorer.py` (`EssayScorer`): tự động chọn thiết bị (CUDA nếu có, ưu tiên ONNX-CPU), hỗ trợ **Sliding Window + Mean Pooling** cho bài > 768 tokens, trả về `ScoreResult` (4 điểm thang 0–10 + quy đổi điểm gốc ASAP).
- [ ] `T4.4` `[P0]` Viết `feedback.py` (`FeedbackEngine`): tích hợp `google-genai` (`gemini-2.5-flash`) với *Score-grounded Prompting* + JSON Schema cố định, đọc `GEMINI_API_KEY` từ `.env`, cấu hình timeout 15 giây.
- [ ] `T4.5` `[P0]` Cài đặt cơ chế **Local Fallback** trong `feedback.py`: tự động sinh nhận xét theo khung mức điểm + thống kê ngôn ngữ khi máy offline, tắt LLM, chưa nhập API key hoặc gặp lỗi 429/timeout.
- [ ] `T4.6` `[P0]` Viết `db.py`: cài đặt `create_database()`, `save_result()`, `load_all_results()`, `update_feedback()`, `delete_result()` và `export_clean_csv()` (14 cột sạch chuẩn `utf-8-sig` + `QUOTE_ALL`, bắt ngoại lệ `PermissionError` khi Excel đang mở file).
- [ ] `T4.7` `[P1]` Viết script test nhanh CLI (`test_pipeline.py`) chạy kiểm chứng chuỗi `file_parser → scorer → feedback → db` ở cả 2 chế độ **Online (Gemini)** và **Offline (Fallback)**.

---

### M5: Xây dựng Ứng dụng Desktop `ttkbootstrap` (`main.py`) (Tuần 5)
- [ ] `T5.1` `[P0]` Dựng khung cửa sổ chính `main.py` (`ttkbootstrap`, chủ đề `flatly`, kích thước `1150×720`, 4 Tab `ttk.Notebook`, thanh trạng thái dưới đáy) và nạp mô hình DeBERTa-v3 trên luồng nền lúc khởi động.
- [ ] `T5.2` `[P0]` Hoàn thiện **Tab 1 — Chấm bài đơn lẻ**: chọn 8 đề ASAP / nhập đề tự do, nhập văn bản trực tiếp (có đếm từ) hoặc chọn 1 file (`.txt`/`.docx`/`.pdf`), công tắc Gemini, hiển thị 4 điểm + nhận xét + gợi ý sửa.
- [ ] `T5.3` `[P1]` Tích hợp biểu đồ điểm 3 tiêu chí (`matplotlib` nhúng bằng `FigureCanvasTkAgg`) vào khung kết quả Tab 1 và cửa sổ chi tiết.
- [ ] `T5.4` `[P0]` Hoàn thiện **Tab 2 — Chấm hàng loạt**: chọn nhiều tệp (`askopenfilenames`) hoặc cả thư mục (`askdirectory`), chạy trên `threading.Thread` + `root.after()`, hiển thị `Progressbar`, nút Dừng, bảng `Treeview`, xử lý bỏ qua file lỗi và thống kê lô + nút Xuất CSV lô.
- [ ] `T5.5` `[P0]` Hoàn thiện **Cửa sổ chi tiết (`Toplevel`)**: mở khi nhấp đúp một dòng ở Tab 2 hoặc Tab 3; xem toàn văn bài luận, điểm chi tiết, gợi ý sửa lỗi và nút *"✨ Tạo / Cập nhật giải thích Gemini"* lưu thẳng lại vào `ketqua_chamdiem.csv`.
- [ ] `T5.6` `[P0]` Hoàn thiện **Tab 3 — Lịch sử & Xuất CSV**: tải dữ liệu `ketqua_chamdiem.csv` vào `Treeview`, tìm kiếm theo tên bài/học sinh, lọc theo đề bài, xóa bản ghi và nút **"💾 Xuất CSV báo cáo"** (`asksaveasfilename`).
- [ ] `T5.7` `[P1]` Hoàn thiện **Tab 4 — Cài đặt & Hệ thống**: hiển thị đường dẫn & thiết bị chạy mô hình, nhập/lưu `GEMINI_API_KEY` vào `.env`, nút *"Kiểm tra kết nối Gemini"* và nút mở thư mục dự án.

---

### M6: Kiểm thử Nghiệm thu, Đánh giá Định tính & Báo cáo TTNT (Tuần 6)
- [ ] `T6.1` `[P0]` Chuẩn bị bộ dữ liệu demo mẫu (`demo_samples/`): 10–15 bài luận tiếng Anh đa dạng chất lượng (yếu/TB/khá/giỏi) dưới đủ 3 định dạng `.txt`, `.docx`, `.pdf` + 1 file PDF ảnh quét để kiểm chứng ngoại lệ.
- [ ] `T6.2` `[P0]` Thực hiện đầy đủ **Checklist Kiểm thử Nghiệm thu (Mục 3 bên dưới)** trực tiếp trên máy cá nhân.
- [ ] `T6.3` `[P1]` Đánh giá định tính chất lượng nhận xét của Gemini trên 30–50 bài luận mẫu (độ khớp giữa nhận xét và điểm DeBERTa-v3, tỷ lệ trích dẫn đúng câu gốc không bịa lỗi).
- [ ] `T6.4` `[P0]` Hoàn thiện `README.md` hướng dẫn cài đặt từng bước (`pip install -r requirements.txt`, chép trọng số vào `models/`, cấu hình `.env`, chạy `python main.py`).
- [ ] `T6.5` `[P0]` Viết báo cáo đồ án môn TTNT (tổng hợp kiến trúc, phương pháp ASAP/ASAP++, bảng so sánh QWK/RMSE giữa các mô hình, biểu đồ EDA, phân tích lỗi và ảnh chụp giao diện thực tế).
- [ ] `T6.6` `[P0]` Thiết kế slide thuyết trình và diễn tập chạy demo trực tiếp từ PyCharm trên máy cá nhân.

---

## 3. Checklist Kiểm thử Nghiệm thu trước khi Demo (QA Gate)

- [ ] **QA-01 (Khởi động):** Chạy `python main.py` trong PyCharm/terminal — cửa sổ mở trong < 1 giây, thanh trạng thái tự chuyển từ *"Đang nạp AI"* sang *"Sẵn sàng"*.
- [ ] **QA-02 (Chấm đơn lẻ — Text + Đề ASAP):** Dán bài luận Set 1 → trả đủ 4 điểm (0–10) + điểm gốc quy đổi (`x/12`) + biểu đồ + nhận xét Gemini hợp lý.
- [ ] **QA-03 (Chấm đơn lẻ — Đề tự do + File `.docx`/`.pdf`):** Mở 1 file `.docx` và 1 file `.pdf` với đề tự do → trích xuất đúng văn bản và chấm bình thường (`Diem_ASAP_Goc = "-"`).
- [ ] **QA-04 (Chấm hàng loạt hỗn hợp):** Chọn lô 15 file gồm `.txt`, `.docx`, `.pdf` kèm 1 file PDF ảnh quét & 1 file rỗng → thanh tiến độ chạy mượt không đơ cửa sổ, 2 file lỗi được báo rõ nguyên nhân, 13 file hợp lệ chấm thành công.
- [ ] **QA-05 (Chế độ Offline / Không API Key):** Ngắt Wi-Fi (hoặc xóa `GEMINI_API_KEY`) → ứng dụng vẫn chấm chuẩn 4 điểm DeBERTa-v3 và hiển thị nhận xét `Local Fallback` không bị crash.
- [ ] **QA-06 (Tạo giải thích bổ sung):** Nhấp đúp 1 bài chấm nhanh offline trong bảng → bấm *"✨ Tạo giải thích Gemini"* khi có mạng → cập nhật thành công và lưu lại vào `ketqua_chamdiem.csv`.
- [ ] **QA-07 (Excel & Tiếng Việt):** Bấm **"💾 Xuất CSV báo cáo"** rồi mở trực tiếp bằng Microsoft Excel trên Windows → hiển thị đúng tiếng Việt có dấu, không lệch/vỡ cột.
- [ ] **QA-08 (Khóa file Excel):** Giữ nguyên file `ketqua_chamdiem.csv` đang mở trong Excel rồi bấm Chấm bài → hiện hộp thoại cảnh báo thân thiện thay vì văng lỗi Python.

---

## 4. Nhật ký Thực nghiệm AI & Tiến độ (Progress & Experiment Log)

### 4.1. Bảng ghi nhận kết quả thực nghiệm mô hình (Điền ở M2 & M3)

| Phiên bản / Mô hình | Kịch bản đánh giá | Mean QWK (Overall) | RMSE (0–10) | MAE (0–10) | Pearson $r$ (Grammar) | Pearson $r$ (Vocab) | Pearson $r$ (Coherence) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline 1: TF-IDF + Linguistic + Ridge | 5-Fold CV | `0.7511` (`0.7508±0.0054`) | `1.3061` | `0.9781` | `0.7665` | `0.7600` | `0.8084` | 45k sparse, 39.7s CPU; 3-Trait TB `r=0.7783` |
| Baseline 1: TF-IDF + Linguistic + LightGBM | 5-Fold CV | `0.7602` (`0.7598±0.0049`) | `1.2990` | `0.9635` | `0.7566` | `0.7536` | `0.7988` | 192 dense SVD+Ling, 27.1s CPU; 3-Trait TB `r=0.7697` |
| Baseline 2: `bert-base-uncased` Multi-Task | 5-Fold CV | `0.7772` (`0.7770±0.0051`) | `1.2618` | `0.9492` | `0.8004` | `0.7906` | `0.8248` | `max_len=512`, FP16 RTX 3050; 3-Trait TB `r=0.8053` |
| **Proposed: `deberta-v3-base` Multi-Task** | **5-Fold CV** | _chưa chạy_ | — | — | — | — | — | — |
| Proposed: `deberta-v3-base` (ONNX INT8) | 5-Fold / Test | _chưa chạy_ | — | — | — | — | — | Đo độ lệch QWK & tốc độ CPU |
| Proposed: `deberta-v3-base` Multi-Task | Cross-prompt LOPO | _chưa chạy_ | — | — | — | — | — | 8-prompt mean |

### 4.2. Nhật ký làm việc

| Ngày | Giai đoạn / Task đã làm | Kết quả đạt được | Vấn đề / Việc cần làm tiếp theo |
| :---: | :--- | :--- | :--- |
| 2026-12-14 | `T0.1` – `T0.3`, `T1.1`, `T1.3` | Hoàn thành `SYSTEM_SPECIFICATION.md` (v2.0 Desktop Python), `roadmap.md`, `taskboard.md`, `agents.md`, `session_log.md`, khung thư mục dự án và `prompts_asap.json` (8 bộ đề ASAP). | Thực hiện `T1.2`: tải dữ liệu Kaggle ASAP + ASAP++ vào `dataset/raw/`, sau đó làm `T1.4` – `T1.7` (hoặc song song M4). |
| 2026-12-14 | `T1.2` | Tải `training_set_rel3.tsv` (12.978 bài, 8 sets, 15.58 MB) vào `dataset/raw/` và 6 tệp chính thức ASAP++ (`Prompt-1.csv`–`Prompt-6.csv`) vào `dataset/raw/asap_pp_traits/`; xác thực khớp 10.685/10.686 `essay_id` (Sets 1–6) và đủ trait gốc Sets 7–8. | Tiếp tục `T1.4` – `T1.7`: viết & chạy `training/01_eda_and_prepare_data.ipynb` (lưu ý đọc TSV bằng `cp1252`/`ISO-8859-1` + `QUOTE_NONE`, chuẩn hóa cột `EssayID`/`Essay ID` và xử lý ID trùng `4355`/thiếu `4365` ở `Prompt-2.csv`). |
| 2026-12-14 | `T1.4` | Viết và thực thi thành công `training/01_eda_and_prepare_data.ipynb` (10/10 cell, 0 lỗi/cảnh báo) trên toàn bộ 12.978 bài ASAP + ASAP++; xuất 5 biểu đồ EDA 300 DPI (`fig01`–`fig05`) và 2 bảng CSV tổng hợp tại `docs/figures/eda/`. | Triển khai tiếp `T1.5` (ghép nhãn ASAP + ASAP++, ánh xạ 4 mục tiêu, Min-Max & trọng số mặt nạ `w_*`), `T1.6` và `T1.7` trong cùng notebook để xuất `dataset/processed/asap_prepared.csv`. |
| 2026-12-14 | `T1.5` | Bổ sung và chạy Phần 6 trong `training/01_eda_and_prepare_data.ipynb`: ghép 12.978 bài ASAP + ASAP++ (Sets 1–6) & trait gốc (Sets 7–8), ánh xạ 4 mục tiêu `y_*` chuẩn hóa Min-Max $[0, 1]$, sinh 4 trọng số `w_*`, pass 6/6 nhóm assertion, lưu `dataset/processed/asap_targets_t15.csv` & `docs/figures/eda/fig06_normalized_targets_by_set.png`. | Thực hiện `T1.6` (chuẩn hóa thẻ ẩn danh `@PERSON1`, `@CAPS1`... thành từ tự nhiên, giữ nguyên chính tả/dấu câu gốc) và `T1.7` (chia 5-Fold Stratified CV & LOPO → xuất `dataset/processed/asap_prepared.csv`). |
| 2026-12-14 | `T1.6` | Viết module `training/text_preprocessing.py` (`preprocess_asap_essay`, `normalize_asap_entities`, `repair_encoding_artifacts`) xử lý 100% 14 nhóm thẻ ẩn danh (`64.166 → 0`) + khôi phục 15.000+ byte `cp1252`/mojibake dấu nháy mà vẫn giữ nguyên lỗi chính tả/stopwords/dấu câu; tích hợp & chạy Phần 7 trong `01_eda_and_prepare_data.ipynb` (15/15 cell pass), lưu `dataset/processed/asap_cleaned_t16.csv`. | Hoàn tất tác vụ cuối cùng của M1 (`T1.7`): chia cố định **5-Fold Stratified CV** & **Cross-Prompt LOPO**, xuất `dataset/processed/asap_prepared.csv`. |
| 2026-12-14 | `T1.7` (**Đóng cổng M1**) | Hoàn tất Phần 8 trong `01_eda_and_prepare_data.ipynb` (18/18 cell pass, 0 lỗi): chia cố định 5-Fold Stratified CV (`2.596/2.596/2.596/2.595/2.595`, lệch TB `< 0.01` ở mọi Set, zero leakage) và 8 tập LOPO; xuất `dataset/processed/asap_prepared.csv` (`12.978 × 26`), `folds.csv`, `lopo_splits.json` và `fig07`. **Hoàn tất Milestone M1 (`7/7`)**. | Chuyển sang **M2** (`T2.1`–`T2.2`: viết & unit-test `training/losses_and_metrics.py`, rồi `T2.3` Baseline 1 TF-IDF/Ridge/LightGBM), hoặc triển khai song song **M4** cục bộ. |
| 2026-12-16 | `T2.1` | Hoàn thiện `training/losses_and_metrics.py`: bộ quy đổi thang điểm ASAP (`normalize_asap_score`, `denormalize_asap_score`, `to_scale_10`), 5 độ đo thuần NumPy (`compute_qwk`, `compute_rmse`, `compute_mae`, `compute_pearson`, `compute_spearman`), `evaluate_predictions()` và hàm mất mát `WeightedMaskedMultiTaskLoss(nn.Module)` (kèm bản NumPy tham chiếu); smoke-test pass 100% trên 12.978 dòng `asap_prepared.csv`. | Thực hiện `T2.2` (viết bộ unit test chính thức kiểm chứng chéo QWK/sklearn, Pearson/Spearman/scipy và gradient PyTorch `loss.backward()`), sau đó sang `T2.3` (Baseline 1 TF-IDF + Ridge/LightGBM). |
| 2026-12-16 | `T2.2` | Viết và chạy `training/test_losses_and_metrics.py` (`25` ca unit test, cài thêm `scikit-learn 1.10.0` & `scipy 1.18.1` vào `.venv`): pass **24/24** ca thực thi (1 ca autograd PyTorch tự bật khi chạy trên Colab/máy có `torch`), khớp `< 1e-12` với `cohen_kappa_score(..., weights="quadratic")`, `pearsonr`, `spearmanr`, quy đổi 123 mức điểm nguyên và đạo hàm số = `0.0` tại ô bị che `w = 0`. | Chuyển sang `T2.3`: viết & chạy **Baseline 1** (`training/02_train_baselines.py` — TF-IDF + đặc trưng ngôn ngữ thủ công → Ridge & LightGBM trên 5-Fold CV). |
| 2026-12-16 | `T2.3` | Viết và chạy thành công **Baseline 1** trong `training/02_train_baselines.py` (5-Fold CV trên 12.978 bài, zero-leakage fit nội bộ từng fold, dùng trọng số mặt nạ `w_*`): **Ridge** đạt Mean QWK `0.7511` (`RMSE10=1.3061`, `3-Trait r=0.7783`), **LightGBM** đạt Mean QWK `0.7602` (`RMSE10=1.2990`, `3-Trait r=0.7697`); xuất OOF CSV, JSON metrics & feature importance vào `training/results/baselines/`. | Chuyển sang `T2.4` (viết & chạy **Baseline 2**: `bert-base-uncased` Multi-Task trên Colab/Kaggle GPU) và `T2.5` tổng hợp bảng đối chứng Baseline 1 vs Baseline 2. |
| 2026-12-17 | `T2.4`, `T2.5` (**Đóng cổng M2**) | Cài `torch 2.11.0+cu128` + `transformers 5.27.1` vào `.venv`, xác nhận **25/25 unit test** `T2.2` pass (kể cả autograd PyTorch). Viết & huấn luyện đủ **5-Fold CV** **Baseline 2 (`bert-base-uncased` Multi-Task, `max_len=512`)** trên RTX 3050: **Mean QWK = `0.7772`** (`0.7770±0.0051`), **RMSE10 = `1.2618`**, **MAE10 = `0.9492`**, **3-Trait TB `r=0.8053`** (vượt Baseline 1 trên 5/5 fold). Viết `training/summarize_baselines.py`, xuất CSV & biểu đồ `fig08_m2_baselines_comparison.png`. **Hoàn tất Milestone M2 (`5/5`)**. | Chuyển sang **M3** (`T3.1`–`T3.6`: `microsoft/deberta-v3-base` Multi-Task `max_length=768`, 5-Fold CV & LOPO, phân tích lỗi & xuất ONNX INT8), hoặc triển khai song song **M4** (các module lõi cục bộ `file_parser.py`, `db.py`, `feedback.py`). |
| _YYYY-MM-DD_ | — | — | — |
