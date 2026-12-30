# Kịch bản Slide Thuyết trình & Diễn tập Demo PyCharm (`T6.6`)

> **Trình chiếu trực tiếp 16:9 (mở bằng Chrome/Edge, phím `←`/`→` chuyển slide, `Ctrl+P` xuất PDF):** [SLIDE_BAO_VE_TTNT.html](./SLIDE_BAO_VE_TTNT.html)  
> **Thời lượng khuyến nghị:** **12–15 phút** (`8 phút` thuyết trình 14 slide + `4–5 phút` demo trực tiếp trên PyCharm + `2–3 phút` hỏi đáp)

---

## PHẦN 1. DÀN Ý 14 SLIDE & LỜI THUYẾT TRÌNH (SPEAKER NOTES)

### Slide 1 — Trang bìa
- **Tiêu đề:** HỆ THỐNG TỰ ĐỘNG CHẤM ĐIỂM BÀI LUẬN TIẾNG ANH ĐA TIÊU CHÍ (AES)
- **Phụ đề:** Kiến trúc AI Lai: `DeBERTa-v3-base` ONNX INT8 Cục bộ & `Gemini API` Score-grounded Feedback
- **Thông tin nhóm:** Môn Trí tuệ Nhân tạo (TTNT) · Thành viên 1 (`[@Dev]`) & Thành viên 2 (`[@Data]`) *(điền tên & MSSV)*
- **Lời nói (~20s):** Kính chào thầy/cô. Nhóm em xin trình bày đồ án môn TTNT: xây dựng hệ thống tự động chấm bài luận tiếng Anh đa tiêu chí chạy trực tiếp trên laptop cá nhân bằng ứng dụng Desktop 100% Python.

### Slide 2 — Đặt vấn đề & Động lực (Tại sao cần Kiến trúc AI Lai?)
- **Nội dung:**
  - Chấm bài luận thủ công tốn thời gian, dễ lệch chuẩn khi chấm lô lớn.
  - Dùng thuần LLM (GPT/Gemini) dễ trôi điểm (*non-deterministic*), tốn phí API, lỗi 429 khi chấm cả lớp và không dùng được khi offline.
  - Dùng thuần Transformer chấm rất ổn định nhưng là "hộp đen", thiếu giải thích sửa lỗi.
  - **Giải pháp AI Lai:** `DeBERTa-v3-base` ONNX INT8 cục bộ chấm 4 điểm định lượng chuẩn + `Gemini API` (kèm `Local Fallback`) giải thích bám sát đúng 4 điểm đó.
- **Lời nói (~40s):** Điểm cốt lõi của đồ án là tách bạch hai trách nhiệm: chấm điểm phải ổn định, khách quan và chạy được offline; còn giải thích sửa lỗi tận dụng LLM nhưng bị khóa chặt theo 4 điểm của DeBERTa để không bao giờ mâu thuẫn.

### Slide 3 — Bộ dữ liệu Kaggle ASAP + ASAP++ (`12.978` bài, 8 bộ đề)
- **Hình hiển thị:** `fig01_essay_counts_by_set.png` & `fig03_score_distributions_8sets.png`
- **Điểm nhấn:** 12.978 bài luận 3 thể loại (*Persuasive, Source-Dependent, Narrative*), 8 thang điểm khác nhau (`0–3` đến `0–60`); ghép nhãn thành phần **ASAP++** (Sets 1–6, khớp `10.685/10.686`) + nhãn gốc Sets 7–8. Set 8 dài TB `606.5` từ (`83.4% > 512 tok`).
- **Lời nói (~40s):** Chúng em chọn bộ chuẩn quốc tế ASAP kết hợp ASAP++ để chấm đồng thời điểm tổng và 3 tiêu chí thành phần. EDA cho thấy 83.4% bài Set 8 vượt quá ngưỡng 512 token của BERT, đây là lý do kỹ thuật trực tiếp dẫn tới thiết kế `max_length=768` + Sliding Window.

### Slide 4 — Tiền xử lý Khoa học & Chia tập Không Rò rỉ (`T1.5` – `T1.7`)
- **Hình hiển thị:** `fig07_cv_and_lopo_splits.png`
- **Điểm nhấn:**
  - Chuẩn hóa Min-Max $[0, 1]$ + trọng số mặt nạ `w_*` (hạ `0.5` cho Grammar/Vocab ở Sets 3–6, `0.0` cho 1 mẫu thiếu trait `ID=4365`).
  - Xử lý sạch `64.166 → 0` thẻ ẩn danh `@PERSON1`, `@ORG1`... thành từ tự nhiên; **KHÔNG xóa stopwords, KHÔNG sửa chính tả**.
  - Bộ chia cố định dùng chung cho cả 4 mô hình: **5-Fold Stratified CV** (lệch TB `< 0.01`) & **8-Prompt Cross-Prompt LOPO**.
- **Lời nói (~40s):** Với bài toán AES, lỗi chính tả và hư từ chính là tín hiệu đánh giá Ngữ pháp và Từ vựng, nên nhóm tuyệt đối giữ nguyên văn bản gốc, chỉ khử thẻ ẩn danh `@TAG` của Kaggle để tránh lệch miền khi chấm bài thật của sinh viên.

### Slide 5 — Kiến trúc `DeBERTa-v3-base` Multi-Task & Hàm Mất mát
- **Nội dung:**
  - Đầu vào Cross-Prompt: `[CLS] Prompt: <đề_bài> [SEP] Essay: <bài_luận> [SEP]`
  - Backbone `deberta-v3-base` + **Attention-Masked Mean Pooling** + Multi-Task Head (`768 → 256 → 4 Sigmoid`).
  - **Right-Aligned Sliding Window (`768/384`):** Căn lề phải cửa sổ cuối để không tạo mẩu đuôi ngắn gây tụt QWK Set 8.
  - Hàm mất mát: $\mathcal{L} = \mathcal{L}_{\text{Masked Smooth L1}} + 0.2 \cdot \mathcal{L}_{\text{Batch Pearson}}$.
- **Lời nói (~45s):** Kết hợp Smooth L1 và Batch Pearson giúp mô hình vừa bám sát điểm tuyệt đối vừa giữ chuẩn thứ tự xếp hạng bài viết. Cửa sổ trượt căn lề phải giúp giữ nguyên độ dài 768 token cho mọi lát cắt ở các bài dài > 800 từ.

### Slide 6 — Kết quả 5-Fold CV: `DeBERTa-v3` Vượt Toàn bộ 3 Baseline trên 8/8 Bộ đề
- **Hình hiển thị:** `fig09_m3_all_models_comparison.png`
- **Bảng số liệu:**
  - Ridge: `QWK 0.7511` | `RMSE10 1.3061` | `3-Trait r 0.7783`
  - LightGBM: `QWK 0.7602` | `RMSE10 1.2990` | `3-Trait r 0.7697`
  - BERT-base (`512`): `QWK 0.7772` | `RMSE10 1.2618` | `3-Trait r 0.8053`
  - **`DeBERTa-v3` (`768`+SW):** **`QWK 0.7962` (`±0.0056`)** | **`RMSE10 1.2261`** | **`3-Trait r 0.8211`**
- **Lời nói (~45s):** Trên cùng 5-Fold CV, DeBERTa-v3 vượt mục tiêu `0.78` và thắng cả 3 baseline trên toàn bộ 8/8 bộ đề, bứt phá mạnh nhất ở Set 1 (`+0.033`) và Set 8 (`+0.030`) nhờ đọc trọn vẹn văn bản dài.

### Slide 7 — Đánh giá Cross-Prompt LOPO (`T3.3`) & Phân tích Lỗi (`T3.4`)
- **Hình hiển thị:** `fig10_m3_lopo_and_error_analysis.png`
- **Điểm nhấn:**
  - **LOPO (8 đề chưa thấy):** Mean QWK = `0.5382`, nhưng **Within-Prompt Overall $r = 0.7692$**, **3-Trait $r = 0.7333$** (Set 8 vẫn đạt $r = 0.7248$) → mô hình giữ tốt năng lực xếp hạng bài mới, giảm QWK chủ yếu do dịch chuyển thang rubric/độ dài.
  - **Error Analysis Top-20 (100% ở Set 3–4 thang `0–3`):** `40%` nhiễu nhãn gốc ASAP (`ID=9870` 5 từ mà nhãn `3/3`), `30%` thang `0–3` thô & chấm gắt, `15%` bài ngắn đúng từ khóa, `10%` lạc hướng nguồn, `5%` thiên lệch độ dài.
- **Lời nói (~50s):** Phân tích LOPO cho thấy phát hiện rất thú vị: ngay trên đề chưa bao giờ thấy, tương quan xếp hạng trong từng đề vẫn đạt `0.77`. Còn phân tích Top-20 lỗi chỉ ra tới 40% xuất phát từ nhiễu nhãn gốc Kaggle, còn nhóm bài nghị luận/tự sự dài có MAE chỉ `0.51–0.79` điểm/10.

### Slide 8 — Khắc phục Activation Outlier & Tối ưu ONNX INT8 cho CPU (`T3.5`, `T3.6`)
- **Nội dung:**
  - Thách thức: DeBERTa-v3 có *activation outlier* cực lớn ở tầng FFN (`act_max = 221.3`), khiến lượng tử hóa động INT8 chuẩn hỏng hoàn toàn (`max_diff = 0.78`).
  - Giải pháp: **Weight-Only INT8 (`MatMulNBitsQuantizer`, block=128)** + **FP16 Word Embeddings** (giữ activation & head FP32).
  - Kết quả trên `2.595` bài Fold 4: **`702.95 → 328.84 MB` (`-53.2%`)**, **ONNX QWK = `0.8011` vs PyTorch `0.7998` (`Δ = -0.00130 < 0.005`)**, chạy CPU **`0.855s/bài`**, RAM **`1.03 GB`**.
- **Lời nói (~45s):** Đây là điểm kỹ thuật nhóm em tâm đắc nhất: thay vì dùng lượng tử hóa động mặc định bị vỡ do outlier, nhóm áp dụng Weight-Only INT8 kết hợp nén bảng từ vựng FP16 giúp giảm hơn nửa dung lượng, gần như không giảm QWK và chạy CPU dưới 1 giây mỗi bài.

### Slide 9 — Giải thích `Gemini API` (Score-grounded) & `Local Fallback` (`T4.4`, `T4.5`, `T6.3`)
- **Nội dung:**
  - Khóa cứng 4 điểm DeBERTa-v3, JSON Schema cố định (`gemini-3.5-flash-lite`, `temperature=0.2`, timeout `15s`), chống prompt injection, yêu cầu trích dẫn nguyên văn tiếng Anh.
  - Khi offline / thiếu API key / HTTP 429 → tự chuyển `Local Fallback` 4 khung điểm + thống kê ngôn ngữ (`1.2 ms/bài`).
  - Đánh giá Live trên **40 bài Fold 4 phân tầng (`T6.3`)**: **`39/40` (`97.5%`) Live Gemini + `1/40` tự cứu bằng Fallback**, **`98.6%` (`145/147`) trích dẫn nguyên văn chính xác không bịa lỗi**, **`40/40` (`100%`) chuẩn JSON Schema**, **`37/40` (`92.5%`) khớp khung điểm**, tốc độ TB `3.18s/bài`.

### Slide 10 — Kiến trúc Ứng dụng Desktop 100% Python (`main.py`)
- **Hình hiển thị:** `gui_tab1_single_scoring.png`
- **Điểm nhấn:** Chạy 1 lệnh `python main.py` (không cần Web server / DB server); 5 module độc lập (`file_parser`, `scorer`, `feedback`, `db`, `main`); 100% đa luồng an toàn (`daemon=True` + `SimpleQueue` + `root.after`), khởi chạy cửa sổ `< 1s` (`0.727s`) không nạp PyTorch.

### Slide 11 — Chấm Hàng loạt, Xem Chi tiết & Xuất CSV Chuẩn Excel
- **Hình hiển thị:** `gui_tab2_batch_scoring.png` & `gui_detail_window.png`
- **Điểm nhấn:** Chấm 15 tệp hỗn hợp (`.txt`/`.docx`/`.pdf` + 3 tệp lỗi) trong `9.88s`, bắt chuẩn PDF ảnh quét / tệp rỗng / sai định dạng; `DetailWindow` xem toàn văn + biểu đồ + cập nhật Gemini; CSV `utf-8-sig` + `QUOTE_ALL` + bắt `PermissionError` khi Excel mở file.

### Slide 12 — Kiểm thử Tự động (`52/52 PASS`) & Biên bản QA (`8/8 PASS`)
- **Hình hiển thị:** `gui_tab3_history.png` & `gui_tab4_settings.png`
- **Điểm nhấn:**
  - `test_losses_and_metrics`: `25/25`, `test_m3_pipeline`: `2/2`, `test_m4_modules`: `18/18`, `test_m5_gui`: `7/7` (**52/52 PASS**).
  - Toàn bộ `QA-01 → QA-08` trên 15 tệp `demo_samples/` đạt **8/8**, phát hiện và sửa ngay lỗi hẹp cột Tab 3 trên Windows DPI.

### Slide 13 — Kịch bản Demo Trực tiếp trên PyCharm
- Tóm tắt 5 bước demo live (chi tiết ở Phần 2 bên dưới).

### Slide 14 — Kết luận, Hạn chế & Hướng Phát triển
- Tổng kết 4 thành tựu chính (`QWK 0.7962`, `ONNX 0.855s/1.03GB`, `Desktop App 52/52 PASS`, `Error & LOPO Analysis`).
- 4 hướng mở rộng: thêm source passage cho Sets 3–6, adversarial off-topic training, zero-shot calibration cho LOPO, và tích hợp OCR cho PDF scan.

---

## PHẦN 2. KỊCH BẢN DIỄN TẬP DEMO TRỰC TIẾP TRÊN PYCHARM (`0:00 → 5:00`)

### Checklist Chuẩn bị 5 Phút trước khi Lên Bảo vệ
1. Mở sẵn dự án `TTNT` trong **PyCharm**, kiểm tra Interpreter là `.venv\Scripts\python.exe`.
2. Xác nhận `models/deberta_aes_onnx/model_quantized.onnx` có mặt (`328.8 MB`).
3. Xóa (hoặc dời) `ketqua_chamdiem.csv` cũ để Tab Lịch sử sạch sẽ lúc bắt đầu demo.
4. *(Nếu có mạng + API Key)* Kiểm tra Tab 4 → **Kiểm tra kết nối Gemini** báo `✅`. *(Nếu phòng thi không có Wi-Fi → càng tốt để demo mạnh tính năng 100% Offline Local Fallback!)*
5. Mở sẵn thư mục `demo_samples/` để chọn tệp nhanh gọn.

### Kịch bản Trình diễn Từng Phút

| Mốc thời gian | Thao tác trực tiếp trên PyCharm / App | Điểm nhấn nói với Giảng viên |
| :---: | :--- | :--- |
| **0:00 – 0:30** | Bấm nút **Run `main.py`** trong PyCharm. | *"Cửa sổ bật lên ngay trong chưa đầy 1 giây vì mô hình ONNX INT8 được nạp ở luồng nền, không import PyTorch."* Chỉ vào góc phải chuyển `✅ Sẵn sàng (ONNX-CPU)`. |
| **0:30 – 1:30** | **Tab 1 — Chấm đơn lẻ (ASAP Set 1):** Bấm **Mở file** → chọn `demo_samples/02_set1_good_computers.txt` (503 từ, điểm thật `12/12`) → bấm **Chấm bài**. | Chỉ vào tốc độ (~`1.1s` CPU), điểm **`9.3/10`** quy đổi **`11/12`** sát giám khảo, biểu đồ 3 tiêu chí `matplotlib` và nhận xét. *(Nếu có thời gian, chấm nhanh thêm `01_set1_weak_computers.txt` → `3.3/10`, `5/12` để thấy độ phân tách rõ bài giỏi vs bài yếu!)* |
| **1:30 – 2:15** | **Tab 1 — Đề bài tự do + `.docx`:** Đổi dropdown sang **Đề bài tự do (Cross-prompt)**, dán đề *"Should universities allow students to use AI tools?"*, mở `demo_samples/11_free_prompt_ai_education_strong.docx` → bấm **Chấm bài**. | *"Hệ thống đọc trực tiếp file Word và chấm đề tự do chưa từng có trong ASAP: đạt `8.4/10`, cột ASAP tự ghi `-`."* |
| **2:15 – 3:30** | **Tab 2 — Chấm hàng loạt 15 tệp hỗn hợp:** Bấm **Chọn thư mục** → chọn `demo_samples/` (15 tệp gồm `.txt`, `.docx`, `.pdf`, 1 bài dài 848 từ Set 8 + 3 tệp lỗi) → bấm **Bắt đầu chấm lô**. | *"Mặc định tắt Gemini để chấm lô siêu nhanh ~10 giây trên CPU; UI vẫn cuộn mượt không treo. 12 bài hợp lệ thành công, còn 3 tệp lỗi (`13_scanned_image_only.pdf`, `14_empty_sample.txt`, `15_unsupported_format.png`) được tô đỏ báo rõ nguyên nhân không làm sập lô."* Nhấp đúp dòng 13 để hiện hộp thoại giải thích lỗi PDF scan. |
| **3:30 – 4:15** | **Cửa sổ chi tiết & Tab 3 Lịch sử:** Nhấp đúp bài `10_set8_long_sliding_window.pdf` (hoặc `02_set1_good_computers.txt`) mở `DetailWindow` → *(nếu có API key bấm **✨ Tạo giải thích Gemini**)*. Sang **Tab 3**, lọc theo `Tu_Do` / tìm kiếm, rồi bấm **💾 Xuất CSV báo cáo** → mở file CSV bằng **Microsoft Excel**. | *"File CSV xuất đúng 14 cột sạch, hiển thị tiếng Việt có dấu chuẩn trên Excel không lệch cột nhờ `utf-8-sig` và `QUOTE_ALL`."* |
| **4:15 – 5:00** | *(Tùy chọn chốt điểm cộng QA-08)* Giữ nguyên `ketqua_chamdiem.csv` mở trong Excel → quay lại Tab 1 bấm chấm 1 bài → hiện cảnh báo thân thiện không crash; hoặc mở **Tab 4** cho xem cấu hình hệ thống. | *"Ngay cả khi giáo viên quên đóng Excel đang khóa file, phần mềm vẫn giữ điểm trên màn hình và cho bấm Lưu lại thay vì văng lỗi."* |

---

## PHẦN 3. NGÂN HÀNG 10 CÂU HỎI PHẢN BIỆN THƯỜNG GẶP & TRẢ LỜI CHUẨN

1. **Hỏi: Tại sao không gọi thẳng ChatGPT / Gemini chấm điểm luôn mà phải mất công huấn luyện `DeBERTa-v3`?**
   - **Trả lời:** LLM sinh văn bản có tính ngẫu nhiên (chấm cùng 1 bài hai lần có thể lệch điểm), tốn chi phí/rate-limit HTTP 429 khi chấm cả lớp, không chạy được khi offline và chưa được hiệu chỉnh trên 12.978 nhãn chuẩn ASAP/ASAP++. `DeBERTa-v3` ONNX cục bộ giải quyết triệt để độ ổn định (*deterministic*), tốc độ (`0.855s/bài` CPU) và QWK `0.7962`, còn Gemini đóng vai trò giải thích nhất quán theo 4 điểm đó.
2. **Hỏi: Tại sao không bỏ stopwords, stemming hay sửa lỗi chính tả trước khi đưa bài luận vào mô hình?**
   - **Trả lời:** Khác với bài toán phân loại chủ đề, trong AES lỗi chính tả (`definatly`, `obsticles`), sai chia động từ và cách dùng hư từ/từ nối chính là tín hiệu trực tiếp của tiêu chí *Grammar* và *Vocabulary*. Nếu tự sửa lỗi trước khi chấm thì mô hình sẽ đánh mất căn cứ phân biệt bài yếu và bài giỏi. Nhóm chỉ thay thế thẻ ẩn danh `@PERSON1`... của Kaggle ASAP để tránh lệch miền khi chấm bài thật.
3. **Hỏi: Tại sao `DeBERTa-v3` vượt `BERT-base` rõ nhất ở Set 1 (`+0.033`) và Set 8 (`+0.030`)?**
   - **Trả lời:** EDA chỉ ra `43.3%` bài Set 1 và `83.4%` bài Set 8 dài vượt quá `512` token của BERT (bị cắt mất phần kết bài). `DeBERTa-v3` sử dụng *Disentangled Relative Positional Attention* cho phép mở rộng `max_length = 768` kết hợp cửa sổ trượt căn lề phải `768/384`, nên đọc trọn vẹn toàn văn bài luận dài.
4. **Hỏi: Vì sao dùng Weight-Only INT8 mà không dùng `quantize_dynamic` INT8 thông thường của ONNX?**
   - **Trả lời:** Qua kiểm tra thực nghiệm, tầng FFN của DeBERTa-v3 xuất hiện các giá trị *activation outlier* rất lớn (`act_max = 221.3`), khiến lượng tử hóa activation ở `quantize_dynamic` gây sai số cực lớn (`max_diff = 0.78`). Chuyển sang **Weight-Only INT8 (`MatMulNBitsQuantizer`, block=128)** giữ nguyên activation và regression head ở FP32 cộng nén bảng từ vựng FP16 giúp giảm `53.2%` dung lượng mà độ lệch QWK trên `2.595` bài Fold 4 chỉ `-0.00130` (thậm chí ONNX đạt `0.8011` so với PyTorch `0.7998`).
5. **Hỏi: Giải thích vì sao Cross-Prompt LOPO có QWK `0.5382` thấp hơn 5-Fold CV (`0.7962`), đặc biệt Set 8 chỉ `0.2792`?**
   - **Trả lời:** Khi tính tương quan xếp hạng bên trong từng đề chưa thấy (*Within-Prompt*), mô hình vẫn đạt trung bình **Overall $r = 0.7692$** và **3-Trait $r = 0.7333$** (riêng Set 8 vẫn đạt `r = 0.7248`). Nghĩa là mô hình vẫn xếp đúng bài giỏi cao hơn bài yếu, nhưng do Set 8 có độ dài gấp 3–6 lần các đề huấn luyện còn lại và thang rubric `0–60`, kỳ vọng trung bình bị lệch thang làm QWK (vốn phạt bình phương độ lệch tuyệt đối) giảm mạnh.
6. **Hỏi: Hàm mất mát có gì đặc biệt so với MSE thông thường?**
   - **Trả lời:** Nhóm kết hợp `Weighted Masked Smooth L1` (ít nhạy cảm với nhiễu nhãn ngoại lai hơn MSE và hỗ trợ mặt nạ `w_*` cho nhãn gộp `Language` ở Sets 3–6 cũng như mẫu thiếu trait `ID=4365`) cộng với `0.2 × Batch Pearson Correlation Loss` để tối ưu trực tiếp tương quan tuyến tính và QWK.
7. **Hỏi: Nếu Gemini tự bịa ra lỗi không có trong bài hoặc tự chấm lại điểm khác DeBERTa thì xử lý thế nào?**
   - **Trả lời:** Trong `feedback.py`, System Instruction khóa cứng 4 điểm DeBERTa, đặt `temperature = 0.2`, ép JSON Schema cố định không chứa trường điểm số, và cấm *prompt injection* trong bài học sinh. Ngoài ra `training/eval_feedback_t63.py` kiểm chứng tự động tỷ lệ trích dẫn nguyên văn `original_text in essay_text`.
8. **Hỏi: Tại sao chọn lưu CSV cục bộ thay vì SQLite hay MySQL?**
   - **Trả lời:** Đúng theo phạm vi ứng dụng Desktop gọn nhẹ cho giáo viên cá nhân (tham chiếu `DemoProject`): không cần cài đặt/cấu hình DB server, giáo viên có thể mở trực tiếp tệp báo cáo bằng Microsoft Excel. Nhóm khắc phục toàn bộ rủi ro CSV bằng khóa luồng `RLock`, ghi nguyên tử qua file tạm, chuẩn `utf-8-sig` + `QUOTE_ALL`, và bắt ngoại lệ `PermissionError` khi Excel khóa tệp.
9. **Hỏi: Làm sao đảm bảo không có rò rỉ dữ liệu (data leakage) khi so sánh 4 mô hình?**
   - **Trả lời:** Tệp `dataset/processed/asap_prepared.csv` gắn cố định cột `cv_fold` (0–4) và `lopo_test_set` (1–8) từ M1. Toàn bộ 4 mô hình (Ridge, LightGBM, BERT-base, DeBERTa-v3) đọc cùng tệp này; mọi biến đổi TF-IDF/SVD đều `fit` riêng trong từng `train_fold`; và toàn bộ 10 bài ASAP trong `demo_samples/` cùng 40 bài đánh giá `T6.3` đều lấy từ **Fold 4 held-out** chưa từng xuất hiện trong tập train của mô hình triển khai.
10. **Hỏi: Hạn chế lớn nhất của hệ thống hiện tại là gì?**
    - **Trả lời:** Như phân tích lỗi `T3.4` chỉ ra, mô hình hồi quy hiện chưa nhận toàn văn đoạn đọc hiểu nguồn (*source passage*) cho Sets 3–6 và còn nhạy cảm với một số bài lạc đề hoặc sai thể loại nhưng viết dài, trôi chảy (`ID=3379`, `21315`). Đây chính là nơi tầng Gemini AI hỗ trợ cảnh báo cho giáo viên và là hướng cải tiến hàng đầu ở giai đoạn tiếp theo.
