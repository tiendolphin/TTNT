# Nhật ký Phiên làm việc (Session Log)

> File này ghi lại lịch sử tiến độ, các quyết định kỹ thuật và bước tiếp theo sau mỗi phiên làm việc để bạn (và AI agent) có thể tiếp nối công việc ngay lập tức mà không mất ngữ cảnh.  
> **Liên kết nhanh:** [SYSTEM_SPECIFICATION.md](./SYSTEM_SPECIFICATION.md) | [roadmap.md](./roadmap.md) | [taskboard.md](./taskboard.md) | [agents.md](./agents.md)

---

## Phiên #01 — 2026-12-14
- **Mục tiêu phiên:**
  - Brainstorming yêu cầu hệ thống chấm điểm bài luận tiếng Anh (AES) cho đồ án môn TTNT.
  - Tham khảo mô hình triển khai cục bộ của `DemoProject/` và hoàn thiện đặc tả, lộ trình, taskboard, quy tắc agent và khung thư mục dự án.
- **Các tệp đã tạo / cập nhật:**
  - Thư mục `docs/` chứa gọn 5 tài liệu quản lý dự án:
    - `docs/SYSTEM_SPECIFICATION.md` (v2.0): Đặc tả đầy đủ kiến trúc **Python Desktop App (`ttkbootstrap` + CSV)**, bài toán ASAP + ASAP++ (ánh xạ 3 tiêu chí Ngữ pháp / Từ vựng / Độ mạch lạc + Masked Multi-Task Loss), mô hình lai (`DeBERTa-v3-base` ONNX local + Gemini API Score-grounded + Local Fallback), Baseline đối chứng và hợp đồng module.
    - `docs/roadmap.md`: Lộ trình 6 Milestone (M1–M6), sơ đồ phụ thuộc Mermaid, cổng kiểm duyệt và bảng quản trị rủi ro.
    - `docs/taskboard.md`: 41 đầu việc chi tiết (`T0.1`–`T6.6`), Checklist QA 8 kịch bản demo và bảng ghi nhận thực nghiệm QWK/RMSE.
    - `docs/agents.md`: Quy tắc kiến trúc và hướng dẫn làm việc cho AI Agent.
    - `docs/session_log.md`: Khởi tạo nhật ký phiên làm việc (file này).
  - Khung thư mục & tệp khởi tạo (`T1.1`, `T1.3`): `.gitignore`, `.env.example`, `requirements.txt`, `README.md`, `prompts_asap.json` (đủ 8 đề ASAP), `file_parser.py`, `scorer.py`, `feedback.py`, `db.py`, `main.py`, các thư mục `models/`, `dataset/raw/`, `dataset/processed/`, `demo_samples/`, và `training/` (kèm khung script huấn luyện + `requirements-train.txt`).
- **Quyết định kỹ thuật quan trọng đã chốt:**
  1. **Kiến trúc Desktop 100% Python:** Bỏ FastAPI/Next.js/SQLite để chạy thẳng 1 lệnh `python main.py` như `DemoProject/` (tham khảo `DemoProject/main.py` & `DemoProject/db.py`, giữ nguyên không chỉnh sửa `DemoProject/`).
  2. **Lưu trữ CSV an toàn:** Dùng `ketqua_chamdiem.csv` (16 cột, `utf-8-sig`, `QUOTE_ALL`), xuất báo cáo lọc gọn 14 cột mở thẳng trên Excel Windows không lỗi tiếng Việt.
  3. **Chiến lược AI Lai:** `DeBERTa-v3-base` (xuất ONNX INT8 chạy CPU cục bộ) chấm 4 điểm chuẩn hóa 0–10 + `Gemini API` sinh giải thích theo điểm số + tự động `Local Fallback` khi offline.
  4. **Đánh giá học thuật TTNT:** So sánh 3 cấu hình (*TF-IDF/LightGBM*, *BERT-base*, *DeBERTa-v3-base*) trên cùng 5-Fold Stratified CV & Cross-Prompt LOPO theo QWK, RMSE, MAE, Pearson $r$.
- **Trạng thái Taskboard:** Hoàn tất **M0 (`3/3`)** và khởi đầu **M1 (`2/7` — xong `T1.1`, `T1.3`)** → Tổng **`5 / 41`** tác vụ.
- **Việc cần làm ở Phiên #02 (Next Steps):**
  1. (`T1.2`) Tải dữ liệu Kaggle ASAP (`training_set_rel3.tsv`) và bộ nhãn ASAP++ đặt vào `dataset/raw/`.
  2. (`T1.4` – `T1.7`) Xây dựng & chạy `training/01_eda_and_prepare_data.ipynb` để tạo tập dữ liệu sạch `dataset/processed/asap_prepared.csv` (chia sẵn 5-fold + LOPO).
  3. Song song có thể triển khai trước các module cục bộ ở **M4** (`file_parser.py`, `db.py`, `feedback.py`) để test sớm ngay trên máy.

---

## Phiên #02 — 2026-12-14
- **Mục tiêu phiên:**
  - Hoàn thành `T1.2`: Tải bộ dữ liệu gốc Kaggle ASAP (`training_set_rel3.tsv`) và bộ nhãn thành phần chính thức **ASAP++** (Sets 1–6) đặt vào `dataset/raw/`, đồng thời kiểm chứng tính toàn vẹn và độ khớp `essay_id`.
- **Các tệp đã tải / cập nhật:**
  - `dataset/raw/training_set_rel3.tsv` (16.337.165 bytes / 15.58 MB, nguồn mirror công khai Hugging Face `TasfiaS/ASAP-AES`, định dạng gốc Kaggle ASAP-AES).
  - `dataset/raw/asap_pp_traits/Prompt-1.csv` đến `Prompt-6.csv` (nguồn chính thức LREC 2018 của Sandeep Mathias tại `https://lwsam.github.io/ASAP++/`).
  - Cập nhật `docs/taskboard.md` (đánh dấu hoàn thành `T1.2`, Dashboard `6 / 41` — 15%) và `docs/session_log.md`.
- **Kết quả kiểm thử / Xác thực dữ liệu:**
  - `training_set_rel3.tsv`: **12.978 bài luận** (12.979 dòng gồm header, đủ 28 cột, 0 dòng thiếu cột, 0 dòng thiếu `domain1_score`): Set 1 (`1.783`), Set 2 (`1.800`), Set 3 (`1.726`), Set 4 (`1.772`), Set 5 (`1.805`), Set 6 (`1.800`), Set 7 (`1.569`, đủ trait gốc), Set 8 (`723`, đủ trait gốc).
  - **ASAP++ (Sets 1–6):** Tổng 10.686 dòng, 0 giá trị thiếu, khớp **10.685 / 10.686** `essay_id` với `training_set_rel3.tsv` (100% ở Sets 1, 3, 4, 5, 6; 1.799/1.800 ở Set 2).
- **Vấn đề / Đặc thù dữ liệu phát hiện cần xử lý ở `T1.4`–`T1.5`:**
  1. `training_set_rel3.tsv` mã hóa **`cp1252` / `ISO-8859-1`** (chứa byte `0x92` không phải UTF-8) và Set 4 có dấu ngoặc kép `"` chưa đóng trong nội dung bài luận → khi đọc bằng `pandas.read_csv` phải dùng `sep="\t"`, `encoding="ISO-8859-1"` (hoặc `cp1252`), `quoting=csv.QUOTE_NONE` để không bị nuốt mất 2 dòng Set 4.
  2. Tên cột ID của ASAP++ khác nhau: `Prompt-1.csv` là `EssayID`, còn `Prompt-2.csv`–`Prompt-6.csv` là `Essay ID` → cần chuẩn hóa khi ghép bảng.
  3. Lỗi gốc từ bộ ASAP++ (`Prompt-2.csv`): `Essay ID = 4355` bị lặp 2 dòng (dòng 1379–1380) trong khi `4365` không có mặt → giữ nguyên file thô, xử lý ở bước `T1.5` (khử trùng `4355` và gán trọng số mặt nạ trait `w_* = 0` cho `4365`, vẫn giữ `w_overall = 1.0`).
- **Trạng thái Taskboard:** **`6 / 41`** (M0: `3/3`, M1: `3/7` — đã hoàn thành thêm: `T1.2`).
- **Việc cần làm ở phiên kế tiếp:**
  1. (`T1.4` – `T1.7`) Viết và chạy `training/01_eda_and_prepare_data.ipynb`: EDA 8 bộ đề, ghép ASAP + ASAP++ theo đúng 3 lưu ý trên, chuẩn hóa thẻ ẩn danh `@PERSON1`..., chuẩn hóa Min-Max $[0, 1]$ + sinh cột trọng số `w_*`, chia cố định 5-Fold Stratified CV & LOPO rồi xuất `dataset/processed/asap_prepared.csv`.
  2. Hoặc triển khai song song các module cục bộ ở **M4** (`file_parser.py`, `db.py`, `feedback.py`).

---

## Phiên #03 — 2026-12-14
- **Mục tiêu phiên:**
  - Hoàn thành `T1.4`: Xây dựng và chạy thực tế `training/01_eda_and_prepare_data.ipynb` để thống kê số bài, độ dài từ/token, phân bố điểm gốc 8 bộ đề, mật độ thẻ ẩn danh `@ENTITY`, tương quan nhãn thành phần và lưu bộ biểu đồ EDA cho báo cáo TTNT.
- **Các tệp đã tạo / cập nhật:**
  - `training/01_eda_and_prepare_data.ipynb`: Notebook EDA đầy đủ cho `T1.4` (đã thực thi và lưu kèm output 10/10 cell) cùng khung chờ sẵn cho `T1.5`–`T1.7`.
  - Bộ sản phẩm EDA cho báo cáo tại `docs/figures/eda/`:
    - `fig01_essay_counts_by_set.png`: Số lượng bài luận trên 8 bộ đề phân nhóm thể loại.
    - `fig02_word_length_distribution.png`: Phân bố độ dài từ theo 8 bộ đề + ngưỡng ngữ cảnh BERT (`512` tok) và DeBERTa-v3 (`768` tok).
    - `fig03_score_distributions_8sets.png`: Lưới 2×4 phân bố điểm gốc `domain1_score` trên cả 8 bộ đề.
    - `fig04_anonymized_entities_stats.png`: Top 10 nhóm thẻ ẩn danh `@ENTITY` và tỷ lệ bài có thẻ theo bộ đề.
    - `fig05_trait_correlations.png`: Heatmap tương quan Pearson $r$ giữa nhãn thành phần (ASAP++ Sets 1–6 & ASAP gốc Sets 7–8) với điểm tổng.
    - `eda_summary_by_set.csv` & `eda_trait_correlations.csv`: Bảng số liệu thống kê chuẩn `utf-8-sig`.
  - Khởi tạo `.venv/` (Python 3.14.0, đã bỏ qua trong `.gitignore`) cài đặt `pandas`, `numpy`, `matplotlib`, `seaborn`, `nbformat`, `nbclient`, `ipykernel` để chạy notebook cục bộ.
  - Cập nhật `docs/taskboard.md` (`7 / 41` — 17%, M1: `4 / 7`) và `docs/session_log.md`.
- **Kết quả kiểm thử / Phát hiện EDA trọng tâm:**
  - Toàn bộ **10/10 cell code** thực thi sạch (`Errors/stderr: []`), đã kiểm tra trực quan cả 5 ảnh PNG (chỉnh sửa bố cục legend ở `fig01` và biên trên ở `fig03` đảm bảo 0 chồng chữ).
  - Độ dài văn bản: toàn tập TB `223.6` từ (trung vị `164`, P95 `588`, Max `1.065`); ước lượng **`82.9%` ≤ 512 tokens** vs **`94.7%` ≤ 768 tokens**; riêng **Set 8** có TB `606.5` từ với **`83.4%` > 512 tokens** và **`58.5%` > 768 tokens** → dẫn chứng định lượng vững chắc cho quyết định chọn `DeBERTa-v3 (max_length=768) + Sliding Window`.
  - Thực thể ẩn danh: tổng **64.166 lượt** thuộc 14 nhóm (`@CAPS` 57.3%, `@NUM` 11.4%, `@PERSON` 9.5%...), hiện diện ở **93.3%** bài Set 1 và **94.3%** bài Set 8 → cần chuẩn hóa thẻ ở `T1.6`.
  - Tương quan nhãn thành phần với điểm tổng: `r = 0.60 – 0.81` trên Sets 1–6 (ASAP++) và `r = 0.82 – 0.93` trên Sets 7–8 (ASAP gốc).
- **Trạng thái Taskboard:** **`7 / 41`** (M0: `3/3`, M1: `4/7` — đã hoàn thành thêm: `T1.4`).
- **Việc cần làm ở phiên kế tiếp:**
  1. (`T1.5`) Ghép nhãn ASAP + ASAP++, ánh xạ 4 mục tiêu (`overall`, `grammar`, `vocabulary`, `coherence`), chuẩn hóa Min-Max $[0, 1]$ và sinh 4 cột trọng số mặt nạ `w_*` (bao gồm xử lý ngoại lệ `Prompt-2.csv` ID `4355`/`4365`).
  2. (`T1.6`) Viết hàm chuẩn hóa thẻ ẩn danh `@PERSON1`, `@ORGANIZATION1`, `@CAPS1`... thành từ tự nhiên, giữ nguyên chính tả/dấu câu gốc.
  3. (`T1.7`) Chia cố định 5-Fold Stratified CV & Cross-Prompt LOPO, xuất `dataset/processed/asap_prepared.csv`.

---

## Phiên #04 — 2026-12-14
- **Mục tiêu phiên:**
  - Hoàn thành `T1.5`: Ghép nhãn ASAP + ASAP++ (Sets 1–6) và nhãn trait gốc (Sets 7–8), ánh xạ về 4 mục tiêu (`y_overall`, `y_grammar`, `y_vocabulary`, `y_coherence`), chuẩn hóa Min-Max $[0, 1]$ theo thang rubric gốc từng bộ đề và sinh 4 cột trọng số mặt nạ (`w_overall`, `w_grammar`, `w_vocabulary`, `w_coherence`).
- **Các tệp đã tạo / cập nhật:**
  - `training/01_eda_and_prepare_data.ipynb`: Bổ sung Phần 6 (`T1.5`) gồm `build_merged_multitask_dataset()`, 6 nhóm kiểm thử khẳng định (*assertions*), bảng tổng hợp và biểu đồ `fig06` (đã thực thi toàn bộ 13/13 cell code không lỗi/cảnh báo).
  - `dataset/processed/asap_targets_t15.csv`: Tệp trung gian sạch (`12.978` dòng × `21` cột, `0` giá trị thiếu), sẵn sàng nối tiếp sang `T1.6` và `T1.7`.
  - `docs/figures/eda/fig06_normalized_targets_by_set.png` & `docs/figures/eda/t15_normalized_targets_summary.csv`: Biểu đồ 300 DPI & bảng tổng kết phân bố 4 mục tiêu chuẩn hóa $[0, 1]$ và ma trận tương quan 4×4 phục vụ báo cáo TTNT.
  - Cập nhật `docs/taskboard.md` (`8 / 41` — 20%, M1: `5 / 7`) và `docs/session_log.md`.
- **Quyết định & Kết quả kiểm thử kỹ thuật (`T1.5`):**
  - **Chuẩn hóa rubric gốc:** `y_overall` dùng đúng `[raw_min, raw_max]` từ `prompts_asap.json` (kiểm chứng quy đổi ngược khớp 100% — `0/12.978` sai số); nhãn thành phần dùng đúng thang gốc từng bộ đề (`Sets 1–2: [1,6]`, `Sets 3–4: [0,3]`, `Sets 5–6: [0,4]`, `Set 7: [0,6]`, `Set 8: [2,12]` với quy tắc phân xử `2 * rater3_traitK` khi có giám khảo 3).
  - **Mặt nạ trọng số (`w_*`):** Sets 1, 2 (khớp), 7, 8 dùng `(1.0, 1.0, 1.0, 1.0)`; Sets 3–6 dùng `(1.0, 0.5, 0.5, 0.7)` do ASAP++ gộp Grammar & Vocabulary vào `Language`.
  - **Ngoại lệ gốc `Prompt-2.csv`:** Khử trùng `essay_id = 4355` bằng trung bình cộng 2 dòng (`6/6`), giữ nguyên `essay_id = 4365` với `w_overall = 1.0`, `w_grammar = w_vocabulary = w_coherence = 0.0` (`has_trait_labels = False`, giá trị giữ chỗ hữu hạn `0.0` tránh lỗi `0.0 * NaN` khi backprop PyTorch).
  - **Tổng kết:** 12.978 bài có nhãn `y_overall`, 12.977 bài có đủ nhãn cả 4 mục tiêu; 6/6 nhóm assertion pass 100%.
- **Trạng thái Taskboard:** **`8 / 41`** (M0: `3/3`, M1: `5/7` — đã hoàn thành thêm: `T1.5`).
- **Việc cần làm ở phiên kế tiếp:**
  1. (`T1.6`) Viết hàm chuẩn hóa thẻ ẩn danh ASAP (`@PERSON1`, `@ORGANIZATION1`, `@LOCATION1`, `@DATE1`, `@CAPS1`, `@NUM1`...) thành từ tự nhiên, giữ nguyên lỗi chính tả và dấu câu gốc.
  2. (`T1.7`) Chia tập cố định 5-Fold Stratified CV & Cross-Prompt LOPO, xuất tệp chuẩn cuối cùng `dataset/processed/asap_prepared.csv`.

---

## Phiên #05 — 2026-12-14
- **Mục tiêu phiên:**
  - Hoàn thành `T1.6`: Viết hàm chuẩn hóa toàn bộ thẻ ẩn danh đặc thù ASAP (`@PERSON1`, `@ORGANIZATION1`, `@LOCATION1`, `@DATE1`, `@CAPS1`, `@NUM1`...) thành từ tiếng Anh tự nhiên, đồng thời bảo toàn nguyên vẹn lỗi chính tả, stopwords và dấu câu gốc.
- **Các tệp đã tạo / cập nhật:**
  - `training/text_preprocessing.py`: Module tái sử dụng gồm `normalize_asap_entities()`, `repair_encoding_artifacts()`, `preprocess_asap_essay()`, `count_asap_entities()` và `summarize_entity_counts()`.
  - `training/01_eda_and_prepare_data.ipynb`: Bổ sung và thực thi Phần 7 (`T1.6`) trên toàn bộ 12.978 bài luận (15/15 cell code pass, 0 lỗi/cảnh báo).
  - `dataset/processed/asap_cleaned_t16.csv`: Tệp trung gian sạch (`12.978` dòng × `23` cột gồm `essay_clean` & `word_count_clean`, `0` ô thiếu).
  - `docs/figures/eda/t16_entity_normalization_examples.csv`: Bảng ví dụ Trước/Sau chuẩn hóa phục vụ báo cáo TTNT.
  - Cập nhật `docs/taskboard.md` (`9 / 41` — 22%, M1: `6 / 7`) và `docs/session_log.md`.
- **Quyết định & Kết quả kiểm thử kỹ thuật (`T1.6`):**
  - **Bao phủ 100% 14 nhóm thẻ ẩn danh (64.166 lượt → 0 còn sót):** `@PERSON` (`Alex`), `@ORGANIZATION` (`the organization`/`organization`), `@LOCATION` (`the city`/`city`), `@DATE` (`the date`/`date`), `@CAPS` (`Term`), `@NUM` (`10`), `@MONTH` (ngữ cảnh `"May"` sau giới từ thời gian/đầu câu, `"may"` cho động từ khuyết thiếu), `@PERCENT` (`50%`), `@TIME` (`3:00`), `@MONEY` (`$50`), `@DR` (`Smith`), `@STATE` (`California`), `@CITY` (`Boston`), `@EMAIL` (`alex@example.com`).
  - **Sửa lỗi mã hóa không xâm lấn:** Khôi phục toàn bộ >15.000 byte điều khiển `cp1252` (`0x91`–`0x97`, `0x85`) và UTF-8 mojibake (`\xe2\x80\x99`...) về dấu nháy chuẩn (`'`/`"`), giữ nguyên 100% lỗi chính tả (`beleiv`, `definitly`, `greatful`, `drible`), stopwords và dấu câu gốc.
  - **Kiểm thử:** Pass 15/15 unit test (kể cả sở hữu cách `@PERSON1's`, thẻ dính liền `@MONEY3@NUM3`, chống lặp mạo từ `the @ORGANIZATION1` / `%%` / `$$`) và toàn bộ full-corpus assertions trên 12.978 bài (`0` thẻ sót, `0` ký tự C1 sót, `0` bài rỗng).
- **Trạng thái Taskboard:** **`9 / 41`** (M0: `3/3`, M1: `6/7` — đã hoàn thành thêm: `T1.6`).
- **Việc cần làm ở phiên kế tiếp:**
  1. (`T1.7` — hoàn tất Gate M1) Chia cố định **5-Fold Stratified CV** (theo `essay_set` + mức điểm) và danh sách **Cross-Prompt LOPO** (8 tập), xuất tệp chuẩn cuối cùng `dataset/processed/asap_prepared.csv` để dùng chung cho M2 & M3.

---

## Phiên #06 — 2026-12-14
- **Mục tiêu phiên:**
  - Hoàn thành `T1.7` và **đóng cổng kiểm duyệt Milestone M1 (`7 / 7`)**: chia cố định **5-Fold Stratified CV** (theo `essay_set` + mức điểm) và **8 tập Cross-Prompt LOPO**, kiểm thử không rò rỉ dữ liệu và xuất tệp chuẩn cuối cùng `dataset/processed/asap_prepared.csv` để mọi mô hình M2 & M3 dùng chung.
- **Các tệp đã tạo / cập nhật:**
  - `training/01_eda_and_prepare_data.ipynb`: Hoàn thiện toàn bộ 27 cell (18/18 cell code thực thi thành công từ đầu đến cuối, 0 lỗi/cảnh báo) bao phủ trọn gói `T1.4` → `T1.7`.
  - Đầu ra chính thức tại `dataset/processed/` (đã dọn các tệp trung gian tạm):
    - `dataset/processed/asap_prepared.csv`: `12.978` dòng × `26` cột (`35.40 MB`, `0` giá trị thiếu), gồm đủ văn bản gốc `essay`, văn bản chuẩn hóa `essay_clean`, 4 nhãn chuẩn hóa `y_*`, 4 trọng số mặt nạ `w_*`, `score_bin`, `cv_fold` và `lopo_test_set`.
    - `dataset/processed/folds.csv`: Bảng chỉ mục chia tập gọn nhẹ (`328.5 KB`).
    - `dataset/processed/lopo_splits.json`: Đặc tả chi tiết 8 kịch bản LOPO (`LOPO_Set1`–`LOPO_Set8`) với số lượng mẫu Train (80% 7 bộ thấy), Val Early-Stopping (`cv_fold == 0`, 20% 7 bộ thấy) và Test Unseen Prompt.
  - Sản phẩm báo cáo tại `docs/figures/eda/`: `fig07_cv_and_lopo_splits.png` (300 DPI) và `t17_cv_fold_balance.csv`.
  - Cập nhật `docs/taskboard.md` (**M1 `7/7` ✅ Hoàn tất**, Tổng **`10 / 41`** — 24%) và `docs/session_log.md`.
- **Kết quả kiểm thử Zero-Leakage & Cân bằng (`T1.7`):**
  - **5-Fold Stratified CV (`seed = 42`):** Phân tầng trực tiếp theo `domain1_score` cho Sets 2–6 và 5 phân vị (`qcut`) cho Sets 1, 7, 8 → kích thước toàn cục `2.596 / 2.596 / 2.596 / 2.595 / 2.595` (lệch tối đa 1 bài), lệch từng Set `0–1` bài, chênh lệch `y_overall` TB giữa 5 fold chỉ `0.0019–0.0090` (`< 0.01`), `0` trùng lặp `essay_id` giữa các fold.
  - **8 tập Cross-Prompt LOPO:** Xác thực 100% `Train ∩ Test = ∅`, `Val ∩ Test = ∅`, `Train ∩ Val = ∅` và `Train + Val + Test = 12.978` trên cả 8 lượt.
- **Trạng thái Taskboard:** **`10 / 41`** (M0: `3/3` ✅, **M1: `7/7` ✅** — đã hoàn thành thêm: `T1.7`).
- **Việc cần làm ở phiên kế tiếp:**
  1. **Bắt đầu Milestone M2:** `T2.1` & `T2.2` — viết và unit-test `training/losses_and_metrics.py` (QWK chuẩn kèm quy đổi thang điểm nguyên từng prompt, RMSE, MAE, Pearson $r$, Spearman $\rho$ và `WeightedMaskedMultiTaskLoss`).
  2. `T2.3` — viết và chạy Baseline 1 (`TF-IDF` + đặc trưng ngôn ngữ + Ridge & LightGBM) trên `dataset/processed/asap_prepared.csv` (5-Fold CV).
  3. Hoặc triển khai song song các module cục bộ ở **M4** (`file_parser.py`, `db.py`, `feedback.py`).

---

## Phiên #07 — 2026-12-16
- **Mục tiêu phiên:**
  - Khởi đầu **Milestone M2** — hoàn thành `T2.1`: cài đặt đầy đủ `training/losses_and_metrics.py` theo đặc tả Mục 2.3, 3.2 & 3.6 của `docs/SYSTEM_SPECIFICATION.md`.
- **Các tệp đã tạo / cập nhật:**
  - `training/losses_and_metrics.py`:
    - **Quy đổi thang điểm ASAP:** `ASAP_SCORE_RANGES`, `load_asap_score_ranges()`, `normalize_asap_score()`, `denormalize_asap_score()` (hỗ trợ cả scalar và mảng vectorized), `to_scale_10()`.
    - **Bộ độ đo chuẩn (thuần NumPy, không phụ thuộc cứng `scipy`/`sklearn`):** `compute_qwk()` (Quadratic Weighted Kappa đầy đủ biên rubric liên tiếp `[min_rating, max_rating]`), `compute_rmse()`, `compute_mae()`, `compute_pearson()`, `compute_spearman()` (xếp hạng trung bình khi hòa), `evaluate_prompt_qwk()`, `evaluate_predictions()` (tự lọc mẫu theo mặt nạ `w_* > 0`), `format_metrics_summary()`.
    - **Hàm mất mát Multi-Task:** `WeightedMaskedMultiTaskLoss(nn.Module)` (`weighted_masked_smooth_l1_loss` + `alpha * weighted_batch_pearson_loss`, mặc định `alpha = 0.2`, `beta = 0.1`, có bảo vệ import `torch` mềm và bảo vệ chống `0.0 * NaN` khi backprop) kèm hàm đối chiếu NumPy `compute_multitask_loss_numpy()`.
  - Cập nhật `docs/taskboard.md` (M2: `1/5`, Tổng **`11 / 41`** — 27%) và `docs/session_log.md`.
- **Kết quả kiểm tra nhanh:**
  - Khớp chính xác công thức giải tích (`QWK = 7/11`, RMSE, MAE, Pearson, Spearman có hòa), bất biến & an toàn trước `NaN` tại ô có `w = 0`.
  - Smoke test trên 12.978 dòng `dataset/processed/asap_prepared.csv`: quy đổi ngược `y_overall -> domain1_score` khớp 100%, `evaluate_predictions()` tự lọc chuẩn `n=12.978` (overall) và `n=12.977` (3 tiêu chí thành phần, bỏ qua `essay_id=4365`).
- **Trạng thái Taskboard:** **`11 / 41`** (M0: `3/3` ✅, M1: `7/7` ✅, M2: `1/5` 🔄 — đã hoàn thành thêm: `T2.1`).
- **Việc cần làm ở phiên kế tiếp:**
  1. (`T2.2`) Viết bộ unit test đầy đủ cho `training/losses_and_metrics.py` (kiểm chứng chéo với `sklearn`/`scipy` và gradient `torch` nếu cài, cùng mọi ca biên QWK, quy đổi thang điểm và masked loss).
  2. (`T2.3`) Viết và chạy Baseline 1 (`training/02_train_baselines.py` — TF-IDF + đặc trưng ngôn ngữ thủ công → Ridge & LightGBM trên 5-Fold CV).

---

## Phiên #08 — 2026-12-16
- **Mục tiêu phiên:**
  - Hoàn thành `T2.2`: Xây dựng và chạy bộ kiểm thử đơn vị độc lập (`unittest`) cho `training/losses_and_metrics.py` với dữ liệu giả, đối chiếu chéo với `scikit-learn` và `scipy`.
- **Các tệp đã tạo / cập nhật:**
  - `training/test_losses_and_metrics.py`: 5 lớp kiểm thử (`25` ca test) bao phủ quy đổi thang điểm, QWK, RMSE/MAE/Pearson/Spearman, `evaluate_predictions()` và `WeightedMaskedMultiTaskLoss` (NumPy + PyTorch autograd).
  - Cài đặt `scikit-learn 1.10.0` và `scipy 1.18.1` vào `.venv` (phục vụ đối chiếu chuẩn ở `T2.2` và huấn luyện Baseline 1 ở `T2.3`).
  - Cập nhật `docs/taskboard.md` (M2: `2/5`, Tổng **`12 / 41`** — 29%) và `docs/session_log.md`.
- **Kết quả kiểm thử (`python -m unittest training/test_losses_and_metrics.py -v`):**
  - **24 / 24** ca thực thi PASS (`1.251s`), 1 ca autograd PyTorch tự động bỏ qua (`@unittest.skipUnless(TORCH_AVAILABLE)`) do `.venv` CPU cục bộ chưa cài `torch` (sẽ tự chạy đầy đủ trên môi trường Colab/Kaggle GPU).
  - Xác thực khớp `< 1e-12` với `sklearn.metrics.cohen_kappa_score(..., weights="quadratic")` trên 40 kịch bản ngẫu nhiên phủ cả 8 thang điểm rubric ASAP, khớp `< 1e-12` với `scipy.stats.pearsonr`/`spearmanr` (kể cả dữ liệu rời rạc có hòa), khứ hồi không sai số trên toàn bộ 123 mức điểm nguyên, và đạo hàm số $\partial\mathcal{L}/\partial\hat{y}_{i,t} = 0$ tuyệt đối tại ô bị che (`w = 0`, an toàn trước `NaN`).
- **Trạng thái Taskboard:** **`12 / 41`** (M0: `3/3` ✅, M1: `7/7` ✅, M2: `2/5` 🔄 — đã hoàn thành thêm: `T2.2`).
- **Việc cần làm ở phiên kế tiếp:**
  1. (`T2.3`) Cài `lightgbm` vào `.venv`, viết và chạy **Baseline 1** trong `training/02_train_baselines.py` (`TF-IDF` word + char n-grams + đặc trưng ngôn ngữ thủ công → **Ridge Regression** & **LightGBM** trên 5-Fold Stratified CV từ `dataset/processed/asap_prepared.csv`).
  2. (`T2.4` – `T2.5`) Chuẩn bị & chạy **Baseline 2** (`bert-base-uncased` Multi-Task trên Colab/Kaggle GPU) và điền bảng kết quả thực nghiệm vào Mục 4 của `docs/taskboard.md`.

---

## Phiên #09 — 2026-12-16
- **Mục tiêu phiên:**
  - Hoàn thành `T2.3`: Viết và chạy thực tế **Baseline 1** trong `training/02_train_baselines.py` (`TF-IDF` word 1–2 gram + char 3–5 gram + 16 đặc trưng ngôn ngữ thủ công + z-score tương đối theo prompt → **Ridge Regression** & **LightGBM**) trên cùng bộ chia cố định 5-Fold Stratified CV (`dataset/processed/asap_prepared.csv`).
- **Các tệp đã tạo / cập nhật:**
  - `training/02_train_baselines.py`: Triển khai đầy đủ pipeline Baseline 1 (zero leakage: TF-IDF, StandardScaler, OneHotEncoder, z-score theo prompt và TruncatedSVD đều `fit` nghiêm ngặt trên `train_fold`; sử dụng `sample_weight = w_*`; không xóa stopwords/không sửa chính tả; hỗ trợ tương thích cả `lightgbm 4.5.x` và `4.7+`; chừa sẵn nhánh CLI `--model bert` cho `T2.4`).
  - Cài đặt `lightgbm 4.7.0` vào `.venv`.
  - Kết quả thực nghiệm lưu tại `training/results/baselines/`:
    - `baseline1_summary.csv`, `baseline1_per_prompt_qwk.csv`, `baseline1_lightgbm_feature_importance.csv`
    - `baseline1_ridge_metrics.json`, `baseline1_ridge_oof.csv` (`12.978` dòng)
    - `baseline1_lightgbm_metrics.json`, `baseline1_lightgbm_oof.csv` (`12.978` dòng)
  - Cập nhật `docs/taskboard.md` (M2: `3/5`, Tổng **`13 / 41`** — 32%, điền kết quả Baseline 1 vào Mục 4.1) và `docs/session_log.md`.
- **Kết quả thực nghiệm 5-Fold CV (OOF trên toàn bộ 12.978 bài luận):**
  - **Baseline 1A — Ridge (45.028 đặc trưng thưa, 39.7s CPU):** Mean QWK = **`0.7511`** (`0.7508 ± 0.0054`), RMSE (0–10) = **`1.3061`**, MAE (0–10) = **`0.9781`**, Overall Pearson $r$ = `0.8302`, Mean 3-Trait $r$ = **`0.7783`** (`G=0.7665`, `V=0.7600`, `C=0.8084`).
  - **Baseline 1B — LightGBM (192 đặc trưng đặc SVD+Ling, 27.1s CPU):** Mean QWK = **`0.7602`** (`0.7598 ± 0.0049`), RMSE (0–10) = **`1.2990`**, MAE (0–10) = **`0.9635`**, Overall Pearson $r$ = `0.8322`, Mean 3-Trait $r$ = **`0.7697`** (`G=0.7566`, `V=0.7536`, `C=0.7988`).
  - **QWK từng bộ đề (LightGBM):** `S1=0.8343`, `S2=0.6718`, `S3=0.6924`, `S4=0.7720`, `S5=0.8061`, `S6=0.7861`, `S7=0.7967`, `S8=0.7218` → Set 2, Set 3 và Set 8 còn dư địa cải thiện rõ rệt cho Transformer ngữ cảnh (`BERT-base` & `DeBERTa-v3`).
  - **Đặc trưng quan trọng nhất (LightGBM Overall):** `char_count_prompt_z`, `char_svd_1`, `word_svd_3`, `word_svd_10`, `root_ttr`.
- **Trạng thái Taskboard:** **`13 / 41`** (M0: `3/3` ✅, M1: `7/7` ✅, M2: `3/5` 🔄 — đã hoàn thành thêm: `T2.3`).
- **Việc cần làm ở phiên kế tiếp:**
  1. (`T2.4`) Viết mã huấn luyện **Baseline 2** (`bert-base-uncased` Multi-Task, `max_length = 512`, `WeightedMaskedMultiTaskLoss`, FP16) trong `training/02_train_baselines.py` (kèm notebook/script chạy mượt trên Colab/Kaggle GPU).
  2. (`T2.5`) Tổng hợp bảng so sánh hoàn chỉnh Baseline 1 vs Baseline 2 vào Mục 4 của `docs/taskboard.md`.

---

## Phiên #10 — 2026-12-17
- **Mục tiêu phiên:**
  - Hoàn thành `T2.4` (**Baseline 2**: `bert-base-uncased` Multi-Task 5-Fold CV trên GPU cục bộ RTX 3050 4 GB VRAM), `T2.5` (tổng hợp bảng đối chứng & biểu đồ M2) và **đóng cổng kiểm duyệt Milestone M2 (`5 / 5` ✅)**.
- **Các tệp đã tạo / cập nhật:**
  - Môi trường `.venv`: cài đặt `torch 2.11.0+cu128`, `transformers 5.27.1`, `safetensors`, `sentencepiece`, `tqdm`; tải sẵn checkpoint cục bộ tại `models/hf_pretrained/bert-base-uncased/` (bỏ qua bởi `.gitignore`).
  - `training/02_train_baselines.py`: Bổ sung đầy đủ nhánh `--model bert` (`BertMultiTaskRegressor`: Attention-Masked Mean Pooling + Multi-Task Head 4 Sigmoid, `WeightedMaskedMultiTaskLoss`, `max_length=512`, `truncation="only_second"`, FP16 AMP + `GradScaler` an toàn, `activation_checkpointing_enable`, `LengthGroupedBatchSampler` + dynamic padding, `use_kernels=False` tương thích offline `transformers 5.x`, và cơ chế **tự lưu & khôi phục checkpoint sau từng fold lẫn từng epoch** `_resume_bert_fold{f}.pt` tự xóa sau khi xong fold).
  - `training/summarize_baselines.py`: Script tổng hợp tự động bảng CSV & biểu đồ 300 DPI so sánh Baseline 1 (Ridge & LightGBM) vs Baseline 2 (`bert-base-uncased`).
  - Kết quả thực nghiệm & biểu đồ:
    - `training/results/baselines/baseline2_bert_fold{0..4}_{metrics.json,oof.csv}`
    - `training/results/baselines/baseline2_bert_metrics.json` & `baseline2_bert_oof.csv` (`12.978` dòng, `0` ô thiếu)
    - `training/results/baselines/m2_baselines_comparison.csv` & `m2_baselines_per_prompt_qwk.csv`
    - `docs/figures/baselines/fig08_m2_baselines_comparison.png` (300 DPI)
  - Cập nhật `docs/taskboard.md` (**M2 `5/5` ✅ Hoàn tất**, điền Baseline 2 vào Mục 4.1, Tổng **`15 / 41`** — 37%) và `docs/session_log.md`.
- **Kết quả kiểm thử & Thực nghiệm M2 (OOF 5-Fold CV trên 12.978 bài luận):**
  - **Unit test `T2.2` với PyTorch CUDA:** **25 / 25 PASS** (`4.06s`, 0 skipped — xác nhận autograd `WeightedMaskedMultiTaskLoss` khớp NumPy `< 1e-10` và gradient `= 0.0` tại ô bị che `w = 0`).
  - **Baseline 2 (`bert-base-uncased` Multi-Task, `bs=8×accum=2`, đỉnh VRAM `2.15 GB / 4 GB`, 4 epoch/fold):**
    - Từng fold: `F0=0.7687 (E4)`, `F1=0.7782 (E2)`, `F2=0.7845 (E3)`, `F3=0.7756 (E4)`, `F4=0.7781 (E3)` → **vượt cả Ridge & LightGBM trên 5/5 fold**.
    - Tổng hợp OOF: **Mean QWK = `0.7772`** (`0.7770 ± 0.0051`), **RMSE (0–10) = `1.2618`**, **MAE (0–10) = `0.9492`**, Overall $r$ = `0.8434`, Spearman $\rho$ = `0.8393`, **Mean 3-Trait $r$ = `0.8053`** (`Grammar=0.8004`, `Vocab=0.7906`, `Coherence=0.8248`).
    - QWK từng Set: `S1=0.8087`, `S2=0.7050` (`+0.033`), `S3=0.7006`, `S4=0.8151` (`+0.043`), `S5=0.8032`, `S6=0.8123` (`+0.026`), `S7=0.8302` (`+0.034`), `S8=0.7425` (`+0.021`).
    - **Luận điểm chuyển tiếp sang M3:** Set 1 (`43.3% > 512 tok`) và Set 8 (`83.4% > 512 tok`) bị giới hạn bởi cắt đuôi `max_length=512` của BERT → chứng minh thực nghiệm sự cần thiết của `microsoft/deberta-v3-base (max_length=768) + Sliding Window` ở M3.
- **Trạng thái Taskboard:** **`15 / 41`** (M0: `3/3` ✅, M1: `7/7` ✅, **M2: `5/5` ✅** — đã hoàn thành thêm: `T2.4`, `T2.5`).
- **Việc cần làm ở phiên kế tiếp:**
  1. **Chuyển sang Milestone M3 (`T3.1`–`T3.6`):** Viết `training/03_train_deberta_v3.py` (`microsoft/deberta-v3-base` Multi-Task `max_length=768`, kế thừa cơ chế resume từng fold/epoch), huấn luyện 5-Fold CV & LOPO, phân tích lỗi và xuất ONNX INT8.
  2. Hoặc triển khai song song **Milestone M4 (`T4.1`–`T4.7`)**: hoàn thiện các module lõi cục bộ (`file_parser.py`, `scorer.py`, `feedback.py`, `db.py`) chạy nhanh ngay trên máy.

---

## Phiên #11 — 2026-12-17
- **Mục tiêu phiên:**
  - Tổ chức lại quy trình làm việc nhóm 2 thành viên (`[@Dev]` lập trình & chủ nhánh `main`, `[@Data]` nạp dữ liệu/vận hành train/QA), thiết lập nhánh song song `dev` và `data` trên GitHub.
  - Trên nhánh `dev`, hoàn thiện toàn bộ phần mã nguồn **Milestone M3** thuộc trách nhiệm `[@Dev]` (`T3.1` hoàn tất + `T3.5` viết & test xong chờ checkpoint thật từ `T3.2`) và tạo notebook 1-click bàn giao cho `[@Data]`.
- **Các tệp đã tạo / cập nhật (trên nhánh `dev`):**
  - `training/03_train_deberta_v3.py` (`T3.1` ✅): Kiến trúc `DebertaV3MultiTaskRegressor` (Attention-Masked Mean Pooling + Multi-Task Head 4 Sigmoid, tự nhận `type_vocab_size`, `use_kernels=False` offline-safe cho `transformers 5.x`, `activation_checkpointing_enable` với `use_reentrant=False`), `max_length=768`, `--precision {auto,fp16,bf16,fp32}`, `LengthGroupedBatchSampler` + dynamic padding, lưu/nạp bundle `model.safetensors` offline (`save_model_bundle` / `load_model_bundle`), `predict_single_sliding_window()`, tự động `--resume` nguyên tử sau từng epoch/fold (`_resume_*.pt`), hỗ trợ `--mode cv` (`T3.2`), `--mode lopo` (`T3.3`), `--keep-only-best-overall`, và tự xuất `error_analysis_top20.csv` (`T3.4`).
  - `training/export_onnx.py` (`T3.5` — code & test xong): Xuất ONNX FP32 (`scores [B,4]`, `pooled [B,H]`, dynamic batch/seq_len) → lượng tử hóa động INT8 (`MatMul`/`Gemm`) -> `model_quantized.onnx`, xuất `head_weights.npz` (~800 KB) để `scorer.py` chạy Sliding Window 100% không cần PyTorch, kiểm chứng độ sụt giảm `QWK < 0.005`, và hỗ trợ `--benchmark-only` đo CPU/RAM cho `T3.6`.
  - `training/colab_train_deberta_v3.ipynb`: Notebook 12 cell 1-click chạy `T3.2`–`T3.4` (và tùy chọn `T3.5`) trên Google Colab / Kaggle GPU, tự động sao lưu Google Drive.
  - `training/test_m3_pipeline.py`: Bộ kiểm thử tích hợp offline toàn chuỗi M3 (dùng `DebertaV2Config` thu nhỏ, đúng kiến trúc Disentangled Attention).
  - Cập nhật `training/requirements-train.txt` (thêm `protobuf`, `tiktoken`, `onnxscript`), `training/README.md`, `docs/taskboard.md` (`16 / 41` — 39%, M3: `1/6`) và `docs/session_log.md`.
  - Cài `protobuf 7.37.0`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `onnxscript 0.7.2` vào `.venv`.
- **Kết quả kiểm thử:**
  - `python -m unittest training/test_m3_pipeline.py -v`: **PASS 100%** (`9.390s` — `[PAD]` invariance `< 1e-5`, bundle `safetensors` round-trip `< 1e-6`, Sliding Window, CV + `--resume` + `best_overall/` + `error_analysis_top20.csv`, LOPO zero-leakage, ONNX INT8 `max |PyTorch - ONNX FP32| = 0.000000`, `max |PyTorch head - NumPy head| = 0.000000`, `ΔQWK = +0.00000`, và `--benchmark-only`).
  - Smoke test `fp16` (T4) và `bf16` (Ampere) kèm gradient checkpointing trên `dataset/processed/asap_prepared.csv`: **PASS 100%** (0 cảnh báo).
- **Trạng thái Taskboard:** **`16 / 41`** (M0: `3/3` ✅, M1: `7/7` ✅, M2: `5/5` ✅, M3: `1/6` 🔄 — đã hoàn thành thêm: `T3.1`; `T3.5` xong code chờ checkpoint `T3.2`).
- **Việc cần làm ở phiên kế tiếp:**
  1. `[@Dev]` mở & merge PR `dev → main` (và chia sẻ `dataset/processed/asap_prepared.csv` qua Google Drive) để `[@Data]` pull về chạy `T3.2`–`T3.4`.
  2. `[@Dev]` tiếp tục code **Milestone M4** (`T4.1`–`T4.7`: `file_parser.py`, `scorer.py`, `feedback.py`, `db.py`, `test_pipeline.py`) trên nhánh `dev` song song với `[@Data]`.

---

## Phiên #12 — 2026-12-17
- **Mục tiêu phiên:**
  - Trên nhánh `dev` với tư cách `[@Dev]`, triển khai hoàn chỉnh toàn bộ **Milestone M4 (`T4.1`–`T4.7`)** — các module lõi chạy cục bộ không phụ thuộc GUI, chưa cần chờ trọng số thật từ `T3.2` hay `demo_samples/` từ `T6.1`. (Chưa commit/push theo yêu cầu để người dùng tự kiểm tra.)
- **Các tệp đã tạo / cập nhật (trên nhánh `dev`):**
  - `file_parser.py` (`T4.1`–`T4.2` ✅): Trích xuất `.txt` (tự nhận BOM UTF-32/UTF-16, UTF-8-SIG/UTF-8/cp1252/latin-1, chặn nhị phân NUL), `.docx` (đoạn văn + bảng + khử trùng ô gộp qua `iter_inner_content()`), `.pdf` (dùng `pymupdf` 2.x với fallback `fitz` tránh `FutureWarning`, chặn PDF mật khẩu và PDF ảnh quét `< 20` ký tự). Giữ nguyên chính tả/stopwords/dấu câu/chữ hoa gốc. Bổ sung `compute_text_stats()` và `check_essay_warnings()` (`< 30` từ, cảnh báo không phải tiếng Anh với ngưỡng `MIN_ENGLISH_ALPHA_RATIO = 0.90`).
  - `scorer.py` (`T4.3` ✅): `EssayScorer` & `ScoreResult` (kèm `format_asap_score()`, `unload()`, `get_model_info()`). Tự động chọn thiết bị `CUDA` → `ONNX-CPU` → `PyTorch-CPU`, hỗ trợ fallback thư mục `models/deberta_aes/` khi dùng đường dẫn mặc định `models/deberta_aes_onnx/`. Định nghĩa bảng `ASAP_SCORE_RANGES` / đọc `prompts_asap.json` trực tiếp để nhánh `ONNX-CPU` không import `torch` (xác thực chạy được ngay cả khi `sys.modules['torch'] = None`). Cài đặt **Sliding Window + Mean Pooling** (theo lô `chunk_batch_size`, NumPy regression head từ `head_weights.npz`, khớp `predict_single_sliding_window` của M3 `< 1e-4`).
  - `feedback.py` (`T4.4`–`T4.5` ✅): `FeedbackEngine`, `FeedbackResult` (kèm `to_detail_json()` / `from_detail_json()`), `SuggestionItem`. Tích hợp `google-genai` (`gemini-2.5-flash`, `temperature=0.2`, `response_mime_type="application/json"`, `types.Schema` cố định, *Score-grounded Prompting* chống prompt-injection, timeout cứng `15000 ms`, `HttpRetryOptions(attempts=1)`). Đọc `GEMINI_API_KEY` từ `.env` qua `python-dotenv`, từ chối khóa mẫu, hỗ trợ `reload_config()` và `test_connection()`. **Local Fallback** theo 4 khung điểm (`0–4.0`, `4.1–6.5`, `6.6–8.0`, `8.1–10.0`) + thống kê ngôn ngữ khi tắt LLM/thiếu key/timeout/429/401/403/mất mạng/JSON lỗi.
  - `db.py` (`T4.6` ✅): `create_database()`, `save_result()`, `load_all_results()`, `update_feedback()`, `delete_result()`, `export_clean_csv()`, `build_record()`, `generate_ma_bai()`. Chuẩn `utf-8-sig`, `newline=""`, `quoting=csv.QUOTE_ALL`, `csv.field_size_limit` = 10 MB, an toàn đa luồng `threading.RLock()`, ghi nguyên tử qua `.tmp` + `os.replace()` (tự dọn `.tmp`), bắt `PermissionError` với thông báo tiếng Việt thân thiện khi Excel đang mở file.
  - `test_pipeline.py` (`T4.7` ✅): Script CLI kiểm thử nhanh `file_parser → scorer → feedback → db` ở chế độ `offline`/`online`/`both`, hỗ trợ `--tiny-model` (tự dựng DeBERTa-v3 ONNX mini tạm trong `tempfile` khi chưa có trọng số thật) và `--mock-online`.
  - `test_m4_modules.py`: Bộ 18 ca unit/integration test bao phủ toàn bộ `T4.1`–`T4.7`.
  - `requirements.txt`: Bổ sung `protobuf>=4.25.0`, `safetensors>=0.4.0`, `tiktoken>=0.7.0` cho nhóm suy luận DeBERTa-v3.
  - Môi trường `.venv`: cài đặt `python-docx 1.2.0`, `PyMuPDF 2.2`, `google-genai 3.11.1`, `python-dotenv 1.2.4`.
  - Cập nhật `docs/taskboard.md` (**M4 `7/7` ✅**, Tổng **`23 / 41`** — 56%) và `docs/session_log.md`.
- **Kết quả kiểm thử:**
  - `.venv\Scripts\python.exe -m unittest test_m4_modules.py -v`: **18 / 18 PASS** (`67.282s`, `OK`).
  - `.venv\Scripts\python.exe test_pipeline.py --tiny-model --mode both`: **PASS** (`exit 0`, `28s` — Offline Fallback OK, Online tự động fallback khi chưa có `GEMINI_API_KEY`, xuất CSV 14 cột `UTF-8-SIG + QUOTE_ALL` OK).
  - *Hạng mục chưa kiểm thử live (đã ghi chú rõ):* chưa có trọng số thật `models/deberta_aes_onnx/` (`T3.2`/`T3.5`), chưa có tệp `.env` chứa `GEMINI_API_KEY` thật, và chưa có `demo_samples/` của `[@Data]` (`T6.1` → sẽ test nghiệm thu ở `T6.2`).
- **Vấn đề gặp phải & Cách xử lý:**
  1. `PyMuPDF 2.2` cảnh báo `FutureWarning` khi `import fitz` → đổi sang `import pymupdf` kèm fallback `fitz`.
  2. `vi_text` tiếng Việt có tỷ lệ chữ cái Latin ASCII đạt `70.1%` (chủ yếu do phụ âm ASCII) khiến ngưỡng ban đầu `0.70` bỏ lọt → nâng `MIN_ENGLISH_ALPHA_RATIO` lên `0.90` và bổ sung test từ mượn tiếng Anh (`résumé`, `café`, `naïve`) không bị báo nhầm.
  3. `transformers 5.27.1` tự nạp `torch` khi `import AutoTokenizer` nếu máy có sẵn `torch` (kể cả khi `USE_TORCH=0`), nhưng chạy trơn tru khi `torch` không được cài → giữ `scorer.py` không import `torch` ở top-level và kiểm chứng bằng `sys.modules['torch'] = None` trong subprocess.
- **Trạng thái Taskboard:** **`23 / 41`** (M0: `3/3` ✅, M1: `7/7` ✅, M2: `5/5` ✅, M3: `1/6` 🔄, **M4: `7/7` ✅** — đã hoàn thành thêm: `T4.1`–`T4.7`).
- **Việc cần làm ở phiên kế tiếp:**
  1. Người dùng (`[@Dev]`) kiểm tra `git status` / `git diff`, sau đó tự commit & push nhánh `dev` (mở PR vào `main` nếu muốn).
  2. Triển khai **Milestone M5 (`T5.1`–`T5.7`)**: giao diện Desktop `ttkbootstrap` (`main.py` 4 Tab + `Toplevel` chi tiết + biểu đồ `matplotlib`).

---

## Phiên #13 — 2026-12-17
- **Mục tiêu phiên:**
  - Trên nhánh `dev` với tư cách `[@Dev]`, triển khai hoàn chỉnh toàn bộ **Milestone M5 (`T5.1`–`T5.7`)** — ứng dụng Desktop `ttkbootstrap` (`main.py`) đủ 4 Tab, cửa sổ chi tiết `Toplevel`, biểu đồ `matplotlib` nhúng và kiểm thử tự động GUI. (Chưa commit/push để người dùng tự kiểm tra.)
- **Các tệp đã tạo / cập nhật (trên nhánh `dev`):**
  - `main.py` (`T5.1`–`T5.7` ✅):
    - `AESApplication`: Cửa sổ `ttkbootstrap` chủ đề `flatly` (`1150×720`, tối thiểu `980×620`, căn giữa), header bar kèm badge trạng thái, `Notebook` 4 Tab, thanh trạng thái đáy (mô hình / tác vụ / Gemini). Khởi động nạp mô hình trên `threading.Thread(daemon=True)` (vẫn mở bình thường và cảnh báo nếu chưa có trọng số), khóa suy luận bằng `threading.Lock()`, không import `torch`/`transformers`/`matplotlib` lúc mở cửa sổ (`window_ready=1.883s` trong sandbox).
    - **Đồng bộ đa luồng an toàn tuyệt đối:** Worker thread chỉ đẩy callback vào `queue.SimpleQueue` và luồng chính rút định kỳ mỗi `20 ms` qua `after()` (worker không chạm bất kỳ đối tượng Tk nào, triệt tiêu `RuntimeError: main thread is not in main loop`).
    - `TraitScoreChart` (`T5.3`): Biểu đồ thanh ngang 3 tiêu chí (`FigureCanvasTkAgg`, khởi tạo lười `matplotlib`), tô màu theo 4 khung điểm `flatly`, căn thẳng cột nhãn `x.x / 10` ở `x=10.28` để vạch tham chiếu `Tổng` không bao giờ cắt ngang chữ; tái sử dụng 1 `Figure`/`Axes` tránh rò RAM.
    - **Tab 1 (`T5.2`):** Chọn 8 đề ASAP (kèm popup *Xem đề*) hoặc *Đề bài tự do*, nhập text (đếm từ/câu/TTR live có debounce `80 ms`) hoặc mở `.txt`/`.docx`/`.pdf`, công tắc Gemini (mặc định đọc `ENABLE_LLM_DEFAULT`), thẻ điểm tổng + 3 tiêu chí, biểu đồ, khung nhận xét & gợi ý định dạng màu, nút *Lưu lại kết quả vào CSV* khi gặp `PermissionError` (giữ nguyên kết quả trên màn hình).
    - **Tab 2 (`T5.4`):** Chọn nhiều tệp / cả thư mục (chống trùng), mặc định tắt Gemini (khi bật giãn cách `2.5s`/bài bằng `stop_event.wait()`), `Progressbar`, nút *Dừng*, `Treeview` tô màu dòng lỗi (nhấp đúp xem chi tiết lỗi), thống kê lô & xuất CSV lô 14 cột sạch.
    - `DetailWindow` (`T5.5`): `Toplevel` (`1080×700`) chia 2 cột: toàn văn bài luận (trái) và 4 điểm + biểu đồ + nhận xét + bảng `Treeview` gợi ý sửa lỗi (kèm khung xem đầy đủ dòng chọn) + nút *"✨ Tạo / Cập nhật giải thích Gemini"* lưu lại vào `ketqua_chamdiem.csv` và đồng bộ Tab 2/Tab 3.
    - **Tab 3 (`T5.6`):** Bảng `Treeview` lịch sử, tìm kiếm theo tên/mã/lô, lọc theo đề bài, thống kê nhanh, xóa bản ghi có xác nhận, nút *Xuất CSV báo cáo* 14 cột `utf-8-sig` theo đúng bộ lọc.
    - **Tab 4 (`T5.7`):** Chọn/kiểm tra thư mục trọng số (liệt kê `✓/✗` từng tệp), nút *Nạp lại mô hình*, nhập/ẩn-hiện `GEMINI_API_KEY`, chọn `GEMINI_MODEL`, bật/tắt `ENABLE_LLM_DEFAULT`, lưu vào `.env` qua `dotenv.set_key`, nút *Kiểm tra kết nối Gemini* chạy nền, và nút mở thư mục dự án / CSV.
  - `test_m5_gui.py`: Bộ 7 ca kiểm thử tự động bao phủ `T5.1`–`T5.7` và các kịch bản `QA-01`–`QA-08` (chạy ẩn cửa sổ `withdraw()`), kèm kiểm tra AST mọi `threading.Thread` đều có `daemon=True` và subprocess kiểm tra khởi động không import `torch`/`transformers`.
  - Môi trường `.venv`: cài đặt `ttkbootstrap 2.2.8` (tương thích sẵn `pillow 13.0.0`).
  - Cập nhật `docs/taskboard.md` (**M5 `7/7` ✅**, Tổng **`30 / 41`** — 73%, `[@Dev]` chỉ còn `1` task: `T3.5`) và `docs/session_log.md`.
- **Kết quả kiểm thử:**
  - `.venv\Scripts\python.exe -m unittest test_m5_gui.py -v`: **7 / 7 PASS** (`13.969s`, `OK`).
  - Kiểm tra trực quan 3 ảnh render biểu đồ (`chart_mid_v2.png`, `chart_high_v2.png` có `10.0 / 10`, `chart_low_v2.png` trong `scratch/`): nhãn tiếng Việt sắc nét, thẳng cột, không chồng vạch `Tổng`.
  - Đo khởi tạo cửa sổ (không tải `matplotlib`/`torch`/`transformers`): `window_ready = 1.883s` (`mpl_loaded=False`, giảm từ `4.620s` trước khi lazy-init). *(Lưu ý: `pandas` tốn ~`1.9s` khi import trong sandbox; trên môi trường máy thật ngoài sandbox thường nhanh hơn, vẫn mở ngay trước khi nạp mô hình AI.)*
- **Vấn đề gặp phải & Cách xử lý:**
  1. `ttkbootstrap 2.2.8` bỏ đường dẫn cũ `ttkbootstrap.scrolled` → xây dựng helper `make_scrolled_text()` (`tk.Text` + `tb.Scrollbar`) tương thích cả `ttkbootstrap 1.x` và `2.x`. *(Lưu ý: `ttkbootstrap 2.2.8` in `DeprecationWarning` nhẹ cho tên chủ đề `flatly` dự kiến bỏ ở bản 3.0; vẫn giữ `flatly` theo đúng đặc tả `T5.1`.)*
  2. Gọi `self.root.winfo_exists()` từ worker thread gây `RuntimeError: main thread is not in main loop` khi vòng lặp sự kiện chưa kịp chạy → đổi sang `queue.SimpleQueue` + `_poll_ui_queue()` mỗi `20 ms` trên luồng chính cho cả `AESApplication` và `DetailWindow`.
  3. Vạch tham chiếu đứt nét `Tổng` ở bản nháp đầu của `TraitScoreChart` cắt qua nhãn số điểm → dời cột nhãn `x.x / 10` ra lề phải `x=10.28` (`xlim=(0, 11.95)`), đồng thời chuyển `matplotlib` sang khởi tạo lười.
- **Trạng thái Taskboard:** **`30 / 41`** (M0: `3/3` ✅, M1: `7/7` ✅, M2: `5/5` ✅, M3: `1/6` 🔄, M4: `7/7` ✅, **M5: `7/7` ✅** — đã hoàn thành thêm: `T5.1`–`T5.7`).
- **Việc cần làm ở phiên kế tiếp:**
  1. `[@Dev]` kiểm tra diff, chạy thử `.venv\Scripts\python.exe main.py`, rồi commit/push nhánh `dev` và mở PR merge vào `main`.
  2. Chờ `[@Data]` hoàn tất `T3.2`–`T3.4` & `T6.1` → `[@Dev]` chạy `T3.5` (xuất `models/deberta_aes_onnx/` từ checkpoint thật) rồi cùng `[@Data]` hoàn tất M6 (`T6.2`–`T6.6`).

---

## Phiên #14 — 2026-12-24 *(Checkpoint tạm dừng giữa M3)*
- **Mục tiêu phiên:**
  - Bắt đầu triển khai toàn bộ **Milestone M3 (`T3.2`–`T3.6`)** trên RTX 3050 4 GB cục bộ; tạm dừng sạch có checkpoint theo yêu cầu người dùng sau khi xong trọn vẹn **Fold 0 / 5** của `T3.2`.
- **Các tệp đã tạo / cập nhật (trên nhánh `dev`):**
  - Môi trường `.venv`: cài thêm `tiktoken 0.14.0`; tải cục bộ `microsoft/deberta-v3-base` (`350.65 MB` + `tokenizer.json 8.26 MB`) vào `models/hf_pretrained/deberta-v3-base/` (gitignored).
  - `training/03_train_deberta_v3.py`:
    1. Sửa lỗi `transformers 5.x` tự nạp `microsoft/deberta-v3-base` ở `torch.float16` (ép `.float()` FP32 master weights để không underflow khi train AMP).
    2. Bật `AdamW(fused=True)` + TF32 và thêm cờ `--freeze-word-embeddings` (đóng băng 98.4M tham số tra từ, giữ 100% 12 tầng Transformer + head được train): hạ đỉnh VRAM từ `4268 MB` (tràn WDDM) xuống `2505 MB / 4096 MB`, đẩy tốc độ từ `~42 phút/epoch` xuống `~16–18 phút/epoch`.
    3. Nâng cấp `predict_single_sliding_window()` sang **Sliding Window căn lề phải đủ độ dài (`768/384`, không tạo đoạn cụt ở cửa sổ cuối)** — phục hồi Set 8 QWK từ `0.6602` lên `0.7485` (`+0.0883`) và Mean QWK Fold 0 từ `0.7712` lên **`0.7855`**.
  - `scorer.py`: Đồng bộ thuật toán Sliding Window căn lề phải (`window=max_length`, `stride=max_length//2`) khớp `03_train_deberta_v3.py`.
  - `training/export_onnx.py`: Tối ưu `verify_qwk_drift()` chạy PyTorch FP32 trên GPU (khi có CUDA) cho tốc độ đối chiếu nhanh gấp ~50×, ONNX INT8 vẫn chạy CPU chuẩn.
  - `.gitignore`: Thêm `training/results/*/checkpoints/` để không vô tình commit checkpoint/tokenizer cục bộ.
  - **Checkpoint đã lưu an toàn cho `T3.2` (Fold 0 / 5 hoàn tất):**
    - `training/results/deberta_v3/deberta_cv_fold0_metrics.json` & `deberta_cv_fold0_oof.csv`
    - `training/results/deberta_v3/checkpoints/deberta_cv_fold0/` & `checkpoints/best_overall/` (`model.safetensors`, `config.json`, `aes_head_config.json`, `tokenizer.json`, `tokenizer_config.json`)
- **Kết quả Fold 0 (`T3.2` — đã kiểm chứng):**
  - **Mean QWK = `0.7855`** (vượt Baseline 2 BERT Fold 0 `0.7687` tới **`+0.0168`**), **RMSE10 = `1.2207`**, **3-Trait Pearson $r$ = `0.8192`** (Set 1=`0.8236`, Set 2=`0.6584`, Set 3=`0.6950`, Set 4=`0.8411`, Set 5=`0.8293`, Set 6=`0.8266`, Set 7=`0.8617`, Set 8=`0.7485`).
  - `training/test_m3_pipeline.py`: **2 / 2 PASS** (`6.6s`).
  - GPU đã giải phóng hoàn toàn (`0 MiB`, `0%`).
- **Trạng thái Taskboard:** **`30 / 41`** *(giữ nguyên `T3.2` chưa tick vì mới xong Fold 0/5; toàn bộ kết quả Fold 0 đã lưu để resume tự động)*.
- **Việc cần làm khi tiếp tục (1 lệnh resume từ Fold 1):**
  1. Chạy tiếp `T3.2` (tự động nạp sẵn Fold 0 `0.7855` và train tiếp Fold 1 → Fold 4):
     ```powershell
     $env:PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128'; .venv\Scripts\python.exe training/03_train_deberta_v3.py --mode cv --model-name models/hf_pretrained/deberta-v3-base --output-dir training/results/deberta_v3 --folds 0 1 2 3 4 --max-length 768 --epochs 4 --batch-size 4 --grad-accum 4 --eval-batch-size 8 --precision auto --freeze-word-embeddings --keep-only-best-overall --eval-sliding-window --sw-window 768 --sw-stride 384
     ```
  2. Tiếp tục lần lượt `T3.3` (Cross-Prompt LOPO 8 sets), `T3.4` (phân tích lỗi Top-20), `T3.5` (xuất ONNX INT8 & kiểm chứng QWK `< 0.005`), `T3.6` (benchmark CPU/RAM + test `scorer.py`/`test_pipeline.py`), tổng hợp biểu đồ & chốt `docs/taskboard.md`.

---

## Phiên #15 — 2026-12-25 *(Hoàn tất `T3.2`, `T3.4`, `T3.5`, `T3.6` — Tạm dừng `T3.3` có checkpoint)*
- **Mục tiêu phiên:**
  - Chạy tiếp toàn bộ Milestone M3 (`T3.2` → `T3.6`); tạm dừng sạch `T3.3` (Cross-Prompt LOPO) theo yêu cầu người dùng sau khi đã hoàn tất và nghiệm thu 4/5 task còn lại (`T3.2`, `T3.4`, `T3.5`, `T3.6`).
- **Các tệp đã tạo / cập nhật:**
  - `training/03_train_deberta_v3.py`: Sửa lỗi nạp `config.json` `dtype="float16"` thành `float32` trong `save_model_bundle`/`load_model_bundle` (tránh lỗi `Half vs Float` trên `transformers 5.x`), bổ sung `torch.cuda.empty_cache()` cuối mỗi epoch và `map_location="cpu"` + `del ckpt` khi resume (triệt tiêu rò `736 MB` VRAM khi khôi phục giữa fold).
  - `scorer.py`: Ép `enc_config.dtype = "float32"` + `.float()` trong `_build_pytorch_model` để nạp sạch bundle PyTorch.
  - `training/export_onnx.py`: Nâng cấp sang **Weight-Only INT8 block-wise (`MatMulNBitsQuantizer`, `bits=8, block_size=128, is_symmetric=True`, giữ activation & head ở FP32)** miễn nhiễm với activation outlier cực lớn của DeBERTa-v3 (`act_max=221.3, w_max=47.1`), kết hợp nén **FP16 không mất mát** cho bảng `word_embeddings` 128K từ (`-197 MB`), và sắp xếp theo độ dài văn bản khi đối chiếu QWK.
  - **Sản phẩm `T3.2` (5-Fold CV hoàn tất):**
    - `training/results/deberta_v3/deberta_cv_fold{0..4}_{metrics.json,oof.csv}`, `deberta_cv_metrics.json`, `deberta_cv_oof.csv` (`12.978` dòng), `error_analysis_top20.csv`, `checkpoints/best_overall/` (Fold 4, `QWK = 0.8012`).
  - **Sản phẩm `T3.4` (Error Analysis hoàn tất):**
    - `docs/reports/t3_4_error_analysis.csv` (20 dòng phân tích chi tiết, chuẩn `utf-8-sig` + `QUOTE_ALL`) và `docs/reports/t3_4_error_analysis_summary.md`.
  - **Sản phẩm `T3.5` & `T3.6` (ONNX INT8 & Benchmark hoàn tất):**
    - `models/deberta_aes_onnx/` (`model_quantized.onnx` `328.84 MB`, `head_weights.npz` `0.76 MB`, `aes_head_config.json`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `onnx_export_report.json`, `cpu_benchmark_t36.json` — bản sao JSON lưu thêm tại `training/results/deberta_v3/`).
  - **Checkpoint tạm `T3.3` (LOPO):** `_resume_deberta_lopo_set1.pt` + `_best_state_deberta_lopo_set1.pt` (xong Set 1 Epoch 1/4 trong `742.8s` = `12.4 phút`, `Val QWK = 0.6883`, `VRAM = 2518 MB`).
  - Cập nhật `docs/taskboard.md` (**M3 `5/6` 🔄**, Tổng **`34 / 41` — 83%**, điền bảng Mục 4.1) và `docs/session_log.md`.
- **Kết quả Thực nghiệm & Kiểm thử:**
  - **`T3.2` (5-Fold CV OOF trên 12.978 bài):** **Mean QWK = `0.7962`** (`0.7959 ± 0.0056`: `F0=0.7855, F1=0.7964, F2=0.8003, F3=0.7962, F4=0.8012`), **RMSE10 = `1.2261`**, **MAE10 = `0.9222`**, **Overall `r=0.8531 / ρ=0.8509`**, **3-Trait TB `r=0.8211`** (`G=0.8159, V=0.8080, C=0.8395`). Vượt cả Ridge, LightGBM và BERT-base trên **8/8 bộ đề**: `S1=0.8420 (+0.033), S2=0.7141, S3=0.7111, S4=0.8330, S5=0.8252, S6=0.8225, S7=0.8492, S8=0.7721 (+0.030)`.
  - **`T3.5` (ONNX Weight-Only INT8 vs PyTorch FP32 trên 2.595 bài Fold 4):** Dung lượng `702.95 MB → 328.84 MB (-53.2%)`; `max |PyTorch - ONNX INT8| = 0.003383`; **PyTorch QWK = `0.7998` vs ONNX INT8 QWK = `0.8011` (`Δ = -0.00130 < 0.005` ✅ PASS)**.
  - **`T3.6` (Benchmark CPU tiến trình độc lập):** TB **`0.855s/bài`** (`len 256=0.299s, 384=0.545s, 512=0.828s, 768=1.749s` ≤ `3.5s` ✅), RAM đỉnh **`1.03 GB`** (≤ `1.5 GB` ✅). `test_pipeline.py --mode both --mock-online` PASS (`256 ms`), `EssayScorer` thật chấm chính xác Set 8 > 800 từ (`40/60` = đúng điểm giám khảo, `win=2`).
  - GPU đã giải phóng (`0 MiB`, `0%`).
- **Trạng thái Taskboard:** **`34 / 41`** (M0 `3/3` ✅, M1 `7/7` ✅, M2 `5/5` ✅, M3 `5/6` 🔄, M4 `7/7` ✅, M5 `7/7` ✅ — đã hoàn thành thêm: `T3.2`, `T3.4`, `T3.5`, `T3.6`).
- **Việc cần làm khi tiếp tục:**
  1. Chạy nốt **`T3.3` (Cross-Prompt LOPO 8 bộ đề — tự động resume từ Set 1 Epoch 2/4)**:
     ```powershell
     $env:PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128'; .venv\Scripts\python.exe training/03_train_deberta_v3.py --mode lopo --model-name models/hf_pretrained/deberta-v3-base --output-dir training/results/deberta_v3 --lopo-sets 1 2 3 4 5 6 7 8 --max-length 768 --epochs 4 --batch-size 4 --grad-accum 4 --eval-batch-size 8 --precision auto --freeze-word-embeddings --eval-sliding-window --sw-window 768 --sw-stride 384
     ```
  2. Vẽ 2 biểu đồ báo cáo 300 DPI (`fig09_m3_all_models_comparison.png`, `fig10_m3_lopo_and_error_analysis.png`), điền dòng LOPO vào Mục 4.1, đóng cổng **M3 (`6/6` ✅)** và chạy lại `test_m4_modules.py` + `test_m5_gui.py`.

---

## Phiên #16 — 2026-12-26 *(Hoàn tất `T3.3` Cross-Prompt LOPO, Biểu đồ M3 & Đóng cổng Milestone M3 `6/6` ✅)*
- **Mục tiêu phiên:**
  - Chạy hoàn tất phần còn lại của **`T3.3` (Cross-Prompt LOPO 8 bộ đề ASAP)**, tổng hợp bảng CSV + 2 biểu đồ báo cáo 300 DPI (`fig09`, `fig10`), chạy toàn bộ kiểm thử hồi quy M3 + M4 + M5, và đóng cổng Milestone **M3 (`6/6` ✅)**.
- **Các tệp đã tạo / cập nhật:**
  - `training/03_train_deberta_v3.py`: Bổ sung `torch.cuda.empty_cache()` trước bước đánh giá `val_loader`/`test_loader` và đổi nạp `_best_state_*.pt` sang `map_location="cpu"` + `del best_sd; gc.collect()`, triệt tiêu hoàn toàn lỗi `CUBLAS_STATUS_INTERNAL_ERROR` khi chạy nhiều split liên tiếp trên GPU 4 GB (VRAM đỉnh ổn định **`2444–2455 MB`** với `--eval-batch-size 4`).
  - `training/results/deberta_v3/deberta_lopo_set{1..8}_{metrics.json,oof.csv}`, `deberta_lopo_metrics.json`, `deberta_lopo_oof.csv` (`12.978` dòng, 0 NaN, không còn tệp `_resume_*`/`_best_state_*`).
  - `training/summarize_m3.py`: Script tổng hợp toàn bộ thực nghiệm M2 + M3 (`Ridge`, `LightGBM`, `BERT-base`, `DeBERTa-v3 5-Fold CV`, `DeBERTa-v3 LOPO`, `DeBERTa-v3 ONNX INT8`) xuất `m3_all_models_comparison.csv`, `m3_per_prompt_qwk_comparison.csv`, và 2 hình báo cáo 300 DPI:
    - `docs/figures/deberta/fig09_m3_all_models_comparison.png`
    - `docs/figures/deberta/fig10_m3_lopo_and_error_analysis.png`
  - Cập nhật `docs/taskboard.md` (**M3 `6/6` ✅**, Tổng **`35 / 41` — 85%**, điền đủ Mục 4.1 & 4.2) và `docs/session_log.md`.
- **Kết quả Thực nghiệm & Kiểm thử:**
  - **`T3.3` Cross-Prompt LOPO (8 bộ đề chưa từng thấy, `12.978` bài):**
    - **Mean QWK = `0.5382`** (`0.5382 ± 0.1157`), **RMSE10 = `1.8972`**, **MAE10 = `1.5555`**, **Overall `r=0.6517 / ρ=0.6448`**, **Pooled 3-Trait TB `r=0.4841`** (`G=0.4558, V=0.5103, C=0.4861`).
    - **QWK từng bộ đề chưa thấy:** `S1=0.6472, S2=0.4789, S3=0.5606, S4=0.6440, S5=0.5313, S6=0.6494, S7=0.5149, S8=0.2792`.
    - **Phát hiện học thuật nổi bật:** Tính riêng trong từng đề chưa thấy (*Within-Prompt*), tương quan xếp hạng vẫn rất cao — **Within-Prompt TB Overall `r=0.7692`** (`0.7235–0.8263`, kể cả Set 8 `r=0.7248`) và **Within-Prompt TB 3-Trait `r=0.7333`** (`0.6729–0.7790`). Suy giảm QWK ở Cross-Prompt (đặc biệt Set 8 có độ dài trung bình gấp ~3× Sets 1–7) chủ yếu do **dịch chuyển chuẩn hóa độ dài & thang rubric giữa các đề**, không phải mất năng lực xếp hạng chất lượng bài viết.
  - **Kiểm thử hồi quy toàn hệ thống (27/27 PASS):**
    - `training/test_m3_pipeline.py`: **2 / 2 PASS**
    - `test_m4_modules.py`: **18 / 18 PASS** (`15.3s`)
    - `test_m5_gui.py`: **7 / 7 PASS** (`4.9s`)
  - Đã kiểm tra trực quan 2 biểu đồ `fig09` và `fig10` (300 DPI, không chồng chữ/chú giải), GPU giải phóng hoàn toàn (`0 MiB`, `0%`), không phát sinh tệp rác.
- **Trạng thái Taskboard:** **`35 / 41`** (`85%` — M0 `3/3` ✅, M1 `7/7` ✅, M2 `5/5` ✅, **M3 `6/6` ✅**, M4 `7/7` ✅, M5 `7/7` ✅, M6 `0/6` ⬜; hoàn thành thêm `T3.3`).
- **Việc cần làm ở phiên kế tiếp:**
  - Người dùng review diff trên nhánh `dev` và push/merge vào `main`.
  - Triển khai giai đoạn cuối **M6** (`T6.1`–`T6.6`): tạo `demo_samples/`, chạy checklist `QA-01 → QA-08`, đánh giá định tính Gemini, hoàn thiện `README.md`, viết báo cáo đồ án TTNT và slide bảo vệ.

---

## Phiên #17 — 2026-12-26 *(Triển khai Milestone M6: `T6.1`, `T6.2`, `T6.4`, `T6.5`, `T6.6` ✅ & hạ tầng `T6.3` 40/40 Fallback)*
- **Mục tiêu phiên:**
  - Triển khai toàn bộ Milestone **M6**: xây dựng bộ dữ liệu kiểm thử & demo (`T6.1`), chạy nghiệm thu thực tế `QA-01 → QA-08` kèm ảnh chụp giao diện thật (`T6.2`), xây dựng & chạy đánh giá 40 bài Fold 4 (`T6.3`), hoàn thiện `README.md` (`T6.4`), viết Báo cáo Đồ án TTNT `.md` & `.docx` (`T6.5`), và thiết kế 14 Slide trình chiếu + kịch bản demo PyCharm (`T6.6`).
- **Các tệp đã tạo / cập nhật:**
  - **`T6.1` (`demo_samples/`):** Tạo 15 tệp mẫu (`01`–`10` ASAP Fold 4 held-out đủ 8 bộ đề gồm bài Set 8 dài 848 từ Sliding Window, `11`–`12` Đề tự do `.docx`/`.pdf`, `13_scanned_image_only.pdf` `40 KB`, `14_empty_sample.txt` `0 byte`, `15_unsupported_format.png`), xuất `demo_samples/demo_manifest.csv` và cập nhật `demo_samples/README.md`.
  - **`T6.2` (QA & Sửa lỗi UI):** Chụp 5 ảnh giao diện thật tại `docs/figures/gui/` (`gui_tab1_single_scoring.png`, `gui_tab2_batch_scoring.png`, `gui_detail_window.png`, `gui_tab3_history.png`, `gui_tab4_settings.png`); phát hiện & sửa ngay độ rộng các cột `tree_history` Tab 3 trong `main.py` cho Windows DPI; xuất biên bản `docs/reports/t6_2_qa_checklist_results.md`.
  - **`T6.3` (Đánh giá nhận xét 40 bài):** Viết `training/eval_feedback_t63.py`, chạy thực tế 40 bài Fold 4 phân tầng (`5` bài/Set × `8` Sets) ở chế độ `--mode fallback` → xuất `docs/reports/t6_3_gemini_qualitative_eval.csv` và `docs/reports/t6_3_feedback_eval_summary.md` (sẵn sàng 1 lệnh `--mode gemini` sau khi nạp `GEMINI_API_KEY`).
  - **`T6.4`:** Hoàn thiện `README.md` và cập nhật `models/README.md` khớp đúng 6 tệp triển khai `models/deberta_aes_onnx/`.
  - **`T6.5`:** Viết báo cáo đồ án TTNT đầy đủ tại `docs/reports/BAO_CAO_DO_AN_TTNT.md` và xuất bản Word `docs/reports/BAO_CAO_DO_AN_TTNT.docx` (`2.51 MB`, 90 đoạn, 5 bảng chuẩn, nhúng đủ 12 biểu đồ EDA/M2/M3 & ảnh GUI thật).
  - **`T6.6`:** Thiết kế 14 slide 16:9 trình chiếu trực tiếp/xuất PDF tại `docs/reports/SLIDE_BAO_VE_TTNT.html` cùng lời thuyết trình, kịch bản demo PyCharm 5 phút & 10 câu hỏi phản biện tại `docs/reports/SLIDE_THUYET_TRINH_VA_KICH_BAN_DEMO.md`.
  - Cập nhật `docs/taskboard.md` (**`40 / 41` — 98%**, M6 `5/6`, QA Gate `8/8`) và `docs/session_log.md`.
- **Kết quả Kiểm thử & Xác thực:**
  - **52 / 52 Unit & Integration Tests PASS (`29.0s`):** `test_losses_and_metrics.py` (`25/25`), `test_m3_pipeline.py` (`2/2`), `test_m4_modules.py` (`18/18`), `test_m5_gui.py` (`7/7`).
  - **CLI `test_pipeline.py` trên `demo_samples/02_set1_good_computers.txt` + mô hình thật ONNX INT8:** PASS (`9.3/10`, `11/12`, `1284 ms`, xuất CSV 14 cột `utf-8-sig`).
  - **Nghiệm thu thực tế `QA-01 → QA-08`:** **8 / 8 PASS** (`window_build = 0.727s`, nạp ONNX `6.55s`, lô 15 tệp hỗn hợp `9.88s`, `12` thành công + `3` lỗi bắt chuẩn, CSV BOM `utf-8-sig`, xử lý `PermissionError`).
  - **Đánh giá 40 bài `T6.3` (`fallback`):** DeBERTa ONNX `MAE = 0.89` (`535 ms/bài`), `Local Fallback` đạt `40/40 (100%)` chuẩn cấu trúc, khớp khung điểm & đủ 3 tiêu chí (`1.2 ms/bài`).
  - **Kiểm tra liên kết & tệp Word:** `49/49` đường dẫn/ảnh trong 8 tệp báo cáo/slide/README đều tồn tại (`broken = 0`), `BAO_CAO_DO_AN_TTNT.docx` mở hợp lệ đủ 12 ảnh nhúng. GPU nhàn rỗi (`0 MiB`, `0%`).
- **Trạng thái Taskboard:** **`40 / 41`** (`98%` — M0–M5 ✅ 100%, M6 `5 / 6` 🔄; hoàn thành thêm `T6.1`, `T6.2`, `T6.4`, `T6.5`, `T6.6`).
- **Việc cần làm duy nhất còn lại (khi có `GEMINI_API_KEY`):**
  1. Điền `GEMINI_API_KEY` vào `.env` (hoặc Tab 4 của `main.py`).
  2. Chạy `.venv\Scripts\python.exe training/eval_feedback_t63.py --mode gemini --delay 3.5` (~2.5 phút) để tự động cập nhật bảng 40 bài live Gemini + chấm tay cột đánh giá và tick chốt `T6.3` (`41/41`).
  3. Kiểm tra lại `git status` / `git diff` rồi commit & push nhánh `dev`, mở PR merge vào `main` và gắn tag `v1.0`.

---

## Phiên #18 — 2026-12-26 *(Cấu hình Live Gemini `gemini-3.5-flash-lite`, Hoàn tất `T6.3` Live 40 Bài & Đóng cổng Toàn Dự án `41 / 41` ✅)*
- **Mục tiêu phiên:**
  - Cấu hình `GEMINI_API_KEY` vào tệp `.env` cục bộ (`gitignored`), kiểm thử kết nối trực tiếp Gemini API, hoàn tất đánh giá live 40 bài `T6.3`, xác thực live QA-02 & QA-06 trên giao diện Desktop và cập nhật đồng bộ toàn bộ báo cáo, Word `.docx`, slide và `taskboard.md` lên **`41 / 41` (100%)**.
- **Vấn đề thực tế phát hiện & Cách xử lý:**
  - Khi kiểm thử kết nối trực tiếp với khóa API mới, Google API trả về `404 NOT_FOUND` cho `gemini-2.5-flash` (ngừng hỗ trợ cho khóa mới, khuyến nghị chuyển sang **`gemini-3.5-flash-lite`**).
  - Đã cập nhật mô hình mặc định sang **`gemini-3.5-flash-lite`** trong `.env`, `.env.example`, `feedback.py`, `main.py` (`GEMINI_MODEL_CHOICES`), `test_pipeline.py` và `README.md` (giữ `gemini-2.5-flash` trong danh sách chọn tương thích ngược).
- **Kết quả Thực nghiệm Live & Kiểm thử:**
  - **`T6.3` Live Gemini trên 40 bài Fold 4 phân tầng (`training/eval_feedback_t63.py --mode gemini --delay 2.5`):**
    - Thành công Live **`Gemini AI`**: **`39 / 40` (`97.5%`)**, tốc độ trung bình **`3.18s/bài`**; duy nhất 1 bài (`ID=824`) gặp lỗi tạm được **`Local Fallback`** tự cứu mượt mà không crash.
    - **Tỷ lệ trích dẫn nguyên văn chính xác (`original_text in essay_text`, chống bịa lỗi):** **`98.6%` (`145 / 147` gợi ý sửa lỗi)**.
    - **Hợp lệ cấu trúc JSON 4 mục:** **`40 / 40` (`100.0%`)** · **Sắc thái nhận xét khớp khung điểm DeBERTa-v3:** **`37 / 40` (`92.5%`)**.
  - **Live QA-02, QA-06 & Tab 4 trên `main.py`:** Chấm live `01_set1_weak_computers.txt` (`3.3/10`, `5/12`, 5/5 gợi ý trích dẫn chuẩn); cập nhật live `DetailWindow` cho `02_set1_good_computers.txt` từ `Local Fallback` → `Gemini AI` (`3` gợi ý sửa, lưu thẳng vào CSV); Tab 4 xác nhận `✅ Kết nối thành công tới Gemini (gemini-3.5-flash-lite)` (khóa API ẩn hoàn toàn bằng `*`).
  - Xuất lại `docs/reports/BAO_CAO_DO_AN_TTNT.docx` kèm 2 ảnh live mới (`gui_detail_window.png`, `gui_tab4_settings.png`), cập nhật `BAO_CAO_DO_AN_TTNT.md`, `SLIDE_BAO_VE_TTNT.html`, `SLIDE_THUYET_TRINH_VA_KICH_BAN_DEMO.md`, `t6_2_qa_checklist_results.md`, `docs/taskboard.md` (**`41 / 41` — 100% ✅**).
- **Trạng thái Taskboard:** **`41 / 41`** (**100% ✅ Hoàn tất toàn bộ M0 → M6!**).

---

## Mẫu ghi nhật ký cho các phiên tiếp theo (Template)

```markdown
## Phiên #XX — YYYY-MM-DD
- **Mục tiêu phiên:**
  - ...
- **Các tệp đã tạo / cập nhật:**
  - ...
- **Kết quả kiểm thử / Thực nghiệm (nếu có):**
  - ...
- **Vấn đề gặp phải & Cách xử lý:**
  - ...
- **Trạng thái Taskboard:** `X / 41` (đã hoàn thành thêm: `T...`)
- **Việc cần làm ở phiên kế tiếp:**
  - ...
```
