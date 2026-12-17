# Bảng Theo dõi Tiến độ & Phân công (Taskboard)

> **Dự án:** Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring - AES)  
> **Quy mô nhóm:** 2 thành viên ẩn danh theo vai trò (**`[@Dev]`** Thành viên 1 — Chủ nhánh `main` & Lập trình | **`[@Data]`** Thành viên 2 — Nạp dữ liệu, Vận hành train & QA)  
> **Tài liệu liên quan:** [Đặc tả hệ thống (`SYSTEM_SPECIFICATION.md`)](./SYSTEM_SPECIFICATION.md) | [Lộ trình tổng thể (`roadmap.md`)](./roadmap.md) | [Quy tắc Agent (`agents.md`)](./agents.md) | [Nhật ký phiên (`session_log.md`)](./session_log.md)  
> **Cập nhật lần cuối:** 2026-12-17

---

## 1. Bảng Tổng quan Tiến độ & Phân công (Dashboard)

### 1.1. Tiến độ theo Milestone

> Đánh dấu `[x]` vào các mục bên dưới và cập nhật số lượng hoàn thành tại bảng này để theo dõi tiến độ tổng thể.

| Giai đoạn | Tên Milestone | Hoàn thành | Trạng thái | Phụ trách chính (còn lại) | Cổng kiểm duyệt (Gate) |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **M0** | Khởi tạo dự án & Tài liệu đặc tả | `3 / 3` | ✅ Hoàn tất | — *(đã xong)* | Có `SYSTEM_SPECIFICATION.md`, `roadmap.md`, `taskboard.md`, `agents.md`, `session_log.md` |
| **M1** | Dữ liệu ASAP + ASAP++ & EDA | `7 / 7` | ✅ Hoàn tất | — *(đã xong)* | Bộ dữ liệu chuẩn hóa 4 mục tiêu + chia 5-fold & LOPO |
| **M2** | Huấn luyện 2 Mô hình Baseline | `5 / 5` | ✅ Hoàn tất | — *(đã xong)* | Có bảng QWK/RMSE của TF-IDF/LightGBM & BERT-base |
| **M3** | Huấn luyện `DeBERTa-v3` & Xuất ONNX | `1 / 6` | 🔄 Đang làm | `@Dev` (1) · `@Data` (4) | Mean QWK ≥ 0.78, bản ONNX INT8 chạy CPU < 3.5s/bài |
| **M4** | Lập trình các Module Lõi Cục bộ | `7 / 7` | ✅ Hoàn tất | — *(đã xong)* | `file_parser`, `scorer`, `feedback`, `db` chạy pass unit test |
| **M5** | Giao diện Desktop `ttkbootstrap` (`main.py`) | `7 / 7` | ✅ Hoàn tất | — *(đã xong)* | Chạy `python main.py` mượt đủ 4 Tab + Xuất CSV |
| **M6** | Kiểm thử thực tế, QA Demo & Báo cáo TTNT | `0 / 6` | ⬜ Chưa bắt đầu | `@Data` (4) · `@Both` (2) | Pass 100% kịch bản demo & hoàn tất báo cáo/slide |
| **TỔNG** | **Toàn dự án** | **`30 / 41`** | **🔄 Đang triển khai (73%)** | **`11` task còn lại** | — |

### 1.2. Phân vai & Quyền sở hữu tệp (Tránh xung đột Git 100%)

| Nhãn | Vai trò | Nhánh GitHub riêng | Thư mục / Tệp được phép sửa | Đã xong | Còn lại |
| :---: | :--- | :---: | :--- | :---: | :---: |
| **`[@Dev]`** | **Thành viên 1 — Chủ nhánh `main` & Lập trình:** viết code mô hình `DeBERTa-v3`, script xuất ONNX, toàn bộ module lõi Python, giao diện Desktop `main.py`, review/merge PR vào `main` và sửa lỗi kỹ thuật. | `dev` *(và quyền merge `main`)* | `*.py`, `training/*.py`, `training/*.ipynb`, `requirements.txt`, `training/requirements-train.txt`, `prompts_asap.json`, `docs/taskboard.md` | `30` | **`1`** |
| **`[@Data]`** | **Thành viên 2 — Nạp dữ liệu, Vận hành train & QA:** quản lý/nạp `dataset/` lên Google Drive/Colab/Kaggle, chạy huấn luyện `DeBERTa-v3` & LOPO, sao lưu & tải trọng số `models/`, tạo bộ mẫu `demo_samples/`, phân tích lỗi, chấm định tính Gemini, test QA & viết `README.md`. | `data` *(tạo PR vào `main`)* | `demo_samples/**`, `training/results/**` *(CSV/JSON từ Colab/Kaggle)*, `docs/reports/**` *(bảng phân tích lỗi / QA / đánh giá Gemini)*, `README.md` | `0` | **`8`** |
| **`[@Both]`** | **Cả 2 thành viên:** phối hợp viết báo cáo đồ án, làm slide thuyết trình và diễn tập demo. | `dev` + `data` → `main` | Ghép nội dung báo cáo & slide qua Google Docs / Drive | `0` | **`2`** |

> [!IMPORTANT]
> **Quy tắc chống xung đột (Zero-Conflict Rule):**
> 1. Hai thành viên **không sửa chung tệp**: `[@Dev]` chỉ chạm mã nguồn `.py`/`.ipynb` và `docs/taskboard.md`; `[@Data]` chỉ chạm `demo_samples/`, `training/results/`, `docs/reports/` và `README.md`. Khi `[@Data]` xong task, chỉ cần ghi mã task (VD: `Xong T6.1`) trong mô tả Pull Request để `[@Dev]` đánh dấu `[x]` trên `main`.
> 2. **Các tệp nặng đã nằm trong `.gitignore`** (`dataset/`, `models/`, `.venv/`, `ketqua_chamdiem.csv`) → **trao đổi qua Google Drive chung**, không cố `git add -f` lên GitHub.

### 1.3. Lịch chạy Song song Độc lập (26 task còn lại — Không ai phải chờ ai)

| Đợt | Luồng `[@Dev]` trên nhánh `dev` | Luồng `[@Data]` trên nhánh `data` *(chạy song song)* | Điểm đồng bộ (Merge vào `main`) |
| :---: | :--- | :--- | :--- |
| **Đợt 1**<br>*(Làm ngay)* | 1. **`T3.1`** — Viết `training/03_train_deberta_v3.py` *(ưu tiên đầu tiên)*<br>2. **`T4.1` → `T4.3`** — Code `file_parser.py` & `scorer.py` *(dùng mock/BERT để test sớm)* | 1. **`T6.1`** — Tạo bộ 10–15 file mẫu `demo_samples/` (`.txt`, `.docx`, `.pdf`, 1 PDF scan, 1 file rỗng)<br>2. Nạp `asap_prepared.csv` *(nhận qua Drive)* lên Google Drive / Colab / Kaggle chuẩn bị GPU | `[@Dev]` merge PR `T3.1` & PR `T6.1` vào `main` → `[@Data]` pull `main` để lấy script train, `[@Dev]` lấy `demo_samples/` để test `T4.2`. |
| **Đợt 2**<br>*(Tăng tốc)* | 1. **`T4.4` → `T4.7`** — Code `feedback.py` (Gemini + Fallback), `db.py` (CSV) & `test_pipeline.py`<br>2. **`T3.5`** — Viết `training/export_onnx.py` | 1. **`T3.2`** — Chạy train `DeBERTa-v3-base` **5-Fold CV** trên Colab/Kaggle GPU, sao lưu checkpoint Drive<br>2. **`T3.3`** — Chạy đánh giá **Cross-Prompt LOPO** (8 tập) *(có thể chạy nối tiếp sau `T3.2`)* | `[@Dev]` merge `M4` + `T3.5` vào `main`. `[@Data]` push `metrics.json` & `oof.csv` vào `training/results/` qua PR (và gửi link Drive checkpoint tốt nhất cho `[@Dev]`). |
| **Đợt 3**<br>*(Giao diện & QA)* | 1. **`T5.1` → `T5.7`** — Code toàn bộ GUI `main.py` (4 Tab + `Toplevel` chi tiết + biểu đồ `matplotlib`)<br>2. Chạy `export_onnx.py` xuất `models/deberta_aes_onnx/` từ checkpoint `T3.2` | 1. **`T3.4`** — Phân tích lỗi 10–15 bài sai số lớn nhất từ OOF CSV → lưu vào `docs/reports/`<br>2. **`T6.4`** — Viết nháp/hoàn thiện `README.md` hướng dẫn cài đặt & nạp dữ liệu<br>3. **`T3.6`** — Tải `deberta_aes_onnx/` từ Drive về máy, đo tốc độ CPU & RAM | `[@Dev]` merge `M5` vào `main` → bản ứng dụng hoàn chỉnh `python main.py` sẵn sàng nghiệm thu. |
| **Đợt 4**<br>*(Nghiệm thu & Bảo vệ)* | 1. Sửa bug phát sinh từ QA & chốt bản demo<br>2. **`T6.5` (phần code/AI)** + **`T6.6`** *(cùng `[@Data]`)* | 1. **`T6.2`** — Chạy đủ checklist **QA-01 → QA-08** trên app thật<br>2. **`T6.3`** — Đánh giá định tính 30–50 mẫu nhận xét Gemini<br>3. **`T6.5` (phần dữ liệu/EDA/bảng QWK/lỗi)** + **`T6.6`** | `[@Dev]` merge PR cuối cùng vào `main` và gắn tag phiên bản nộp đồ án `v1.0`. |

### 1.4. Quy ước Nhánh GitHub & Quy trình Push/PR (`main` do `[@Dev]` làm chủ)

```text
main       ●───────────●──────────────●──────────────● (v1.0)  <-- Chỉ [@Dev] được merge (được khóa bảo vệ)
            \         / \            / \            /
dev        ●───●───●   ●───●───●──●   ●───●──────●           <-- [@Dev] code M3/M4/M5 & push tại đây
              \         /            \            /
data           ●───●───● (PR)         ●───●──────● (PR)        <-- [@Data] nạp demo/results/QA & mở PR vào main
```

**1) Lệnh chuẩn hằng ngày cho `[@Data]` (nhánh `data` — KHÔNG bao giờ push thẳng `main`):**
```powershell
# Lần đầu lấy nhánh riêng sau khi clone repo:
git fetch origin
git checkout -b data origin/data

# Mỗi ngày trước khi bắt đầu làm (đồng bộ code mới nhất từ main về nhánh mình):
git checkout data
git fetch origin
git merge origin/main

# Sau khi thêm file trong demo_samples/, training/results/, docs/reports/ hoặc README.md:
git add demo_samples training/results docs/reports README.md
git commit -m "data(T6.1): add demo essay samples for testing"
git push -u origin data
# -> Vào GitHub nhấn "Compare & pull request" (base: main <- compare: data) để [@Dev] duyệt merge.
```

**2) Lệnh chuẩn hằng ngày cho `[@Dev]` (nhánh `dev` & chủ nhánh `main`):**
```powershell
# Chuyển sang nhánh code và push (không đẩy thẳng code chưa xong lên main):
git checkout dev
git add .
git commit -m "feat(T3.1): implement DeBERTa-v3 multi-task training script"
git push -u origin dev
# -> Khi xong 1 đợt/task, vào GitHub duyệt & merge PR từ dev và data vào main.
```

**3) Khóa bảo vệ nhánh `main` trên GitHub (chỉ `[@Dev]` là chủ repo làm 1 lần):**
1. Mở repo trên GitHub → chọn tab **Settings** → menu trái chọn **Branches** *(hoặc **Rules → Rulesets**)* → nhấn **Add classic branch protection rule**.
2. Ô **Branch name pattern** nhập: `main`.
3. Thiết lập tích chọn:
   - **Tích chọn** `Require a pull request before merging` *(giữ mục con `Require approvals` = `1` để `[@Data]` không thể tự merge, bắt buộc chờ `[@Dev]` duyệt)*.
   - **Để trống** `Lock branch` và `Do not allow bypassing the above settings` *(để chỉ mình `[@Dev]` là Admin/chủ repo vẫn được quyền tự merge PR / push)*.
   - **Để trống** `Allow force pushes` và `Allow deletions` *(mặc định chặn `git push --force` và chặn xóa nhánh `main`)*.
4. Nhấn **Create** / **Save changes** để hoàn tất.

**Quy ước nhãn ưu tiên:**
- `[P0]` **Bắt buộc:** Phải hoàn thành để hệ thống chạy được và đủ điều kiện bảo vệ đồ án.
- `[P1]` **Quan trọng:** Nâng cao chất lượng học thuật và trải nghiệm demo (điểm cộng cao).
- `[P2]` **Mở rộng:** Tối ưu thêm nếu dư thời gian.

---

## 2. Chi tiết Tác vụ theo từng Giai đoạn

### M0: Khởi tạo & Đặc tả Hệ thống *(3 / 3 — ✅ Hoàn tất)*
- [x] `T0.1` `[P0]` `[@Dev]` Brainstorming yêu cầu và hoàn thiện [SYSTEM_SPECIFICATION.md](./SYSTEM_SPECIFICATION.md) (kiến trúc Desktop 100% Python tương tự `DemoProject`).
- [x] `T0.2` `[P0]` `[@Dev]` Lập lộ trình tổng thể và quản trị rủi ro tại [roadmap.md](./roadmap.md).
- [x] `T0.3` `[P0]` `[@Dev]` Lập bảng quản lý tác vụ chi tiết tại [taskboard.md](./taskboard.md).

---

### M1: Dữ liệu ASAP + ASAP++ & Tiền xử lý *(7 / 7 — ✅ Hoàn tất)*
> *Ghi chú bàn giao:* Toàn bộ M1 đã hoàn tất trước khi thêm thành viên. `[@Data]` tiếp quản tệp chuẩn `dataset/processed/asap_prepared.csv` (35.4 MB), `folds.csv` và `lopo_splits.json` (nhận qua Google Drive từ `[@Dev]`) để phục vụ nạp dữ liệu train ở M3.

- [x] `T1.1` `[P0]` `[@Dev]` Khởi tạo cấu trúc thư mục dự án (`models/`, `dataset/`, `training/`), tạo `.gitignore`, `.env.example` và `requirements.txt` cơ bản.
- [x] `T1.2` `[P0]` `[@Dev]` Tải bộ dữ liệu Kaggle ASAP (`training_set_rel3.tsv`) và bộ nhãn thành phần **ASAP++** (Sets 1–6) đặt vào `dataset/raw/`.
- [x] `T1.3` `[P0]` `[@Dev]` Tạo `prompts_asap.json` chứa đầy đủ 8 bộ đề ASAP (`asap_set_id`, `code`, `title`, `prompt_text`, `raw_min`, `raw_max`).
- [x] `T1.4` `[P0]` `[@Dev]` Viết `training/01_eda_and_prepare_data.ipynb`: thống kê số bài, độ dài từ, phân bố điểm gốc của 8 bộ đề và lưu biểu đồ EDA (`fig01`–`fig05`) cho báo cáo.
- [x] `T1.5` `[P0]` `[@Dev]` Ghép nhãn ASAP + ASAP++, ánh xạ về 4 mục tiêu (`overall`, `grammar`, `vocabulary`, `coherence`), chuẩn hóa Min-Max $[0, 1]$ và sinh 4 cột trọng số mặt nạ (`w_*`).
- [x] `T1.6` `[P0]` `[@Dev]` Viết hàm chuẩn hóa thẻ ẩn danh ASAP (`@PERSON1`, `@ORGANIZATION1`, `@LOCATION1`, `@DATE1`, `@CAPS1`, `@NUM1`...) thành từ tự nhiên, giữ nguyên lỗi chính tả/dấu câu gốc.
- [x] `T1.7` `[P0]` `[@Dev]` Chia tập cố định **5-Fold Stratified CV** (theo `essay_set` + mức điểm) và danh sách **LOPO** (8 tập Cross-prompt), xuất file `dataset/processed/asap_prepared.csv` để mọi mô hình dùng chung.

---

### M2: Độ đo & Các Mô hình Baseline Đối chứng *(5 / 5 — ✅ Hoàn tất)*
- [x] `T2.1` `[P0]` `[@Dev]` Viết `training/losses_and_metrics.py`: cài đặt chuẩn **QWK** (kèm hàm quy đổi ngược về thang điểm nguyên từng prompt), **RMSE**, **MAE**, **Pearson $r$**, **Spearman $\rho$**, và hàm mất mát **Weighted Masked Smooth L1 + Batch Pearson Loss**.
- [x] `T2.2` `[P0]` `[@Dev]` Kiểm thử đơn vị `losses_and_metrics.py` với dữ liệu giả để xác nhận QWK, quy đổi thang điểm và masked loss tính toán chính xác 100% (`25/25` PASS kể cả autograd PyTorch).
- [x] `T2.3` `[P0]` `[@Dev]` Viết và chạy **Baseline 1** trong `training/02_train_baselines.py`: trích xuất `TF-IDF` (word + char n-grams) + đặc trưng ngôn ngữ thủ công → huấn luyện **Ridge Regression** & **LightGBM** trên 5-fold CV.
- [x] `T2.4` `[P1]` `[@Dev]` Viết và chạy **Baseline 2**: fine-tune `bert-base-uncased` Multi-Task (`max_length = 512`) trên cùng 5-fold CV (đã chạy đủ 5/5 fold trên RTX 3050).
- [x] `T2.5` `[P0]` `[@Dev]` Tổng hợp bảng kết quả thực nghiệm của Baseline 1 và Baseline 2 (Mean QWK trên 8 prompt, RMSE thang 0–10, Pearson $r$ cho 3 tiêu chí) vào Mục 4 và biểu đồ `fig08`.

---

### M3: Huấn luyện `DeBERTa-v3-base` Multi-Task & Xuất ONNX *(1 / 6 · `dev` & `data`)*
- [x] `T3.1` `[P0]` `[@Dev]` Viết `training/03_train_deberta_v3.py`: kiến trúc `microsoft/deberta-v3-base` + Attention-masked Mean Pooling + Multi-Task Regression Head (4 đầu ra Sigmoid), hỗ trợ `max_length = 768`, Mixed Precision `fp16`/`bf16`, Gradient Accumulation, Sliding Window đánh giá, `--mode cv`/`lopo`/`error-analysis`, tự động `--resume` nguyên tử từng fold/epoch và kèm notebook 1-click `training/colab_train_deberta_v3.ipynb`. *(Đã mở khóa cho `[@Data]` chạy `T3.2`–`T3.4`.)*
- [ ] `T3.2` `[P0]` `[@Data]` Nạp `dataset/processed/asap_prepared.csv` lên Google Drive / Colab / Kaggle GPU và chạy huấn luyện `DeBERTa-v3-base` theo kịch bản **5-Fold Stratified CV** bằng script của `T3.1`; sao lưu checkpoint tốt nhất theo Validation Mean QWK vào Drive và nộp lại các tệp `metrics.json` + `oof.csv`. *(`[@Dev]` hỗ trợ nếu gặp lỗi code/OOM.)*
- [ ] `T3.3` `[P1]` `[@Data]` Chạy đánh giá **Cross-Prompt LOPO** (8 tập giữ lại từng bộ đề chưa thấy) trên Colab/Kaggle GPU bằng cờ LOPO của `T3.1`, thu thập file kết quả JSON/CSV và điền số liệu vào Mục 4.1.
- [ ] `T3.4` `[P1]` `[@Data]` Chạy phân tích lỗi (*Error Analysis*): lọc 10–15 bài có sai số lớn nhất giữa điểm `DeBERTa-v3` và điểm giám khảo từ file OOF CSV; đọc nội dung bài và phân loại nguyên nhân (bài quá dài, lạc đề, lỗi viết tắt, chấm gắt...) thành bảng cho báo cáo.
- [ ] `T3.5` `[P0]` `[@Dev]` Viết và chạy `training/export_onnx.py`: chuyển đổi checkpoint tốt nhất từ `T3.2` sang ONNX + lượng tử hóa **INT8**, kiểm chứng độ sụt giảm QWK < 0.005 so với bản PyTorch gốc. *(Code & kiểm thử end-to-end đã hoàn tất, kèm `--benchmark-only` cho `T3.6` — chờ checkpoint thật từ `T3.2` để chạy chốt QWK.)*
- [ ] `T3.6` `[P0]` `[@Data]` Tải thư mục trọng số đã xuất (`models/deberta_aes_onnx/` + tokenizer) từ Drive về đúng đường dẫn trên máy cá nhân, kiểm tra đủ tệp và ghi nhận kết quả đo tốc độ suy luận CPU + RAM (mục tiêu ≤ 3.5 giây/bài, RAM ≤ 1.5 GB).

---

### M4: Xây dựng Các Module Lõi Chạy Cục bộ trên Máy *(7 / 7 ✅ · Nhánh `dev`)*
- [x] `T4.1` `[P0]` `[@Dev]` Viết `file_parser.py`: hỗ trợ trích xuất văn bản sạch từ `.txt`, `.docx` (`python-docx`) và `.pdf` (`PyMuPDF`), kèm tính thống kê (`word_count`, `sentence_count`, `avg_sentence_length`, `type_token_ratio`).
- [x] `T4.2` `[P0]` `[@Dev]` Bổ sung kiểm tra ngoại lệ trong `file_parser.py`: giới hạn ≤ 5MB, từ chối file rỗng / sai định dạng / nhị phân / hỏng / PDF mật khẩu, phát hiện PDF dạng ảnh quét (< 20 ký tự trích xuất) với thông báo lỗi rõ ràng. *(Đã pass unit test trên tệp tạm; sẽ kiểm thử lại bằng bộ `demo_samples/` của `T6.1` tại `T6.2`.)*
- [x] `T4.3` `[P0]` `[@Dev]` Viết `scorer.py` (`EssayScorer`): tự động chọn thiết bị (`CUDA` → `ONNX-CPU` không cần cài PyTorch → `PyTorch-CPU`), hỗ trợ **Sliding Window + Mean Pooling** cho bài > `max_length`, trả về `ScoreResult` (4 điểm thang 0–10 + quy đổi điểm gốc ASAP). *(Đã pass unit test bằng model DeBERTa-v3 ONNX mini tạm; chép `models/deberta_aes_onnx/` thật sau `T3.5` là chạy ngay.)*
- [x] `T4.4` `[P0]` `[@Dev]` Viết `feedback.py` (`FeedbackEngine`): tích hợp `google-genai` (`gemini-2.5-flash`) với *Score-grounded Prompting* + JSON Schema cố định, đọc `GEMINI_API_KEY` từ `.env`, cấu hình timeout cứng 15 giây (`attempts=1`). *(Đã pass unit test mock API/lỗi; sẽ chạy live khi có `GEMINI_API_KEY` thật trong `.env`.)*
- [x] `T4.5` `[P0]` `[@Dev]` Cài đặt cơ chế **Local Fallback** trong `feedback.py`: tự động sinh nhận xét theo 4 khung mức điểm (`0–4.0`, `4.1–6.5`, `6.6–8.0`, `8.1–10.0`) + thống kê ngôn ngữ khi máy offline, tắt LLM, chưa nhập API key hoặc gặp lỗi 429/timeout/JSON hỏng.
- [x] `T4.6` `[P0]` `[@Dev]` Viết `db.py`: cài đặt `create_database()`, `save_result()`, `load_all_results()`, `update_feedback()`, `delete_result()` và `export_clean_csv()` (14 cột sạch chuẩn `utf-8-sig` + `QUOTE_ALL`, an toàn đa luồng `RLock`, ghi nguyên tử, bắt ngoại lệ `PermissionError` khi Excel đang mở file).
- [x] `T4.7` `[P1]` `[@Dev]` Viết script test nhanh CLI (`test_pipeline.py`) và bộ kiểm thử `test_m4_modules.py` kiểm chứng chuỗi `file_parser → scorer → feedback → db` ở cả 2 chế độ **Offline (Fallback)** và **Online (Gemini / mock khi chưa có key)**.

---

### M5: Xây dựng Ứng dụng Desktop `ttkbootstrap` (`main.py`) *(7 / 7 ✅ · Nhánh `dev`)*
- [x] `T5.1` `[P0]` `[@Dev]` Dựng khung cửa sổ chính `main.py` (`ttkbootstrap`, chủ đề `flatly`, kích thước `1150×720`, 4 Tab `ttk.Notebook`, thanh trạng thái dưới đáy) và nạp mô hình DeBERTa-v3 trên luồng nền lúc khởi động *(đồng bộ UI qua `queue.SimpleQueue` + `root.after(20, ...)`, khởi tạo lười `matplotlib`, xử lý an toàn khi chưa có trọng số)*.
- [x] `T5.2` `[P0]` `[@Dev]` Hoàn thiện **Tab 1 — Chấm bài đơn lẻ**: chọn 8 đề ASAP (kèm nút *Xem đề*) / nhập đề tự do, nhập văn bản trực tiếp (đếm từ/câu/TTR live) hoặc chọn 1 file (`.txt`/`.docx`/`.pdf`), công tắc Gemini, hiển thị 4 điểm + quy đổi ASAP + nhận xét + gợi ý sửa, kèm nút *Lưu lại kết quả vào CSV* khi gặp `PermissionError`.
- [x] `T5.3` `[P1]` `[@Dev]` Tích hợp biểu đồ điểm 3 tiêu chí (`TraitScoreChart`, `matplotlib` nhúng bằng `FigureCanvasTkAgg`, nhãn điểm căn thẳng cột phải tránh vạch `Tổng` cắt ngang) vào khung kết quả Tab 1 và cửa sổ chi tiết.
- [x] `T5.4` `[P0]` `[@Dev]` Hoàn thiện **Tab 2 — Chấm hàng loạt**: chọn nhiều tệp (`askopenfilenames`) hoặc cả thư mục (`askdirectory`), chạy trên `threading.Thread(daemon=True)` + `SimpleQueue`/`after()`, hiển thị `Progressbar`, nút Dừng, bảng `Treeview`, mặc định tắt Gemini (giãn cách `2.5s`/bài khi bật), bỏ qua file lỗi (nhấp đúp xem chi tiết lỗi), thống kê lô & nút Xuất CSV lô 14 cột.
- [x] `T5.5` `[P0]` `[@Dev]` Hoàn thiện **Cửa sổ chi tiết (`DetailWindow` / `Toplevel`)**: mở khi nhấp đúp một dòng ở Tab 2 hoặc Tab 3; xem toàn văn bài luận, 4 điểm, biểu đồ, bảng gợi ý sửa lỗi (kèm khung xem đầy đủ dòng chọn) và nút *"✨ Tạo / Cập nhật giải thích Gemini"* lưu thẳng lại vào `ketqua_chamdiem.csv` và đồng bộ bảng.
- [x] `T5.6` `[P0]` `[@Dev]` Hoàn thiện **Tab 3 — Lịch sử & Xuất CSV**: tải dữ liệu `ketqua_chamdiem.csv` vào `Treeview`, tìm kiếm theo tên bài/mã/lô, lọc theo đề bài, thống kê nhanh, xóa bản ghi (có xác nhận) và nút **"💾 Xuất CSV báo cáo"** (`asksaveasfilename`, 14 cột sạch `utf-8-sig`).
- [x] `T5.7` `[P1]` `[@Dev]` Hoàn thiện **Tab 4 — Cài đặt & Hệ thống**: hiển thị/chọn thư mục trọng số, kiểm tra tệp mô hình & thiết bị, nút *Nạp lại mô hình*, nhập/ẩn-hiện/lưu `GEMINI_API_KEY` & cấu hình vào `.env`, nút *"Kiểm tra kết nối Gemini"* và nút mở thư mục dự án / CSV.

---

### M6: Dữ liệu Demo, Kiểm thử Nghiệm thu, Đánh giá & Báo cáo TTNT *(0 / 6 · `data` & `main`)*
- [ ] `T6.1` `[P0]` `[@Data]` ***(Làm sớm ở Đợt 1)*** Chuẩn bị bộ dữ liệu demo & test mẫu trong `demo_samples/`: 10–15 bài luận tiếng Anh đa dạng chất lượng (yếu / TB / khá / giỏi) dưới đủ 3 định dạng `.txt`, `.docx`, `.pdf` + **1 file PDF ảnh quét** + **1 file rỗng** + **1 file sai định dạng** (kèm bảng ghi chú mức điểm/đề bài tương ứng).
- [ ] `T6.2` `[P0]` `[@Data]` Thực hiện đầy đủ **Checklist Kiểm thử Nghiệm thu (Mục 3 bên dưới: QA-01 → QA-08)** trực tiếp trên ứng dụng hoàn chỉnh; ghi rõ lỗi/ảnh chụp màn hình nếu fail để `[@Dev]` sửa.
- [ ] `T6.3` `[P1]` `[@Data]` Đánh giá định tính chất lượng nhận xét của Gemini trên 30–50 bài luận mẫu (chấm tay độ khớp giữa nhận xét và 4 điểm DeBERTa-v3, kiểm tra tỷ lệ trích dẫn đúng câu gốc không bịa lỗi) → xuất bảng thống kê Excel/CSV cho báo cáo.
- [ ] `T6.4` `[P0]` `[@Data]` Hoàn thiện `README.md` hướng dẫn cài đặt từng bước cho người dùng mới (`pip install -r requirements.txt`, cách tải/nạp dữ liệu `dataset/raw/`, chép trọng số vào `models/`, cấu hình `.env`, chạy `python main.py`).
- [ ] `T6.5` `[P0]` `[@Both]` Viết báo cáo đồ án môn TTNT: `[@Dev]` viết phần kiến trúc hệ thống, mô hình DeBERTa-v3/ONNX, thuật toán & hàm mất mát; `[@Data]` tổng hợp phần dữ liệu ASAP/ASAP++, biểu đồ EDA (`fig01`–`fig08`), bảng so sánh QWK/RMSE, phân tích lỗi (`T3.4`), đánh giá Gemini (`T6.3`) và ảnh chụp giao diện thực tế.
- [ ] `T6.6` `[P0]` `[@Both]` Thiết kế slide thuyết trình và diễn tập chạy demo trực tiếp từ PyCharm trên máy cá nhân.

---

## 3. Checklist Kiểm thử Nghiệm thu trước khi Demo (QA Gate)

> *Phụ trách chạy test:* **`[@Data]`** · *Phụ trách sửa lỗi nếu không đạt:* **`[@Dev]`**

- [ ] **QA-01 (Khởi động):** Chạy `python main.py` trong PyCharm/terminal — cửa sổ mở trong < 1 giây, thanh trạng thái tự chuyển từ *"Đang nạp AI"* sang *"Sẵn sàng"*.
- [ ] **QA-02 (Chấm đơn lẻ — Text + Đề ASAP):** Dán bài luận Set 1 → trả đủ 4 điểm (0–10) + điểm gốc quy đổi (`x/12`) + biểu đồ + nhận xét Gemini hợp lý.
- [ ] **QA-03 (Chấm đơn lẻ — Đề tự do + File `.docx`/`.pdf`):** Mở 1 file `.docx` và 1 file `.pdf` với đề tự do → trích xuất đúng văn bản và chấm bình thường (`Diem_ASAP_Goc = "-"`).
- [ ] **QA-04 (Chấm hàng loạt hỗn hợp):** Chọn lô 15 file từ `demo_samples/` gồm `.txt`, `.docx`, `.pdf` kèm 1 file PDF ảnh quét & 1 file rỗng → thanh tiến độ chạy mượt không đơ cửa sổ, 2 file lỗi được báo rõ nguyên nhân, 13 file hợp lệ chấm thành công.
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
| **Proposed: `deberta-v3-base` Multi-Task** | **5-Fold CV** | _chưa chạy_ | — | — | — | — | — | `[@Data]` chạy `T3.2` trên Colab/Kaggle GPU |
| Proposed: `deberta-v3-base` (ONNX INT8) | 5-Fold / Test | _chưa chạy_ | — | — | — | — | — | `[@Dev]` xuất `T3.5` · `[@Data]` đo CPU `T3.6` |
| Proposed: `deberta-v3-base` Multi-Task | Cross-prompt LOPO | _chưa chạy_ | — | — | — | — | — | `[@Data]` chạy `T3.3` (8-prompt mean) |

### 4.2. Nhật ký làm việc

| Ngày | Người làm | Giai đoạn / Task đã làm | Kết quả đạt được | Vấn đề / Việc cần làm tiếp theo |
| :---: | :---: | :--- | :--- | :--- |
| 2026-12-14 | `[@Dev]` | `T0.1` – `T0.3`, `T1.1`, `T1.3` | Hoàn thành `SYSTEM_SPECIFICATION.md` (v2.0 Desktop Python), `roadmap.md`, `taskboard.md`, `agents.md`, `session_log.md`, khung thư mục dự án và `prompts_asap.json` (8 bộ đề ASAP). | Thực hiện `T1.2`: tải dữ liệu Kaggle ASAP + ASAP++ vào `dataset/raw/`, sau đó làm `T1.4` – `T1.7` (hoặc song song M4). |
| 2026-12-14 | `[@Dev]` | `T1.2` | Tải `training_set_rel3.tsv` (12.978 bài, 8 sets, 15.58 MB) vào `dataset/raw/` và 6 tệp chính thức ASAP++ (`Prompt-1.csv`–`Prompt-6.csv`) vào `dataset/raw/asap_pp_traits/`; xác thực khớp 10.685/10.686 `essay_id` (Sets 1–6) và đủ trait gốc Sets 7–8. | Tiếp tục `T1.4` – `T1.7`: viết & chạy `training/01_eda_and_prepare_data.ipynb`. |
| 2026-12-14 | `[@Dev]` | `T1.4` | Viết và thực thi thành công `training/01_eda_and_prepare_data.ipynb` (10/10 cell, 0 lỗi/cảnh báo) trên toàn bộ 12.978 bài ASAP + ASAP++; xuất 5 biểu đồ EDA 300 DPI (`fig01`–`fig05`) và 2 bảng CSV tổng hợp tại `docs/figures/eda/`. | Triển khai tiếp `T1.5` – `T1.7`. |
| 2026-12-14 | `[@Dev]` | `T1.5` | Ghép 12.978 bài ASAP + ASAP++ (Sets 1–6) & trait gốc (Sets 7–8), ánh xạ 4 mục tiêu `y_*` chuẩn hóa Min-Max $[0, 1]$, sinh 4 trọng số `w_*`, pass 6/6 nhóm assertion, lưu `docs/figures/eda/fig06_normalized_targets_by_set.png`. | Thực hiện `T1.6` và `T1.7`. |
| 2026-12-14 | `[@Dev]` | `T1.6` | Viết module `training/text_preprocessing.py` xử lý 100% 14 nhóm thẻ ẩn danh (`64.166 → 0`) + khôi phục 15.000+ byte `cp1252`/mojibake dấu nháy mà vẫn giữ nguyên lỗi chính tả/stopwords/dấu câu; chạy Phần 7 trong notebook (15/15 cell pass). | Hoàn tất `T1.7`. |
| 2026-12-14 | `[@Dev]` | `T1.7` (**Đóng cổng M1**) | Chia cố định 5-Fold Stratified CV (`2.596/2.596/2.596/2.595/2.595`, lệch TB `< 0.01` ở mọi Set, zero leakage) và 8 tập LOPO; xuất `dataset/processed/asap_prepared.csv` (`12.978 × 26`), `folds.csv`, `lopo_splits.json` và `fig07`. **Hoàn tất Milestone M1 (`7/7`)**. | Chuyển sang **M2** (`T2.1`–`T2.5`). |
| 2026-12-16 | `[@Dev]` | `T2.1` | Hoàn thiện `training/losses_and_metrics.py`: quy đổi thang điểm ASAP, 5 độ đo thuần NumPy (`QWK`, `RMSE`, `MAE`, `Pearson r`, `Spearman rho`), `evaluate_predictions()` và `WeightedMaskedMultiTaskLoss(nn.Module)` (kèm bản NumPy tham chiếu). | Thực hiện `T2.2`. |
| 2026-12-16 | `[@Dev]` | `T2.2` | Viết và chạy `training/test_losses_and_metrics.py` (`25` ca unit test, đối chiếu `< 1e-12` với `cohen_kappa_score`, `pearsonr`, `spearmanr`, đạo hàm số = `0.0` tại ô bị che `w = 0`). | Chuyển sang `T2.3`. |
| 2026-12-16 | `[@Dev]` | `T2.3` | Viết và chạy **Baseline 1** trong `training/02_train_baselines.py` (5-Fold CV): **Ridge** đạt Mean QWK `0.7511` (`RMSE10=1.3061`, `3-Trait r=0.7783`), **LightGBM** đạt Mean QWK `0.7602` (`RMSE10=1.2990`, `3-Trait r=0.7697`). | Chuyển sang `T2.4` và `T2.5`. |
| 2026-12-17 | `[@Dev]` | `T2.4`, `T2.5` (**Đóng cổng M2**) | Cài `torch 2.11.0+cu128` + `transformers 5.27.1`, xác nhận **25/25 unit test** pass (kể cả autograd PyTorch). Huấn luyện đủ **5-Fold CV** **Baseline 2 (`bert-base-uncased`)** trên RTX 3050: **Mean QWK = `0.7772`** (`0.7770±0.0051`), **RMSE10 = `1.2618`**, **3-Trait TB `r=0.8053`**. Xuất `fig08_m2_baselines_comparison.png`. **Hoàn tất Milestone M2 (`5/5`)**. | Chuyển sang **M3** & **M4**. |
| 2026-12-17 | `[@Both]` | Phân công lại Taskboard & Nhánh Git | Bổ sung thành viên 2 **`[@Data]`** phụ trách nạp dữ liệu, vận hành train Colab/Kaggle, `demo_samples/`, QA & đánh giá; **`[@Dev]`** làm chủ nhánh `main` và tập trung 100% viết code (`16` task code, `8` task dữ liệu/QA, `2` task phối hợp). Thiết lập nhánh song song `dev` và `data` chống xung đột. | Đợt 1: `[@Dev]` viết `T3.1` trên `dev`; `[@Data]` tạo `demo_samples/` (`T6.1`) trên `data` & upload `asap_prepared.csv` lên Drive. |
| 2026-12-17 | `[@Dev]` | `T3.1` ✅ & code `T3.5` *(nhánh `dev`)* | Hoàn thiện `training/03_train_deberta_v3.py` (CV + LOPO + Error Analysis Top-20 + Sliding Window + `fp16/bf16` + resume nguyên tử + bundle `safetensors`), `training/export_onnx.py` (ONNX FP32 → INT8 + `head_weights.npz` + kiểm chứng QWK + `--benchmark-only`), notebook 1-click `training/colab_train_deberta_v3.ipynb` cho `[@Data]` và `training/test_m3_pipeline.py` (pass 100%, `ΔQWK=0.00000`, `max diff FP32=0.000000`, pass `fp16`/`bf16`). | Merge PR `dev → main` để `[@Data]` chạy `T3.2`–`T3.4` trên Colab/Kaggle GPU; `[@Dev]` chuyển sang code song song **M4** (`T4.1`–`T4.7`) trên nhánh `dev`. |
| 2026-12-17 | `[@Dev]` | `T4.1` – `T4.7` (**Đóng cổng M4** · *nhánh `dev`*) | Hoàn thiện toàn bộ 4 module lõi cục bộ (`file_parser.py`, `scorer.py`, `feedback.py`, `db.py`), CLI `test_pipeline.py` và bộ `test_m4_modules.py` (**18/18 PASS**, `67.3s`); `test_pipeline.py --tiny-model --mode both` pass (`exit 0`). Xác nhận `ONNX-CPU` chạy độc lập không cần cài `torch`, Sliding Window khớp M3 `< 1e-4`, `PermissionError` & đa luồng CSV an toàn. | `[@Dev]` kiểm tra diff & commit/push nhánh `dev`; chuyển sang **M5** (`main.py` 4 Tab) song song trong khi chờ `[@Data]` xong `T3.2`–`T3.4` và `T6.1`. |
| 2026-12-17 | `[@Dev]` | `T5.1` – `T5.7` (**Đóng cổng M5** · *nhánh `dev`*) | Hoàn thiện ứng dụng Desktop `main.py` (`ttkbootstrap` `flatly`, `1150×720`, 4 Tab + `DetailWindow` `Toplevel` + biểu đồ `TraitScoreChart` nhúng `FigureCanvasTkAgg`, đồng bộ đa luồng qua `queue.SimpleQueue` + `after(20, ...)`, khởi tạo lười `matplotlib`) và bộ `test_m5_gui.py` (**7/7 PASS**, `13.97s`). Xác thực trực quan biểu đồ ở 3 dải điểm (thấp/TB/10.0) sạch, không chồng chữ. | `[@Dev]` kiểm tra & commit/push `dev`, mở PR merge `main` cho `[@Data]`; phần `[@Dev]` chỉ còn **`T3.5`** (chạy `export_onnx.py` sau khi `[@Data]` hoàn tất `T3.2`). |
| _YYYY-MM-DD_ | — | — | — | — |
