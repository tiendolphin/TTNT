# Bảng Theo dõi Tiến độ & Phân công (Taskboard)

> **Dự án:** Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring - AES)  
> **Quy mô nhóm:** 2 thành viên ẩn danh theo vai trò (**`[@Dev]`** Thành viên 1 — Chủ nhánh `main` & Lập trình | **`[@Data]`** Thành viên 2 — Nạp dữ liệu, Vận hành train & QA)  
> **Tài liệu liên quan:** [Đặc tả hệ thống (`SYSTEM_SPECIFICATION.md`)](./SYSTEM_SPECIFICATION.md) | [Lộ trình tổng thể (`roadmap.md`)](./roadmap.md) | [Quy tắc Agent (`agents.md`)](./agents.md) | [Nhật ký phiên (`session_log.md`)](./session_log.md)  
> **Cập nhật lần cuối:** 2026-12-26

---

## 1. Bảng Tổng quan Tiến độ & Phân công (Dashboard)

### 1.1. Tiến độ theo Milestone

> Đánh dấu `[x]` vào các mục bên dưới và cập nhật số lượng hoàn thành tại bảng này để theo dõi tiến độ tổng thể.

| Giai đoạn | Tên Milestone | Hoàn thành | Trạng thái | Phụ trách chính (còn lại) | Cổng kiểm duyệt (Gate) |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **M0** | Khởi tạo dự án & Tài liệu đặc tả | `3 / 3` | ✅ Hoàn tất | — *(đã xong)* | Có `SYSTEM_SPECIFICATION.md`, `roadmap.md`, `taskboard.md`, `agents.md`, `session_log.md` |
| **M1** | Dữ liệu ASAP + ASAP++ & EDA | `7 / 7` | ✅ Hoàn tất | — *(đã xong)* | Bộ dữ liệu chuẩn hóa 4 mục tiêu + chia 5-fold & LOPO |
| **M2** | Huấn luyện 2 Mô hình Baseline | `5 / 5` | ✅ Hoàn tất | — *(đã xong)* | Có bảng QWK/RMSE của TF-IDF/LightGBM & BERT-base |
| **M3** | Huấn luyện `DeBERTa-v3` & Xuất ONNX | `6 / 6` | ✅ Hoàn tất | — *(đã xong)* | Mean QWK ≥ 0.78 ✅ (`0.7962`), LOPO 8/8 ✅ (`0.5382`), ONNX INT8 CPU ≤ 3.5s ✅ (`0.855s`) |
| **M4** | Lập trình các Module Lõi Cục bộ | `7 / 7` | ✅ Hoàn tất | — *(đã xong)* | `file_parser`, `scorer`, `feedback`, `db` chạy pass unit test |
| **M5** | Giao diện Desktop `ttkbootstrap` (`main.py`) | `7 / 7` | ✅ Hoàn tất | — *(đã xong)* | Chạy `python main.py` mượt đủ 4 Tab + Xuất CSV |
| **M6** | Kiểm thử thực tế, QA Demo & Báo cáo TTNT | `6 / 6` | ✅ Hoàn tất | — *(đã xong)* | Pass 8/8 QA Live ✅, T6.3 Live Gemini `98.6%` trích dẫn chuẩn ✅, Báo cáo `.md`/`.docx` & 14 Slide ✅ |
| **TỔNG** | **Toàn dự án** | **`41 / 41`** | **✅ Hoàn tất (100%)** | **`0` task còn lại** | — |

### 1.2. Phân vai & Quyền sở hữu tệp (Tránh xung đột Git 100%)

| Nhãn | Vai trò | Nhánh GitHub riêng | Thư mục / Tệp được phép sửa | Đã xong | Còn lại |
| :---: | :--- | :---: | :--- | :---: | :---: |
| **`[@Dev]`** | **Thành viên 1 — Chủ nhánh `main` & Lập trình:** viết code mô hình `DeBERTa-v3`, script xuất ONNX, toàn bộ module lõi Python, giao diện Desktop `main.py`, review/merge PR vào `main` và sửa lỗi kỹ thuật. | `dev` *(và quyền merge `main`)* | `*.py`, `training/*.py`, `training/*.ipynb`, `requirements.txt`, `training/requirements-train.txt`, `prompts_asap.json`, `docs/taskboard.md` | `31` | **`0`** |
| **`[@Data]`** | **Thành viên 2 — Nạp dữ liệu, Vận hành train & QA:** quản lý/nạp `dataset/` lên Google Drive/Colab/Kaggle, chạy huấn luyện `DeBERTa-v3` & LOPO, sao lưu & tải trọng số `models/`, tạo bộ mẫu `demo_samples/`, phân tích lỗi, chấm định tính Gemini, test QA & viết `README.md`. | `data` *(tạo PR vào `main`)* | `demo_samples/**`, `training/results/**` *(CSV/JSON từ Colab/Kaggle)*, `docs/reports/**` *(bảng phân tích lỗi / QA / đánh giá Gemini)*, `README.md` | `8` | **`0`** |
| **`[@Both]`** | **Cả 2 thành viên:** phối hợp viết báo cáo đồ án, làm slide thuyết trình và diễn tập demo. | `dev` + `data` → `main` | Ghép nội dung báo cáo & slide qua Google Docs / Drive | `2` | **`0`** |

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

### M3: Huấn luyện `DeBERTa-v3-base` Multi-Task & Xuất ONNX *(6 / 6 — ✅ Hoàn tất)*
- [x] `T3.1` `[P0]` `[@Dev]` Viết `training/03_train_deberta_v3.py`: kiến trúc `microsoft/deberta-v3-base` + Attention-masked Mean Pooling + Multi-Task Regression Head (4 đầu ra Sigmoid), hỗ trợ `max_length = 768`, Mixed Precision `fp16`/`bf16`, Gradient Accumulation, Sliding Window căn lề phải `768/384`, `--freeze-word-embeddings`, `AdamW(fused=True)`, `--mode cv`/`lopo`/`error-analysis`, tự động `--resume` nguyên tử từng fold/epoch và kèm notebook 1-click `training/colab_train_deberta_v3.ipynb`.
- [x] `T3.2` `[P0]` `[@Data]` Huấn luyện đủ **5-Fold Stratified CV** `DeBERTa-v3-base` Multi-Task (`max_length=768`, `bf16`, Sliding Window `768/384`) trên RTX 3050 cục bộ: **OOF Mean QWK = `0.7962`** (`0.7959 ± 0.0056`, vượt toàn bộ 3 Baseline trên 8/8 bộ đề; `F0=0.7855, F1=0.7964, F2=0.8003, F3=0.7962, F4=0.8012`), **RMSE10 = `1.2261`**, **3-Trait TB `r=0.8211`**; lưu `deberta_cv_metrics.json`, `deberta_cv_oof.csv` và `checkpoints/best_overall/` (Fold 4).
- [x] `T3.3` `[P1]` `[@Data]` Hoàn tất đánh giá **Cross-Prompt LOPO** (8 tập giữ lại từng bộ đề chưa thấy, đủ `12.978` bài) bằng `--mode lopo`: **Mean QWK = `0.5382`** (`0.5382 ± 0.1157`), **RMSE10 = `1.8972`**, **MAE10 = `1.5555`**, **Overall `r=0.6517`** (**Within-Prompt TB Overall `r=0.7692`**, **3-Trait TB `r=0.7333`**); lưu `deberta_lopo_metrics.json`, `deberta_lopo_oof.csv`, bảng tổng hợp CSV và 2 biểu đồ 300 DPI (`fig09`, `fig10`).
- [x] `T3.4` `[P1]` `[@Data]` Hoàn tất phân tích lỗi (*Error Analysis*) trên Top-20 bài sai số lớn nhất từ `deberta_cv_oof.csv` (và khảo sát bổ sung nhóm Persuasive/Narrative): phân loại 5 nhóm nguyên nhân gốc rễ (`40%` nhiễu nhãn Kaggle ASAP, `30%` thang 0–3 thô/chấm gắt, `15%` bài ngắn đúng ý, `10%` lạc hướng nội dung nguồn, `5%` thiên lệch độ dài) → lưu [t3_4_error_analysis.csv](./reports/t3_4_error_analysis.csv) và [t3_4_error_analysis_summary.md](./reports/t3_4_error_analysis_summary.md).
- [x] `T3.5` `[P0]` `[@Dev]` Xuất checkpoint tốt nhất (Fold 4) sang ONNX **Weight-Only INT8 + FP16 Embeddings** (`models/deberta_aes_onnx/model_quantized.onnx`, `702.95 MB → 328.84 MB`, giảm `53.2%`, miễn nhiễm activation outlier DeBERTa-v3 `act_max=221`); đối chiếu toàn bộ 2.595 bài Fold 4 đạt **ONNX INT8 QWK = `0.8011` vs PyTorch FP32 `0.7998`** (**`ΔQWK = -0.00130`**, vượt xa ngưỡng `< 0.005` ✅).
- [x] `T3.6` `[P0]` `[@Data]` Kiểm tra đủ 8 tệp trong `models/deberta_aes_onnx/`, đo tốc độ suy luận CPU + RAM trong tiến trình độc lập (`--benchmark-only`): **TB `0.855s/bài`** (`256=0.299s, 384=0.545s, 512=0.828s, 768=1.749s` — đạt mục tiêu `≤ 3.5s` ✅), **RAM đỉnh `1.03 GB`** (`≤ 1.5 GB` ✅), và xác thực `test_pipeline.py` + `EssayScorer` thật (Set 8 >800 từ dự đoán chính xác `40/60`).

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

### M6: Dữ liệu Demo, Kiểm thử Nghiệm thu, Đánh giá & Báo cáo TTNT *(6 / 6 — ✅ Hoàn tất)*
- [x] `T6.1` `[P0]` `[@Data]` Hoàn thiện bộ 15 tệp mẫu trong [demo_samples/](../demo_samples/README.md): 10 bài ASAP Fold 4 held-out (Sets 1–8, gồm bài dài 848 từ kích hoạt Sliding Window) + 2 bài Đề tự do dưới đủ 3 định dạng `.txt`/`.docx`/`.pdf` + 3 tệp ngoại lệ (`13_scanned_image_only.pdf` `40 KB`, `14_empty_sample.txt` `0 byte`, `15_unsupported_format.png`), kèm [demo_manifest.csv](../demo_samples/demo_manifest.csv) đối chiếu điểm thật `DeBERTa-v3` ONNX.
- [x] `T6.2` `[P0]` `[@Data]` Thực hiện đầy đủ kiểm thử nghiệm thu **QA-01 → QA-08** trực tiếp trên `main.py` + `models/deberta_aes_onnx/` + Live `gemini-3.5-flash-lite` + 15 tệp `demo_samples/` (**8/8 PASS**, phát hiện & sửa lỗi hẹp cột Tab 3 trên Windows DPI), lưu 5 ảnh giao diện thật tại `docs/figures/gui/` và biên bản [t6_2_qa_checklist_results.md](./reports/t6_2_qa_checklist_results.md).
- [x] `T6.3` `[P1]` `[@Data]` Hoàn tất đánh giá live nhận xét **Gemini AI (`gemini-3.5-flash-lite`)** trên **40 bài luận Fold 4 phân tầng** (`5` bài/Set × `8` Sets) bằng [eval_feedback_t63.py](../training/eval_feedback_t63.py): **`39/40` (`97.5%`) Live Gemini + `1/40` tự cứu bằng Local Fallback**, **`98.6%` (`145/147` gợi ý) trích dẫn nguyên văn chính xác không bịa lỗi**, **`40/40` (`100%`) hợp lệ JSON Schema 4 mục**, **`37/40` (`92.5%`) khớp sắc thái khung điểm** (`3.18s/bài`); xuất [t6_3_gemini_qualitative_eval.csv](./reports/t6_3_gemini_qualitative_eval.csv) & [t6_3_feedback_eval_summary.md](./reports/t6_3_feedback_eval_summary.md).
- [x] `T6.4` `[P0]` `[@Data]` Hoàn thiện [README.md](../README.md) và cập nhật [models/README.md](../models/README.md) hướng dẫn cài đặt từng bước trên Windows/PyCharm, đặt 6 tệp trọng số `deberta_aes_onnx/`, cấu hình `.env`, tái lập huấn luyện M1–M3, chạy 52 unit tests & xử lý sự cố thường gặp.
- [x] `T6.5` `[P0]` `[@Both]` Hoàn thiện đầy đủ **Báo cáo Đồ án môn TTNT** gồm bản Markdown [BAO_CAO_DO_AN_TTNT.md](./reports/BAO_CAO_DO_AN_TTNT.md) và bản Microsoft Word [BAO_CAO_DO_AN_TTNT.docx](./reports/BAO_CAO_DO_AN_TTNT.docx) (`2.51 MB`, nhúng đủ 12 biểu đồ EDA/M2/M3 & ảnh chụp giao diện thực tế, trang bìa, bảng kết quả QWK/LOPO/ONNX/Error Analysis & tài liệu tham khảo).
- [x] `T6.6` `[P0]` `[@Both]` Hoàn thiện **14 slide bảo vệ** 16:9 trình chiếu/xuất PDF trực tiếp tại [SLIDE_BAO_VE_TTNT.html](./reports/SLIDE_BAO_VE_TTNT.html) cùng lời thuyết trình, kịch bản diễn tập demo PyCharm `0:00 → 5:00` và ngân hàng 10 câu hỏi phản biện tại [SLIDE_THUYET_TRINH_VA_KICH_BAN_DEMO.md](./reports/SLIDE_THUYET_TRINH_VA_KICH_BAN_DEMO.md).

---

## 3. Checklist Kiểm thử Nghiệm thu trước khi Demo (QA Gate)

> *Phụ trách chạy test:* **`[@Data]`** · *Phụ trách sửa lỗi nếu không đạt:* **`[@Dev]`** · *Biên bản chi tiết:* [t6_2_qa_checklist_results.md](./reports/t6_2_qa_checklist_results.md)

- [x] **QA-01 (Khởi động):** Chạy `python main.py` trong PyCharm/terminal — cửa sổ mở trong **`0.727s`** (`< 1s`), không nạp `torch`, thanh trạng thái tự chuyển từ *"Đang nạp AI"* sang *"✅ Sẵn sàng (ONNX-CPU)"* sau `6.55s`.
- [x] **QA-02 (Chấm đơn lẻ — Text + Đề ASAP):** Kiểm chứng thực tế cả `02_set1_good_computers.txt` (`9.3/10`, `11/12`, biểu đồ 6 thanh) lẫn **Live Gemini AI (`gemini-3.5-flash-lite`)** trên `01_set1_weak_computers.txt` (`3.3/10`, `5/12`, trả về 5/5 gợi ý sửa trích dẫn nguyên văn chính xác).
- [x] **QA-03 (Chấm đơn lẻ — Đề tự do + File `.docx`/`.pdf`):** Mở `11_free_prompt_ai_education_strong.docx` (`8.4/10`, `398 ms`) và `12_free_prompt_social_media_weak.pdf` (`4.8/10`, `221 ms`) với đề tự do → trích xuất đúng văn bản, `Diem_ASAP_Goc = "-"`.
- [x] **QA-04 (Chấm hàng loạt hỗn hợp):** Chọn lô 15 tệp từ `demo_samples/` (`.txt`, `.docx`, `.pdf` + PDF scan + file rỗng + PNG) → chạy nền mượt trong **`9.88s`**, `12` bài hợp lệ thành công, `3` tệp lỗi báo rõ nguyên nhân tiếng Việt không làm ngắt lô.
- [x] **QA-05 (Chế độ Offline / Không API Key):** Không có `GEMINI_API_KEY` → chấm chuẩn `15/15` bài bằng `DeBERTa-v3` ONNX cục bộ và hiển thị `Local Fallback`, 0 crash.
- [x] **QA-06 (Tạo giải thích bổ sung):** Mở `DetailWindow` cho bài chấm offline `02_set1_good_computers.txt` → bấm *"✨ Tạo / Cập nhật giải thích Gemini"* gọi live `gemini-3.5-flash-lite` thành công (chuyển badge `Gemini AI`, sinh 3 gợi ý sửa trích dẫn chuẩn như `cootraptions → contraptions`), lưu thẳng lại vào `ketqua_chamdiem.csv`.
- [x] **QA-07 (Excel & Tiếng Việt):** Bấm **"💾 Xuất CSV báo cáo"** → xác nhận BOM `EF BB BF` (`utf-8-sig`), `QUOTE_ALL`, đúng 14 cột sạch, giữ nguyên tiếng Việt có dấu không lệch cột; đã sửa độ rộng cột Tab 3 cho Windows DPI.
- [x] **QA-08 (Khóa file Excel):** Mô phỏng khóa `PermissionError` trên `ketqua_chamdiem.csv` → hiện cảnh báo thân thiện `"Chưa lưu được kết quả"`, giữ nguyên điểm trên màn hình và nút *"💾 Lưu lại kết quả vào CSV"* lưu lại thành công sau khi mở khóa.

---

## 4. Nhật ký Thực nghiệm AI & Tiến độ (Progress & Experiment Log)

### 4.1. Bảng ghi nhận kết quả thực nghiệm mô hình (Điền ở M2 & M3)

| Phiên bản / Mô hình | Kịch bản đánh giá | Mean QWK (Overall) | RMSE (0–10) | MAE (0–10) | Pearson $r$ (Grammar) | Pearson $r$ (Vocab) | Pearson $r$ (Coherence) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline 1: TF-IDF + Linguistic + Ridge | 5-Fold CV | `0.7511` (`0.7508±0.0054`) | `1.3061` | `0.9781` | `0.7665` | `0.7600` | `0.8084` | 45k sparse, 39.7s CPU; 3-Trait TB `r=0.7783` |
| Baseline 1: TF-IDF + Linguistic + LightGBM | 5-Fold CV | `0.7602` (`0.7598±0.0049`) | `1.2990` | `0.9635` | `0.7566` | `0.7536` | `0.7988` | 192 dense SVD+Ling, 27.1s CPU; 3-Trait TB `r=0.7697` |
| Baseline 2: `bert-base-uncased` Multi-Task | 5-Fold CV | `0.7772` (`0.7770±0.0051`) | `1.2618` | `0.9492` | `0.8004` | `0.7906` | `0.8248` | `max_len=512`, FP16 RTX 3050; 3-Trait TB `r=0.8053` |
| **Proposed: `deberta-v3-base` Multi-Task** | **5-Fold CV** | **`0.7962`** (`0.7959±0.0056`) | **`1.2261`** | **`0.9222`** | **`0.8159`** | **`0.8080`** | **`0.8395`** | `max_len=768` + SW `768/384`, `bf16` RTX 3050; vượt 8/8 sets; 3-Trait TB `r=0.8211` |
| Proposed: `deberta-v3-base` (ONNX INT8) | Fold 4 Val (2.595 bài) | **`0.8011`** (`Δ=-0.0013`) | **`1.2039`** | **`0.9017`** | **`0.8259`** | **`0.8185`** | **`0.8486`** | Weight-Only INT8 + FP16 Embed (`328.8 MB`); CPU **`0.855s/bài`**, RAM **`1.03 GB`** |
| Proposed: `deberta-v3-base` Multi-Task | Cross-prompt LOPO (8 sets) | `0.5382` (`0.5382±0.1157`) | `1.8972` | `1.5555` | `0.4558` | `0.5103` | `0.4861` | Pooled 3-Trait TB `r=0.4841`; Within-Prompt TB Overall `r=0.7692`, 3-Trait `r=0.7333` (`S1=0.647, S2=0.479, S3=0.561, S4=0.644, S5=0.531, S6=0.649, S7=0.515, S8=0.279`) |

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
| 2026-12-25 | `[@Dev]` | `T3.2`, `T3.4`, `T3.5`, `T3.6` *(M3: `5/6`)* | Hoàn tất 5-Fold CV `deberta-v3-base`: **OOF QWK = `0.7962`** (`0.7959±0.0056`, thắng 8/8 sets, `RMSE10=1.2261`, `3-Trait r=0.8211`, best Fold 4 `0.8012`); hoàn thiện phân tích lỗi Top-20 (`docs/reports/t3_4_error_analysis.{csv,md}`); xuất ONNX Weight-Only INT8 + FP16 Embed (`328.84 MB`, **ONNX QWK = `0.8011`, `Δ=-0.0013`** ✅); đo CPU **`0.855s/bài`**, RAM **`1.03 GB`** ✅; test thật `test_pipeline.py` & `EssayScorer` PASS. | Đã tạm dừng `T3.3` (LOPO) theo yêu cầu tại Set 1 Epoch 1/4 (có sẵn `_resume_deberta_lopo_set1.pt`). Khi sẵn sàng chạy nốt `T3.3` + vẽ biểu đồ `fig09`/`fig10` để đóng cổng M3 (`6/6`). |
| 2026-12-26 | `[@Dev]` | `T3.3` (**Đóng cổng M3**) & Biểu đồ M3 | Hoàn tất đủ **8/8 bộ đề Cross-Prompt LOPO** (`12.978` bài, 0 NaN): **Mean QWK = `0.5382`** (`±0.1157`), **RMSE10 = `1.8972`**, **Within-Prompt TB Overall `r=0.7692` & 3-Trait `r=0.7333`**. Viết `training/summarize_m3.py`, xuất 2 biểu đồ 300 DPI (`fig09_m3_all_models_comparison.png`, `fig10_m3_lopo_and_error_analysis.png`) và 2 bảng CSV tổng hợp. Chạy lại toàn bộ hồi quy **27/27 PASS** (`test_m3_pipeline` 2/2, `test_m4_modules` 18/18, `test_m5_gui` 7/7). **Hoàn tất Milestone M3 (`6/6`)**. | `[@Dev]` kiểm tra diff & push nhánh `dev`, mở PR merge `main`. Chuyển sang giai đoạn cuối **M6** (`T6.1`–`T6.6`: `demo_samples/`, QA-01→QA-08, đánh giá Gemini, `README.md`, báo cáo & slide). |
| 2026-12-26 | `[@Both]` | **M6 (`5/6`):** `T6.1`, `T6.2`, `T6.4`, `T6.5`, `T6.6` + hạ tầng `T6.3` | Tạo bộ **15 tệp mẫu `demo_samples/`** (`demo_manifest.csv` + `README.md`); chạy nghiệm thu thực tế **QA-01 → QA-08 (8/8 PASS)**, chụp 5 ảnh GUI thật (`docs/figures/gui/`) & sửa lỗi hẹp cột Tab 3 trên Windows DPI; đánh giá **40 bài Fold 4 (`eval_feedback_t63.py`)** đạt MAE `0.89` & `40/40 (100%)` `Local Fallback`; hoàn thiện `README.md`, **Báo cáo TTNT (`.md` + `.docx` `2.51 MB` đủ 12 hình)**, **14 Slide 16:9 (`SLIDE_BAO_VE_TTNT.html`)** & kịch bản demo PyCharm + 10 câu phản biện. Toàn bộ **52/52 unit tests PASS**, 49/49 liên kết hợp lệ. | Chỉ còn 1 bước phụ thuộc bên ngoài ở `T6.3`: nhập `GEMINI_API_KEY` vào `.env` rồi chạy `python training/eval_feedback_t63.py --mode gemini --delay 3.5` (~2.5 phút) để hoàn tất đánh giá live Gemini và tick chốt `41/41`. |
| 2026-12-26 | `[@Both]` | **`T6.3` Live Gemini (**Đóng cổng M6 & Toàn dự án `41/41` ✅**)** | Cấu hình `.env` cục bộ (`gitignored`), phát hiện `gemini-2.5-flash` ngừng cấp cho key mới nên nâng cấp mặc định sang **`gemini-3.5-flash-lite`** trong `feedback.py`, `main.py`, `.env.example`, `README.md`. Chạy live **40/40 bài Fold 4 (`T6.3`)**: **`39/40` (`97.5%`) Live Gemini + `1/40` tự cứu bằng Local Fallback**, **`98.6%` (`145/147`) trích dẫn nguyên văn chuẩn không bịa lỗi**, **`100%` JSON Schema**, `92.5%` khớp khung điểm (`3.18s/bài`). Xác thực live **QA-02 & QA-06**, cập nhật ảnh `gui_detail_window.png` & `gui_tab4_settings.png`, xuất lại `BAO_CAO_DO_AN_TTNT.docx` & đồng bộ 14 slide. **Hoàn tất 100% toàn dự án (`41 / 41`).** | Sẵn sàng push bản cập nhật `41/41`, merge PR vào `main`, gắn tag `v1.0` và bảo vệ đồ án! |
| _YYYY-MM-DD_ | — | — | — | — |
