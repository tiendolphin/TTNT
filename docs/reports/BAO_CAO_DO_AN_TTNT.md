# BÁO CÁO ĐỒ ÁN MÔN HỌC TRÍ TUỆ NHÂN TẠO (TTNT)

## ĐỀ TÀI: XÂY DỰNG HỆ THỐNG TỰ ĐỘNG CHẤM ĐIỂM BÀI LUẬN TIẾNG ANH ĐA TIÊU CHÍ SỬ DỤNG KIẾN TRÚC AI LAI (`DeBERTa-v3-base` ONNX INT8 & `Gemini API`)

> **Môn học:** Trí tuệ Nhân tạo (TTNT)  
> **Nhóm thực hiện:** Thành viên 1 (`[@Dev]` — Kiến trúc AI, Huấn luyện & Phần mềm Desktop) · Thành viên 2 (`[@Data]` — Dữ liệu, Vận hành Thực nghiệm & QA) *(điền Họ tên & MSSV trước khi nộp)*  
> **Giảng viên hướng dẫn:** *(điền tên Giảng viên hướng dẫn)*  
> **Năm học:** 2026

---

## TÓM TẮT (ABSTRACT)

Chấm điểm bài luận tiếng Anh theo phương pháp thủ công tốn nhiều công sức và khó duy trì sự nhất quán tuyệt đối khi số lượng bài lớn. Đồ án này nghiên cứu, huấn luyện và triển khai hoàn chỉnh một hệ thống **Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring — AES)** dưới dạng ứng dụng Desktop **100% Python** (`ttkbootstrap`) chạy trực tiếp trên máy tính cá nhân không cần GPU rời.

Hệ thống áp dụng **kiến trúc AI lai (Hybrid AI)** kết hợp hai nhánh chuyên biệt:
1. **Nhánh chấm điểm định lượng cục bộ (`microsoft/deberta-v3-base` Multi-Task):** Huấn luyện trên toàn bộ **12.978 bài luận** từ bộ chuẩn **Kaggle ASAP** kết hợp nhãn tiêu chí **ASAP++**, dự đoán đồng thời **Điểm tổng (Overall)** và **3 tiêu chí thành phần** (*Ngữ pháp — Grammar*, *Từ vựng — Vocabulary*, *Độ mạch lạc — Coherence*) trên thang chuẩn hóa **0–10** kèm quy đổi điểm gốc ASAP. Mô hình sử dụng **Attention-Masked Mean Pooling**, cửa sổ trượt căn lề phải **Right-Aligned Sliding Window (`768/384`)**, và hàm mất mát kết hợp **Weighted Masked Smooth L1 + Batch Pearson Correlation Loss**.
2. **Nhánh giải thích & gợi ý sửa lỗi (`Google Gemini API` + `Local Fallback`):** Sinh lời giải thích tiếng Việt nhất quán theo 4 điểm cố định (*Score-grounded Prompting* với JSON Schema cố định), tự động chuyển mượt sang nhận xét cục bộ (**Local Fallback**) khi ngoại tuyến hoặc không có khóa API.

Trên cùng bộ chia cố định **5-Fold Stratified Cross-Validation** (`12.978` bài), mô hình đề xuất `DeBERTa-v3-base` đạt **Mean QWK = `0.7962`** (`0.7959 ± 0.0056`), **RMSE = `1.2261`**, **MAE = `0.9222`** (thang 0–10) và tương quan 3 tiêu chí trung bình **Pearson $r = 0.8211$**, **vượt toàn bộ 3 mô hình đối chứng trên cả 8/8 bộ đề** (`Ridge: 0.7511`, `LightGBM: 0.7602`, `BERT-base: 0.7772`). Trên kịch bản tổng quát hóa đề bài mới **Cross-Prompt LOPO (8 bộ đề)**, mô hình đạt Mean QWK `0.5382` nhưng duy trì khả năng xếp hạng nội bộ rất cao (**Within-Prompt Overall $r = 0.7692$**, **3-Trait $r = 0.7333$**). Đặc biệt, kỹ thuật lượng tử hóa **Weight-Only INT8 block-wise (`MatMulNBitsQuantizer`) + FP16 Word Embeddings** đã giải quyết triệt để hiện tượng *activation outlier* (`act_max = 221.3`) của DeBERTa-v3, giảm dung lượng từ **`702.95 MB` → `328.84 MB` (`-53.2%`)**, giữ nguyên chất lượng (**ONNX INT8 QWK = `0.8011` vs PyTorch FP32 `0.7998`**, `Δ = -0.00130`), chạy trên CPU laptop chỉ **`0.855s/bài`** với đỉnh RAM **`1.03 GB`**. Toàn bộ ứng dụng vượt qua **52/52 ca kiểm thử tự động** và **8/8 hạng mục nghiệm thu QA-01 → QA-08**.

---

## CHƯƠNG 1. TỔNG QUAN VÀ ĐẶT VẤN ĐỀ

### 1.1. Bối cảnh và Động lực Nghiên cứu
Đánh giá kỹ năng viết tiếng Anh đòi hỏi giáo viên đọc kỹ từng bài để cân nhắc đồng thời nhiều khía cạnh: nội dung lập luận, độ chính xác ngữ pháp, độ phong phú từ vựng và tính mạch lạc văn bản. Khi chấm hàng trăm bài thi, sai số do mệt mỏi (*rater fatigue*) và độ lệch chủ quan giữa các giám khảo là khó tránh khỏi.

Các hệ thống AES thương mại hoặc dựa hoàn toàn vào Mô hình Ngôn ngữ Lớn (LLM) như GPT/Gemini gặp ba rào cản lớn trong môi trường giảng dạy thực tế:
- **Thiếu tính ổn định (Non-determinism) & Trôi điểm:** Điểm số LLM nhạy cảm với câu lệnh (*prompt*) và có thể dao động giữa các lần chạy.
- **Chi phí API & Phụ thuộc Internet:** Chấm cả lớp 50–100 bài liên tục dễ gặp giới hạn tần suất (HTTP 429) và không thể dùng khi mất mạng.
- **Khó đối chứng khoa học:** Không được hiệu chỉnh trực tiếp trên thang điểm chuẩn hóa của các bộ dữ liệu giáo dục (ASAP/ASAP++).

Ngược lại, các mô hình Transformer chuyên biệt như **DeBERTa-v3** cho điểm số cực kỳ ổn định, nhất quán với giám khảo người (QWK ~0.80) nhưng lại giống một "hộp đen" (*black-box*) vì chỉ xuất ra con số mà không giải thích cho học sinh biết cần sửa câu nào. Vì vậy, đề tài đề xuất **kiến trúc AI lai**: dùng `DeBERTa-v3-base` ONNX INT8 chạy cục bộ làm nguồn chấm điểm chuẩn duy nhất, và dùng `Gemini API` (có `Local Fallback` khi offline) để giải thích bám sát đúng 4 điểm số đó.

### 1.2. Mục tiêu và Phạm vi Đề tài
1. **Dữ liệu & Tiền xử lý khoa học:** Ghép nối toàn bộ **12.978 bài luận** Kaggle ASAP (8 bộ đề) với bộ nhãn thành phần **ASAP++** (Sets 1–6), chuẩn hóa 4 mục tiêu $[0, 1]$ kèm trọng số mặt nạ, xử lý thẻ ẩn danh `@TAG` mà **giữ nguyên lỗi chính tả/dấu câu gốc**, và thiết lập bộ chia cố định 5-Fold Stratified CV & 8-Prompt LOPO.
2. **Đối chứng thực nghiệm công bằng:** Xây dựng và đánh giá 2 nhóm Baseline (Baseline 1: `TF-IDF + Linguistic + Ridge / LightGBM`; Baseline 2: `bert-base-uncased` Multi-Task) và mô hình chính (`microsoft/deberta-v3-base` Multi-Task) trên cùng tập chia dữ liệu và bộ độ đo chuẩn (**QWK, RMSE, MAE, Pearson $r$, Spearman $\rho$**).
3. **Tối ưu triển khai trên máy cá nhân (Edge/CPU Deployment):** Xuất mô hình sang **ONNX INT8** đảm bảo độ lệch QWK `< 0.005`, tốc độ CPU `≤ 3.5s/bài` và RAM `≤ 1.5 GB`.
4. **Hoàn thiện sản phẩm Desktop 100% Python:** Ứng dụng `ttkbootstrap` chạy 1 lệnh `python main.py`, hỗ trợ chấm đơn lẻ & chấm lô `.txt`/`.docx`/`.pdf`, trực quan hóa điểm bằng `matplotlib`, lưu/xuất CSV chuẩn Excel tiếng Việt và đảm bảo chạy mượt ở cả chế độ Online lẫn Offline.

---

## CHƯƠNG 2. DỮ LIỆU ASAP + ASAP++ VÀ TIỀN XỬ LÝ

### 2.1. Đặc điểm Bộ dữ liệu Kaggle ASAP và Nhãn Thành phần ASAP++
Bộ dữ liệu chính là `training_set_rel3.tsv` thuộc cuộc thi **Kaggle ASAP-AES** gồm **12.978 bài luận** (8 bộ đề thuộc 3 thể loại: Nghị luận — *Persuasive*, Đọc hiểu theo nguồn — *Source-Dependent*, và Tự sự — *Narrative*). Vì ASAP gốc chỉ có nhãn thành phần cho Sets 7–8, nhóm tích hợp thêm 6 tệp nhãn **ASAP++** (Mathias & Bhattacharyya, 2018) cho Sets 1–6 (khớp thành công **10.685 / 10.686** `essay_id`; duy nhất 1 bài `essay_id = 4365` ở Set 2 thiếu nhãn trait được gán trọng số mặt nạ $w = 0$ thay vì xóa bài).

| Set | Thể loại | Lớp | Số bài | Từ TB ± SD | P95 (từ) | >512 tok | >768 tok | Thang rubric | Điểm TB ± SD | Bài có `@TAG` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Persuasive | 8 | 1.783 | `366.7 ± 120.0` | 559 | 43.30% | 3.98% | `2 – 12` | `8.53 ± 1.54` | 93.3% |
| **2** | Persuasive | 10 | 1.800 | `381.9 ± 156.4` | 656 | 45.22% | 10.61% | `1 – 6` | `3.42 ± 0.77` | 78.4% |
| **3** | Source-Dependent | 10 | 1.726 | `109.5 ± 53.7` | 203 | 0.00% | 0.00% | `0 – 3` | `1.85 ± 0.82` | 31.6% |
| **4** | Source-Dependent | 10 | 1.772 | `95.0 ± 52.1` | 191 | 0.00% | 0.00% | `0 – 3` | `1.43 ± 0.94` | 25.8% |
| **5** | Source-Dependent | 8 | 1.805 | `122.5 ± 57.5` | 223 | 0.11% | 0.00% | `0 – 4` | `2.41 ± 0.97` | 65.8% |
| **6** | Source-Dependent | 10 | 1.800 | `153.9 ± 56.0` | 243 | 0.11% | 0.00% | `0 – 4` | `2.72 ± 0.97` | 58.9% |
| **7** | Narrative | 7 | 1.569 | `169.8 ± 86.4` | 333 | 1.98% | 0.06% | `0 – 30` | `16.06 ± 4.59` | 84.2% |
| **8** | Narrative | 10 | 723 | `606.5 ± 202.3` | 849 | **83.40%** | **58.51%** | `0 – 60` | `36.95 ± 5.75` | 94.3% |

**Phát hiện quan trọng từ EDA:**
- **43%–45%** bài ở Sets 1–2 và tới **83.4%** bài ở Set 8 vượt quá giới hạn `512` token của BERT cổ điển; trong khi đặt `max_length = 768` bao phủ **94.8%** toàn tập (chỉ riêng Set 8 còn `58.5%` bài > `768` token cần xử lý bằng Sliding Window).
- Tương quan giữa điểm thành phần và điểm tổng nằm trong khoảng $r = 0.60 – 0.93$, chứng tỏ các tiêu chí có mối liên hệ chặt nhưng vẫn mang thông tin bổ sung riêng biệt.

![Phân bố số bài và thể loại 8 bộ đề ASAP](../figures/eda/fig01_essay_counts_by_set.png)

![Phân bố điểm gốc 8 bộ đề ASAP](../figures/eda/fig03_score_distributions_8sets.png)

![Ma trận tương quan nhãn thành phần ASAP++ và ASAP gốc](../figures/eda/fig05_trait_correlations.png)

### 2.2. Ánh xạ 4 Mục tiêu, Chuẩn hóa Thang điểm & Trọng số Mặt nạ (`T1.5`)
Để huấn luyện một mô hình duy nhất cho 8 thang điểm khác nhau, mọi nhãn được chuẩn hóa Min-Max về $[0, 1]$ theo khoảng điểm gốc $[y_{\min}^{(p,t)}, y_{\max}^{(p,t)}]$ của từng đề $p$:

$$y_{\text{norm}}^{(p,t)} = \frac{y^{(p,t)} - y_{\min}^{(p,t)}}{y_{\max}^{(p,t)} - y_{\min}^{(p,t)}} \in [0, 1]$$

| Mục tiêu hệ thống | Sets 1, 2, 8 (ASAP / ASAP++) | Set 7 (ASAP gốc) | Sets 3, 4, 5, 6 (ASAP++) | Trọng số mặt nạ ($w$) |
| :--- | :--- | :--- | :--- | :--- |
| **`y_overall`** | `domain1_score` | `domain1_score` | `domain1_score` | `1.0` trên 8/8 sets |
| **`y_grammar`** | TB(`Conventions`, `Sentence Fluency`) | `Conventions` | `Language` *(nhãn gộp)* | Sets 1,2,7,8: `1.0` · Sets 3–6: `0.5` |
| **`y_vocabulary`** | `Word Choice` | `Style` | `Language` *(nhãn gộp)* | Sets 1,2,7,8: `1.0` · Sets 3–6: `0.5` |
| **`y_coherence`** | `Organization` | `Organization` | TB(`Narrativity`, `Prompt Adherence`) | Sets 1,2,7,8: `1.0` · Sets 3–6: `0.7` |

*(Mẫu `essay_id = 4365` thiếu nhãn ASAP++ được gán $w_{\text{grammar}} = w_{\text{vocabulary}} = w_{\text{coherence}} = 0.0$ để không làm nhiễu gradient.)*

### 2.3. Tiền xử lý Văn bản Bảo toàn Lỗi Chính tả & Chia tập Cố định (`T1.6`, `T1.7`)
- **Chuẩn hóa thẻ ẩn danh (`training/text_preprocessing.py`):** Dữ liệu ASAP chứa tổng cộng **64.166 thẻ ẩn danh** thuộc 14 nhóm (`@PERSON1`, `@ORGANIZATION1`, `@LOCATION1`, `@DATE1`, `@CAPS1`, `@NUM1`...). Toàn bộ được thay thế sạch (`64.166 → 0`) thành danh từ tự nhiên tương đương (`Alex`, `the organization`, `the city`, `the date`, `Term`, `10`...) đồng thời khôi phục lỗi mã hóa `cp1252`/mojibake. **Tuyệt đối không xóa stopwords, không stemming/lemmatization và không tự sửa chính tả** nhằm bảo toàn tín hiệu ngữ pháp/từ vựng.
- **Chia tập cố định (`dataset/processed/asap_prepared.csv`):**
  - **5-Fold Stratified CV:** Phân tầng đồng thời theo `essay_set` và mức điểm (`2.596 / 2.596 / 2.596 / 2.595 / 2.595` bài/fold; độ lệch điểm trung bình giữa các fold `< 0.01` ở mọi bộ đề; zero data leakage).
  - **8-Prompt LOPO (Leave-One-Prompt-Out):** Giữ lại từng bộ đề $p \in \{1..8\}$ làm tập test hoàn toàn chưa thấy; lấy `cv_fold == 0` của 7 bộ đề còn lại làm validation cho Early Stopping.

![Phân bố chia tập 5-Fold Stratified CV và 8-Prompt LOPO](../figures/eda/fig07_cv_and_lopo_splits.png)

---

## CHƯƠNG 3. PHƯƠNG PHÁP VÀ KIẾN TRÚC HỆ THỐNG AI LAI

### 3.1. Kiến trúc Tổng thể Ứng dụng Desktop & AI Lai
Hệ thống tuân thủ thiết kế **Standalone 100% Python Desktop App** (tương tự phong cách gọn nhẹ của dự án tham khảo `DemoProject`), tách biệt rõ 5 module độc lập: `file_parser.py`, `scorer.py`, `feedback.py`, `db.py` và giao diện `main.py` (`ttkbootstrap`).

```mermaid
flowchart LR
    A["Bài luận (.txt/.docx/.pdf hoặc dán tay)\n+ Đề bài (8 đề ASAP / Đề tự do)"] --> B["file_parser.py\nTrích xuất văn bản & thống kê ngôn ngữ"]
    B --> C["scorer.py (100% Cục bộ)\nDeBERTa-v3-base ONNX INT8\nRight-Aligned Sliding Window 768/384"]
    C --> D["4 Điểm chuẩn hóa 0–10\nOverall · Grammar · Vocab · Coherence\n+ Điểm gốc ASAP"]
    D --> E["feedback.py — Gemini API\nScore-grounded Prompting (JSON Schema)"]
    D -. "Offline / Không API Key / HTTP 429" .-> F["feedback.py — Local Fallback\nNhận xét 4 khung điểm + Thống kê"]
    E --> G["main.py (ttkbootstrap 4 Tab + matplotlib)\n& db.py (ketqua_chamdiem.csv UTF-8-SIG)"]
    F --> G
```

### 3.2. Mô hình Chính `DeBERTa-v3-base` Multi-Task & Hàm Mất mát
- **Định dạng đầu vào Cross-Prompt:** `[CLS] Prompt: <đề_bài> [SEP] Essay: <bài_luận> [SEP]`.
- **Backbone:** `microsoft/deberta-v3-base` (12 tầng Transformer với *Disentangled Relative Positional Attention*, `hidden_size = 768`).
- **Attention-Masked Mean Pooling:** Tính trung bình có trọng số theo `attention_mask` trên biểu diễn tầng cuối, bất biến hoàn toàn theo token `[PAD]` (đã kiểm chứng sai số `< 1e-5`).
- **Multi-Task Regression Head:** `Dropout(0.2) → Linear(768 → 256) → GELU → LayerNorm → Linear(256 → 4) → Sigmoid`.
- **Right-Aligned Full-Length Sliding Window (`768/384`):** Với bài luận vượt `768` token (đặc biệt Set 8), cắt văn bản thành các cửa sổ đầy đủ `768` token chồng lấn bước `384`, luôn giữ nguyên phần `Prompt:` ở đầu mỗi cửa sổ và **căn lề phải cho cửa sổ cuối cùng** (`start = len(essay_ids) - essay_chunk_size`) để loại bỏ mẩu đuôi ngắn gây lệch pooling; sau đó trung bình vector biểu diễn trước khi qua Regression Head.
- **Hàm mất mát kết hợp (`WeightedMaskedMultiTaskLoss`):**

$$\mathcal{L}_{\text{reg}} = \frac{\sum_{i=1}^{B}\sum_{t=1}^{4} w_{i,t}\,\text{SmoothL1}(\hat{y}_{i,t}, y_{i,t})}{\sum_{i=1}^{B}\sum_{t=1}^{4} w_{i,t} + \epsilon}, \qquad \mathcal{L}_{\text{corr}} = \frac{1}{4}\sum_{t=1}^{4}\left(1 - \text{Pearson}_w(\hat{\mathbf{y}}_{:,t}, \mathbf{y}_{:,t})\right)$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{reg}} + 0.2 \cdot \mathcal{L}_{\text{corr}}$$

Hàm mất mát kết hợp giúp mô hình vừa bám sát giá trị tuyệt đối (`Smooth L1`, tối ưu RMSE/MAE) vừa bảo toàn thứ tự xếp hạng giữa các bài luận trong batch (`Batch Pearson Loss`, tối ưu QWK và tương quan Pearson $r$).

### 3.3. Tối ưu Huấn luyện trên GPU 4 GB & Lượng tử hóa ONNX Weight-Only INT8
1. **Tối ưu huấn luyện trên NVIDIA RTX 3050 Laptop (4 GB VRAM, Ampere `bf16`):**
   - Trong thử nghiệm ban đầu, bảng `word_embeddings` 128.000 từ (~98.4M tham số) cùng trạng thái `AdamW` đẩy VRAM tràn sang bộ nhớ hệ thống WDDM (`4.4 GB`, chậm tới 42 phút/epoch).
   - Giải pháp: đóng băng `word_embeddings` (`--freeze-word-embeddings`, giữ nguyên toàn bộ 12 tầng Transformer và head được fine-tune), bật `AdamW(fused=True)` + TF32 + `bf16`, `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, nạp checkpoint resume qua CPU (`map_location="cpu"`) và giải phóng bộ nhớ đệm trước mỗi bước đánh giá (`--eval-batch-size 4`). Kết quả: đỉnh VRAM giảm xuống ổn định **`2.45 GB`**, tốc độ tăng gấp **3 lần** (~13–14 phút/epoch) với độ chính xác đạt đỉnh `0.7962` QWK.
2. **Giải quyết bài toán Activation Outlier khi Lượng tử hóa DeBERTa-v3 sang ONNX:**
   - Khi áp dụng lượng tử hóa động chuẩn (`quantize_dynamic` INT8/UINT8), đầu ra DeBERTa-v3 bị suy giảm nghiêm trọng (`max_diff = 0.57–0.78`). Phân tích từng tầng chỉ ra tầng FFN của DeBERTa-v3 chứa các giá trị ngoại lai cực lớn (`layer.3.intermediate.dense` có `act_max = 221.27`, `layer.3.output.dense` có `w_max = 47.05`).
   - **Giải pháp kỹ thuật (`training/export_onnx.py`):** Chuyển sang **Weight-Only INT8 block-wise (`MatMulNBitsQuantizer`, `bits=8, block_size=128, is_symmetric=True`)** giữ toàn bộ activation và Regression Head ở FP32, kết hợp nén bảng tra cứu `Gather` của `word_embeddings` sang **FP16 + Cast(FLOAT)** không mất mát (giảm thêm `197 MB`). Kết quả: dung lượng giảm **`53.2%` (`702.95 MB → 328.84 MB`)** mà `max |PyTorch - ONNX INT8|` chỉ còn **`0.00338`**.

### 3.4. Thiết kế Gemini Feedback Engine & Local Fallback
- **Score-grounded Prompting (`feedback.py`):** Gọi `google-genai` (`gemini-3.5-flash-lite`, `temperature = 0.2`, timeout cứng `15s`, `attempts = 1`), ép phản hồi theo JSON Schema cố định gồm 4 nhận xét tiếng Việt (`summary`, `grammar_comment`, `vocabulary_comment`, `coherence_comment`) và danh sách `suggestions` (mỗi gợi ý gồm `criterion`, trích dẫn nguyên văn `original_text`, `suggested_text`, `explanation`), đồng thời cấm tiêm lệnh (*prompt injection*) từ bài học sinh.
- **Local Fallback (100% Offline):** Khi không có `GEMINI_API_KEY`, ngắt mạng, timeout hoặc HTTP 429, hệ thống tự sinh nhận xét có cấu trúc theo 4 khung mức điểm (`0–4.0`, `4.1–6.5`, `6.6–8.0`, `8.1–10.0`), xác định tiêu chí mạnh nhất / cần ưu tiên cải thiện và kèm thống kê ngôn ngữ thực (`word_count`, `sentence_count`, `avg_sentence_length`, `TTR`).

---

## CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH CHUYÊN SÂU

### 4.1. So sánh Toàn diện 4 Mô hình trên 5-Fold Stratified CV (`12.978` bài)

| Mô hình | Mean QWK (OOF) | 5-Fold QWK (TB ± SD) | RMSE (0–10) | MAE (0–10) | Overall $r$ | Overall $\rho$ | Grammar $r$ | Vocab $r$ | Coherence $r$ | 3-Trait TB $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: TF-IDF + Ling + Ridge | `0.7511` | `0.7508 ± 0.0054` | `1.3061` | `0.9781` | `0.8302` | `0.8309` | `0.7665` | `0.7600` | `0.8084` | `0.7783` |
| Baseline 1: TF-IDF + Ling + LightGBM | `0.7602` | `0.7598 ± 0.0049` | `1.2990` | `0.9635` | `0.8322` | `0.8314` | `0.7566` | `0.7536` | `0.7988` | `0.7697` |
| Baseline 2: `bert-base-uncased` (`512`) | `0.7772` | `0.7770 ± 0.0051` | `1.2618` | `0.9492` | `0.8434` | `0.8393` | `0.8004` | `0.7906` | `0.8248` | `0.8053` |
| **Proposed: `DeBERTa-v3-base` (`768`+SW)** | **`0.7962`** | **`0.7959 ± 0.0056`** | **`1.2261`** | **`0.9222`** | **`0.8531`** | **`0.8509`** | **`0.8159`** | **`0.8080`** | **`0.8395`** | **`0.8211`** |

### 4.2. So sánh QWK Chi tiết theo Từng Bộ đề (Set 1 – Set 8)

| Mô hình | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 | Set 6 | Set 7 | Set 8 | **Mean QWK** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Ridge | `0.8112` | `0.6832` | `0.6359` | `0.7673` | `0.7969` | `0.8093` | `0.7812` | `0.7239` | `0.7511` |
| Baseline 1: LightGBM | `0.8343` | `0.6718` | `0.6924` | `0.7720` | `0.8061` | `0.7861` | `0.7967` | `0.7218` | `0.7602` |
| Baseline 2: BERT-base (`512`) | `0.8087` | `0.7050` | `0.7006` | `0.8151` | `0.8032` | `0.8123` | `0.8302` | `0.7425` | `0.7772` |
| **Proposed: DeBERTa-v3 (`768`+SW)** | **`0.8420`** | **`0.7141`** | **`0.7111`** | **`0.8330`** | **`0.8252`** | **`0.8225`** | **`0.8492`** | **`0.7721`** | **`0.7962`** |
| *Chênh lệch vs BERT-base* | **`+0.0333`** | `+0.0091` | `+0.0105` | `+0.0179` | `+0.0220` | `+0.0102` | `+0.0190` | **`+0.0296`** | **`+0.0190`** |

**Nhận xét:** `DeBERTa-v3-base` vượt toàn bộ 3 mô hình đối chứng trên **8/8 bộ đề**, đặc biệt bứt phá mạnh nhất ở **Set 1 (`+0.0333`)** và **Set 8 (`+0.0296`)** — đúng hai bộ đề có tỷ lệ bài dài > `512` token cao nhất, khẳng định hiệu quả rõ rệt của *Disentangled Attention* (`max_length = 768`) kết hợp **Right-Aligned Sliding Window `768/384`**. Độ ổn định giữa 5 fold rất cao (`F0=0.7855, F1=0.7964, F2=0.8003, F3=0.7962, F4=0.8012`, độ lệch chuẩn chỉ `0.0056`).

![So sánh 4 mô hình trên 8 bộ đề ASAP và tương quan 4 mục tiêu](../figures/deberta/fig09_m3_all_models_comparison.png)

### 4.3. Đánh giá Khả năng Tổng quát hóa Đề bài Mới — Cross-Prompt LOPO (`T3.3`)
Để đo năng lực chấm **đề bài tự do chưa từng thấy**, mô hình được huấn luyện 8 lần độc lập (mỗi lần giữ lại 1 bộ đề làm tập test):

| Bộ đề giữ lại (Unseen) | Số bài Test | QWK (5-Fold CV) | **QWK (LOPO)** | RMSE10 (LOPO) | **Within-Prompt Overall $r$** | **Within-Prompt 3-Trait $r$** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Set 1** (Persuasive) | 1.783 | `0.8420` | `0.6472` | `1.3115` | **`0.8117`** | `0.7058` |
| **Set 2** (Persuasive) | 1.800 | `0.7141` | `0.4789` | `1.7737` | **`0.7622`** | **`0.7790`** |
| **Set 3** (Source-Dep.) | 1.726 | `0.7111` | `0.5606` | `2.2330` | `0.7235` | **`0.7763`** |
| **Set 4** (Source-Dep.) | 1.772 | `0.8330` | `0.6440` | `2.0674` | **`0.7844`** | **`0.7758`** |
| **Set 5** (Source-Dep.) | 1.805 | `0.8252` | `0.5313` | `2.4110` | **`0.8263`** | `0.7202` |
| **Set 6** (Source-Dep.) | 1.800 | `0.8225` | `0.6494` | `1.5610` | **`0.7820`** | `0.7467` |
| **Set 7** (Narrative) | 1.569 | `0.8492` | `0.5149` | `1.5360` | `0.7390` | `0.6729` |
| **Set 8** (Narrative dài) | 723 | `0.7721` | `0.2792` | `2.0688` | **`0.7248`** | `0.6897` |
| **Trung bình / Toàn tập** | **12.978** | **`0.7962`** | **`0.5382` (`±0.1157`)** | **`1.8972`** | **`0.7692`** *(TB nội bộ)* | **`0.7333`** *(TB nội bộ)* |

**Phát hiện khoa học cốt lõi:** Dù Mean QWK gộp giảm từ `0.7962 → 0.5382` (và tương quan gộp toàn tập 3 tiêu chí là `0.4841`), **tương quan xếp hạng bên trong từng bộ đề chưa thấy vẫn đạt rất cao: Overall $r = 0.7692$ và 3-Trait $r = 0.7333$**. Ngay cả trên Set 8 (nơi QWK chỉ đạt `0.2792`), tương quan nội bộ vẫn đạt `r = 0.7248`. Điều này chứng minh `DeBERTa-v3` **không mất năng lực đánh giá chất lượng ngôn ngữ trên đề mới**; nguyên nhân giảm QWK chủ yếu đến từ **dịch chuyển thang đo và độ dài văn bản giữa các đề** (Set 8 dài trung bình `606.5` từ, gấp 3–6 lần các tập còn lại, kéo kỳ vọng dự đoán lệch chuẩn so với thang rubric `0–60`). Trên ứng dụng thực tế với **Đề tự do**, điểm `0–10` vẫn phân tách rõ ràng giữa bài yếu và bài giỏi (như kiểm chứng `demo_samples`: `8.4/10` vs `4.8/10`).

### 4.4. Phân tích Lỗi (Error Analysis — `T3.4`)
Phân tích sai số OOF trên `12.978` bài cho thấy sai số trung vị rất nhỏ (`Median AE = 0.727` điểm/10, độ lệch có dấu chỉ `+0.050`). Trên 4 bộ đề viết luận dài (`Set 1, 2, 7, 8`), MAE chỉ nằm trong khoảng **`0.507 – 0.787` điểm/10** (riêng Set 8 đạt MAE thấp nhất **`0.507`**). Ngược lại, **100% Top-20 sai số lớn nhất** rơi vào **Set 3 & Set 4** (thang rời rạc `0–3`, mỗi bậc bằng `3.33` điểm/10) với 5 nguyên nhân gốc rễ (chi tiết tại [t3_4_error_analysis_summary.md](./t3_4_error_analysis_summary.md)):
1. **Nhiễu nhãn dữ liệu gốc ASAP (`8/20` = `40%`):** Ví dụ `ID=9870` chỉ có 5 từ chuỗi giữ chỗ `"Reserved need to check keenly"` nhưng nhãn `3/3`, hay `ID=10288` & `10083` dài 181–183 từ lập luận xuất sắc nhưng bị gán `0/3`.
2. **Thang rời rạc `0–3` & giám khảo chấm gắt (`6/20` = `30%`):** 4/6 bài được chính giám khảo ASAP++ chấm 3 tiêu chí thành phần `6.7/10` nhưng điểm tổng gốc chỉ `1/3` (`3.33/10`).
3. **Bài ngắn `25–55` từ đúng từ khóa (`3/20` = `15%`):** Mô hình phạt nhẹ độ dài ngắn.
4. **Lạc hướng bài đọc nguồn (`2/20` = `10%`):** Học sinh viết dài nhưng hiểu sai văn bản nguồn (mô hình không nhận toàn văn bài đọc nguồn).
5. **Thiên lệch độ dài & trích dẫn (`1/20` = `5%`):** Kể lại cốt truyện kèm nhiều lỗi chính tả.

![Cross-Prompt LOPO vs 5-Fold CV và Phân tích nguyên nhân sai số Top-20](../figures/deberta/fig10_m3_lopo_and_error_analysis.png)

### 4.5. Kiểm chứng Xuất ONNX INT8 & Hiệu năng Triển khai CPU (`T3.5`, `T3.6`)

| Tiêu chí triển khai | PyTorch FP32 (Fold 4 Best) | **ONNX Weight-Only INT8 + FP16 Embed** | Mục tiêu Gate | Đánh giá |
| :--- | :---: | :---: | :---: | :---: |
| Dung lượng tệp mô hình | `702.95 MB` | **`328.84 MB` (`-53.2%`)** | Gọn nhẹ cho máy cá nhân | ✅ Đạt |
| Sai số số học tối đa (`max abs diff`) | `0.000000` (gốc) | `0.003383` *(FP32 ONNX: `0.000000`)* | `< 0.01` | ✅ Đạt |
| Mean QWK trên toàn bộ Fold 4 (`2.595` bài) | `0.7998` | **`0.8011` (`Δ = -0.00130`)** | Độ giảm `< 0.005` | ✅ Vượt trội |
| RMSE10 / 3-Trait TB $r$ (Fold 4) | `1.204` / `0.831` | **`1.2039` / `0.8310`** | Bảo toàn chất lượng | ✅ Đạt |
| Thời gian suy luận CPU (TB 4 độ dài `256–768`) | — | **`0.855s/bài`** (`256: 0.30s`, `512: 0.83s`, `768: 1.75s`) | `≤ 3.5s/bài` | ✅ Nhanh gấp 4× |
| RAM đỉnh tiến trình độc lập (Peak RSS) | — | **`1.03 GB`** *(baseline `0.51 GB`)* | `≤ 1.5 GB` | ✅ Đạt |

---

## CHƯƠNG 5. TRIỂN KHAI ỨNG DỤNG DESKTOP VÀ KIỂM THỬ NGHIỆM THU

### 5.1. Giao diện Desktop `ttkbootstrap` 4 Tab & Cửa sổ Chi tiết (`main.py`)
Ứng dụng Desktop được xây dựng bằng `ttkbootstrap` (chủ đề `flatly`, kích thước chuẩn `1180×750`), bảo đảm tuyệt đối an toàn đa luồng (mọi thao tác nặng chạy trên `threading.Thread(daemon=True)`, đồng bộ giao diện qua `queue.SimpleQueue` + `root.after(20, ...)`), khởi tạo lười `matplotlib` và không import `torch` khi bật app.

![Tab 1 — Chấm bài đơn lẻ kèm biểu đồ 3 tiêu chí và nhận xét](../figures/gui/gui_tab1_single_scoring.png)

![Tab 2 — Chấm hàng loạt 15 tệp hỗn hợp (12 thành công, 3 tệp lỗi bắt chuẩn)](../figures/gui/gui_tab2_batch_scoring.png)

![Cửa sổ chi tiết DetailWindow — Toàn văn, 4 điểm, biểu đồ và nút cập nhật Gemini](../figures/gui/gui_detail_window.png)

![Tab 3 — Lịch sử chấm điểm, bộ lọc tìm kiếm và Xuất CSV báo cáo 14 cột](../figures/gui/gui_tab3_history.png)

![Tab 4 — Cài đặt mô hình cục bộ, khóa Gemini API và kiểm tra kết nối](../figures/gui/gui_tab4_settings.png)

### 5.2. Kết quả Kiểm thử Tự động & Nghiệm thu Thực tế (`QA-01` → `QA-08`, `T6.2`)
1. **Kiểm thử đơn vị & tích hợp tự động (`52 / 52` PASS):**
   - `training/test_losses_and_metrics.py`: **25 / 25 PASS** (đối chiếu QWK/Pearson/Spearman `< 1e-12` với `scikit-learn`/`scipy`, kiểm tra đạo hàm mặt nạ `w = 0`).
   - `training/test_m3_pipeline.py`: **2 / 2 PASS** (bất biến `[PAD]`, CV/LOPO resume, Sliding Window, xuất ONNX INT8 & benchmark).
   - `test_m4_modules.py`: **18 / 18 PASS** (`file_parser`, `scorer` chạy ONNX độc lập không cần `torch`, `feedback` Gemini + Fallback, `db` CSV đa luồng + `PermissionError`).
   - `test_m5_gui.py`: **7 / 7 PASS** (đủ 4 Tab, `DetailWindow`, nút Dừng, xuất CSV 14 cột, kiểm tra AST mọi `Thread` đều `daemon=True`).
2. **Nghiệm thu thực tế trên bộ 15 tệp `demo_samples/` (`T6.1` & `T6.2`):**
   - **QA-01:** Dựng cửa sổ chính **`0.727s`** (`< 1s`), nạp nền ONNX INT8 trong `6.55s` → `✅ Sẵn sàng (ONNX-CPU)`.
   - **QA-02 & QA-03:** Chấm chuẩn `ASAP_1` (`02_set1_good_computers.txt`: `9.3/10`, `11/12` trong `1134 ms`) và Đề tự do `.docx`/`.pdf` (`8.4/10` vs `4.8/10`, cột `Diem_ASAP_Goc = "-"`).
   - **QA-04 & QA-05:** Chấm lô 15 tệp hỗn hợp hoàn tất trong **`9.88s`** ở chế độ Offline hoàn toàn: `12` bài hợp lệ thành công, `3` tệp ngoại lệ (`13_scanned_image_only.pdf`, `14_empty_sample.txt`, `15_unsupported_format.png`) bị từ chối với thông báo tiếng Việt rõ ràng không ngắt lô.
   - **QA-06, QA-07 & QA-08:** Xác thực cửa sổ `DetailWindow`, sửa lỗi cắt chữ tiêu đề cột Tab 3 trên Windows DPI, kiểm chứng tệp xuất CSV chuẩn BOM `utf-8-sig` + `QUOTE_ALL` đúng 14 cột sạch, và xử lý thân thiện `PermissionError` khi Excel khóa tệp kèm nút *"Lưu lại kết quả vào CSV"*.

### 5.3. Đánh giá Định tính & Định lượng Nhận xét Gemini Live trên 40 Bài luận (`T6.3`)
Sử dụng `training/eval_feedback_t63.py --mode gemini` chạy trực tiếp trên **40 bài luận thật** lấy phân tầng từ **Fold 4 held-out** (`5` bài/bộ đề × `8` bộ đề, phân vị `8%–92%`, kết hợp `DeBERTa-v3` ONNX INT8 và **`gemini-3.5-flash-lite`**):
- **Độ chính xác chấm điểm cục bộ:** MAE của `DeBERTa-v3` ONNX trên 40 mẫu đạt **`0.89` điểm/10** (khớp sát OOF toàn tập `0.92`).
- **Tính sẵn sàng của kiến trúc AI Lai:** Gọi thành công Live `Gemini AI` trên **`39 / 40` bài (`97.5%`)**, tốc độ sinh nhận xét trung bình **`3.18s/bài`**; duy nhất 1 bài gặp lỗi tạm từ API (`ID=824`) được **`Local Fallback`** tự động xử lý mượt mà không gây gián đoạn.
- **Độ chính xác trích dẫn nguyên văn (chống bịa lỗi — anti-hallucination):** Trên tổng số `147` gợi ý sửa lỗi tiếng Anh do Gemini sinh ra, có **`145 / 147` (`98.6%`)** trích dẫn khớp nguyên văn trong bài luận gốc (`original_text in essay_text`).
- **Độ tuân thủ cấu trúc & nhất quán điểm số:** Tỷ lệ hợp lệ cấu trúc JSON 4 mục đạt **`40 / 40` (`100.0%`)**, sắc thái nhận xét khớp khung mức điểm DeBERTa-v3 đạt **`37 / 40` (`92.5%`)** (chi tiết từng bài tại [t6_3_gemini_qualitative_eval.csv](./t6_3_gemini_qualitative_eval.csv) và [t6_3_feedback_eval_summary.md](./t6_3_feedback_eval_summary.md)).

---

## CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 6.1. Các Kết quả Đạt được
1. Xây dựng hoàn chỉnh bộ dữ liệu chuẩn hóa **12.978 bài luận** ASAP + ASAP++ (`asap_prepared.csv`) với quy trình làm sạch thẻ ẩn danh bảo toàn lỗi chính tả và bộ chia 5-Fold CV + 8-Prompt LOPO công bằng tuyệt đối.
2. Huấn luyện thành công mô hình **`DeBERTa-v3-base` Multi-Task** đạt **Mean QWK = `0.7962`** (vượt cả Ridge, LightGBM và BERT-base trên **8/8 bộ đề**), **RMSE10 = `1.2261`**, **3-Trait TB $r = 0.8211$**, cùng phân tích chuyên sâu Cross-Prompt LOPO (`Within-Prompt Overall r = 0.7692`) và Error Analysis Top-20.
3. Giải quyết thành công bài toán *activation outlier* của DeBERTa-v3 bằng **ONNX Weight-Only INT8 + FP16 Embeddings** (`328.84 MB`, `ΔQWK = -0.00130`, chạy CPU **`0.855s/bài`**, RAM **`1.03 GB`**).
4. Hoàn thiện ứng dụng Desktop **100% Python (`main.py`)** đa luồng an toàn, trực quan, hoạt động bền bỉ cả Online (Gemini AI) lẫn Offline (Local Fallback), vượt qua **52/52 test tự động** và **8/8 hạng mục QA**.

### 6.2. Hạn chế và Hướng Phát triển Tương lai
- **Bài đọc hiểu phụ thuộc nguồn (Sets 3–6):** Bổ sung đoạn văn bản nguồn (*source passage*) vào đầu vào mô hình để nhận diện chính xác hơn các bài viết dài nhưng hiểu sai nội dung gốc.
- **Phát hiện bài lạc đề / sai thể loại:** Bổ sung huấn luyện đối kháng với mẫu lạc đề (*adversarial off-topic sampling*) kết hợp cảnh báo ngữ nghĩa từ Gemini AI.
- **Hiệu chỉnh thang điểm Cross-Prompt (Zero-shot Calibration):** Nghiên cứu chuẩn hóa tương đối theo phân vị độ dài và biểu diễn đề bài để thu hẹp khoảng cách giữa Within-Prompt $r$ (`0.769`) và Cross-Prompt QWK (`0.538`).
- **Hỗ trợ OCR cục bộ:** Tích hợp tùy chọn nhận dạng chữ từ PDF ảnh quét cho các bài thi viết tay hoặc bài scan của học sinh.

---

## TÀI LIỆU THAM KHẢO

1. Hewlett Foundation (2012). *The Hewlett Foundation: Automated Essay Scoring (ASAP-AES)*. Kaggle Competition Dataset.
2. Mathias, S., & Bhattacharyya, P. (2018). *ASAP++: Enriching the ASAP Automated Essay Grading Dataset with Essay Attribute Scores*. Proceedings of LREC 2018.
3. He, P., Gao, J., & Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*. ICLR 2023.
4. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT 2019.
5. Taghipour, K., & Ng, H. T. (2016). *A Neural Approach to Automated Essay Scoring*. EMNLP 2016.
6. Ke, Z., & Ng, V. (2019). *Automated Essay Scoring: A Survey of the State of the Art*. IJCAI 2019.
7. Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022.
