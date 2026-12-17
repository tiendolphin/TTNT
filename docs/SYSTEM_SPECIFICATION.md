# Đặc tả Hệ thống: Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring - AES)

> **Phiên bản:** 2.0 (Kiến trúc Python Desktop App chạy trực tiếp trên máy cá nhân)  
> **Loại tài liệu:** Đặc tả Yêu cầu Phần mềm & Kiến trúc Kỹ thuật (SRS + Technical Blueprint)  
> **Bối cảnh:** Đồ án môn học Trí tuệ Nhân tạo (TTNT)  
> **Mô hình vận hành:** Ứng dụng Desktop **100% Python** (`ttkbootstrap` GUI + lưu trữ CSV cục bộ, tương tự kiến trúc của `DemoProject`), chỉ cần chạy `python main.py` ngay trên máy cá nhân; huấn luyện mô hình trên Google Colab / Kaggle GPU rồi chép tệp trọng số về máy.

---

## Mục lục

1. [Tổng quan hệ thống](#1-tổng-quan-hệ-thống)
2. [Đặc tả bài toán AI/NLP và Dữ liệu](#2-đặc-tả-bài-toán-ainlp-và-dữ-liệu)
3. [Kiến trúc mô hình AI lai và Pipeline huấn luyện](#3-kiến-trúc-mô-hình-ai-lai-và-pipeline-huấn-luyện)
4. [Đặc tả yêu cầu chức năng (SRS)](#4-đặc-tả-yêu-cầu-chức-năng-srs)
5. [Kiến trúc phần mềm Desktop Python và Luồng xử lý](#5-kiến-trúc-phần-mềm-desktop-python-và-luồng-xử-lý)
6. [Thiết kế lưu trữ dữ liệu cục bộ (CSV & JSON)](#6-thiết-kế-lưu-trữ-dữ-liệu-cục-bộ-csv--json)
7. [Đặc tả giao diện hàm nội bộ (Module Contracts)](#7-đặc-tả-giao-diện-hàm-nội-bộ-module-contracts)
8. [Thiết kế giao diện Desktop (ttkbootstrap UI/UX)](#8-thiết-kế-giao-diện-desktop-ttkbootstrap-uiux)
9. [Yêu cầu phi chức năng và Xử lý ngoại lệ](#9-yêu-cầu-phi-chức-năng-và-xử-lý-ngoại-lệ)
10. [Cấu trúc thư mục dự án và Kế hoạch triển khai](#10-cấu-trúc-thư-mục-dự-án-và-kế-hoạch-triển-khai)

---

## 1. Tổng quan hệ thống

### 1.1. Bối cảnh và Mục tiêu
Chấm điểm bài luận tiếng Anh thủ công tốn nhiều thời gian và dễ chịu ảnh hưởng bởi tính chủ quan giữa các lần chấm hoặc sự mệt mỏi khi chấm số lượng lớn. Hệ thống **Tự động Chấm điểm Bài luận Tiếng Anh (AES)** ứng dụng các mô hình Xử lý Ngôn ngữ Tự nhiên (NLP) hiện đại để hỗ trợ giáo viên đánh giá bài luận nhanh chóng, nhất quán và có căn cứ rõ ràng ngay trên máy tính cá nhân.

Tham chiếu phong cách triển khai gọn nhẹ của dự án mẫu `DemoProject` (chỉ gồm 1 dự án Python mở trực tiếp bằng PyCharm/terminal, nạp trọng số mô hình cục bộ, giao diện `ttkbootstrap` và lưu kết quả ra file CSV), hệ thống được thiết kế để **chạy thẳng trên máy cá nhân chỉ với 1 lệnh `python main.py`**, không cần cài đặt server web hay hệ quản trị cơ sở dữ liệu phức tạp.

**Các mục tiêu cốt lõi:**
- Xây dựng mô hình chấm điểm tự động dựa trên **DeBERTa-v3-base** huấn luyện trên tập dữ liệu **ASAP** kết hợp bộ nhãn đa tiêu chí **ASAP++**, dự đoán đồng thời **Điểm tổng (Overall)** và **3 tiêu chí thành phần**: **Ngữ pháp (Grammar)**, **Từ vựng (Vocabulary)**, **Độ mạch lạc (Coherence)** trên thang chuẩn hóa **0–10**.
- Kết hợp **Google Gemini API** theo cơ chế *Score-grounded Prompting* để sinh lời giải thích chi tiết và đề xuất sửa lỗi phù hợp với điểm số của DeBERTa-v3; tự động chuyển sang cơ chế **Local Fallback** (nhận xét dựa trên mức điểm và thống kê ngôn ngữ cục bộ) khi máy không có mạng hoặc chưa nhập API Key.
- Thực hiện so sánh định lượng giữa mô hình chính với các mô hình cơ sở (**Baseline**: TF-IDF + Ridge/LightGBM và BERT-base) nhằm chứng minh hiệu quả trong báo cáo đồ án TTNT.
- Xây dựng ứng dụng Desktop Python trực quan (`ttkbootstrap`), hỗ trợ giáo viên chấm đơn lẻ (nhập văn bản hoặc chọn 1 tệp) và chấm hàng loạt nhiều tệp (`.txt`, `.docx`, `.pdf`), xem điểm chi tiết, lưu lịch sử vào `ketqua_chamdiem.csv` và xuất báo cáo CSV dễ dàng.

### 1.2. Phạm vi hệ thống

| Trong phạm vi (In-Scope) | Ngoài phạm vi (Out-of-Scope) |
| :--- | :--- |
| Huấn luyện và đánh giá mô hình trên bộ dữ liệu ASAP (8 bộ đề) + nhãn thành phần ASAP++ (chạy trên Google Colab/Kaggle GPU hoặc chạy thử local). | Tự huấn luyện Pre-training Transformer từ đầu hoặc fine-tune LLM quy mô hàng tỷ tham số. |
| Hỗ trợ chấm điểm theo 8 đề ASAP tích hợp sẵn và đề bài tự do của giáo viên (*Cross-prompt scoring*). | Nhận dạng chữ viết tay từ ảnh chụp hoặc file PDF dạng scan ảnh (OCR). |
| Ứng dụng Desktop **100% Python** (`ttkbootstrap`), chạy trực tiếp bằng `python main.py`, không cần Web Server hay Node.js. | Kiến trúc Web Client-Server (FastAPI/Next.js), triển khai Cloud, hay tích hợp LMS trực tuyến. |
| Chấm bài đơn lẻ (nhập trực tiếp hoặc chọn 1 file) và chấm hàng loạt nhiều file (`.txt`, `.docx`, `.pdf`) qua `filedialog`. | Quản lý đa người dùng, đăng nhập/phân quyền (Authentication/Authorization). |
| Lưu trực tiếp lịch sử chấm vào file CSV cục bộ (`ketqua_chamdiem.csv`) qua `db.py` và hỗ trợ nút **Xuất CSV** báo cáo mở đẹp trên Excel. | Phát hiện đạo văn trên Internet hoặc công cụ phát hiện văn bản do AI tạo sinh (AI-detector). |

### 1.3. Đối tượng sử dụng và Chế độ vận hành
- **Đối tượng sử dụng duy nhất (Actor):** Giáo viên / Người chấm bài (hoặc sinh viên/giảng viên chấm đồ án trực tiếp trên máy tính).
- **Chế độ vận hành:** **Standalone Desktop App (Single-user Local Mode)** — cài đặt thư viện 1 lần bằng `pip install -r requirements.txt`, đặt thư mục trọng số mô hình vào `models/`, nhấn Run `main.py` trong PyCharm (hoặc chạy `python main.py`) là sử dụng ngay.

### 1.4. Thuật ngữ và Từ viết tắt

| Thuật ngữ | Giải thích |
| :--- | :--- |
| **AES** | Automated Essay Scoring — Hệ thống tự động chấm điểm bài luận. |
| **ASAP** | Automated Student Assessment Prize — Bộ dữ liệu chấm điểm bài luận trên Kaggle do Hewlett Foundation tài trợ. |
| **ASAP++** | Bộ nhãn mở rộng bổ sung điểm tiêu chí thành phần (trait scores) cho các bộ đề 1–6 của ASAP (Mathias & Bhattacharyya, 2018). |
| **Holistic Score** | Điểm tổng quan đánh giá toàn bộ bài luận theo một giá trị duy nhất. |
| **Trait / Analytic Score** | Điểm thành phần đánh giá riêng từng khía cạnh (Ngữ pháp, Từ vựng, Độ mạch lạc). |
| **Cross-prompt AES** | Khả năng mô hình chấm điểm bài luận thuộc đề bài tự do chưa xuất hiện trong tập huấn luyện. |
| **QWK** | Quadratic Weighted Kappa — Độ đo chuẩn của cuộc thi Kaggle ASAP đánh giá mức độ đồng thuận giữa điểm máy và điểm giám khảo. |
| **LOPO** | Leave-One-Prompt-Out — Kiểm thử chéo giữ lại 1 bộ đề làm tập test và huấn luyện trên 7 bộ đề còn lại để đo năng lực Cross-prompt. |
| **ONNX Runtime** | Công cụ chạy suy luận mô hình học sâu đã tối ưu (lượng tử hóa INT8) giúp chạy nhanh trên CPU máy cá nhân không có GPU rời. |

---

## 2. Đặc tả bài toán AI/NLP và Dữ liệu

### 2.1. Phân tích bộ dữ liệu ASAP và ASAP++
- **Nguồn chính:** [Kaggle ASAP-AES Dataset](https://www.kaggle.com/c/asap-aes/data) gồm **12.976 bài luận** tiếng Anh của học sinh lớp 7–10 (`training_set_rel3.tsv`), chia thành **8 bộ đề (Essay Sets 1–8)**.
- **Nguồn bổ sung nhãn thành phần:** **ASAP++** (cung cấp điểm thành phần cho Sets 1–6 để đồng bộ với Sets 7–8 vốn đã có nhãn thành phần sẵn trong ASAP gốc).

| Essay Set | Thể loại đề bài | Khối lớp | Số bài (xấp xỉ) | Độ dài TB (từ) | Thang điểm gốc (`domain1_score`) | Nhãn thành phần gốc (ASAP) / Bổ sung (ASAP++) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | Nghị luận (Persuasive) | 8 | 1.783 | ~350 | 2 – 12 | *ASAP++:* Content, Organization, Word Choice, Sentence Fluency, Conventions |
| **2** | Nghị luận (Persuasive) | 10 | 1.800 | ~350 | 1 – 6 *(domain2: 1 – 4)* | *ASAP++:* Content, Organization, Word Choice, Sentence Fluency, Conventions |
| **3** | Đọc hiểu theo nguồn (Source-dependent) | 10 | 1.726 | ~150 | 0 – 3 | *ASAP++:* Content, Prompt Adherence, Language, Narrativity |
| **4** | Đọc hiểu theo nguồn (Source-dependent) | 10 | 1.772 | ~150 | 0 – 3 | *ASAP++:* Content, Prompt Adherence, Language, Narrativity |
| **5** | Đọc hiểu theo nguồn (Source-dependent) | 8 | 1.805 | ~150 | 0 – 4 | *ASAP++:* Content, Prompt Adherence, Language, Narrativity |
| **6** | Đọc hiểu theo nguồn (Source-dependent) | 10 | 1.800 | ~150 | 0 – 4 | *ASAP++:* Content, Prompt Adherence, Language, Narrativity |
| **7** | Tự sự (Narrative) | 7 | 1.569 | ~250 | 0 – 30 | *ASAP gốc:* Ideas, Organization, Style, Conventions |
| **8** | Tự sự (Narrative) | 10 | 723 | ~650 | 0 – 60 | *ASAP gốc:* Ideas & Content, Organization, Voice, Word Choice, Sentence Fluency, Conventions |

> [!NOTE]
> **Đặc thù quan trọng của ASAP:** Tập dữ liệu gốc chỉ cung cấp điểm thành phần sẵn ở Set 7 và Set 8 (cùng `domain2_score` ở Set 2). Việc tích hợp thêm bộ nhãn **ASAP++** là cần thiết để huấn luyện mô hình chấm đa tiêu chí trên toàn bộ 8 bộ đề.

### 2.2. Chiến lược ánh xạ 3 tiêu chí mục tiêu và Xử lý nhãn thiếu (Masked Multi-Task Learning)
Vì hệ thống tiêu chí giữa nhóm bài luận tự do (Sets 1, 2, 7, 8) và đọc hiểu ngắn (Sets 3–6) có sự khác biệt, hệ thống áp dụng bảng ánh xạ về 4 đầu ra chuẩn như sau:

| Đầu ra mục tiêu của hệ thống | Sets 1, 2, 8 (ASAP / ASAP++) | Set 7 (ASAP gốc) | Sets 3, 4, 5, 6 (ASAP++) | Trọng số trong hàm mất mát (Loss Weight) |
| :--- | :--- | :--- | :--- | :--- |
| **Overall (Tổng điểm)** | `domain1_score` | `domain1_score` | `domain1_score` | Có nhãn trực tiếp 8/8 sets ($w = 1.0$) |
| **Grammar (Ngữ pháp)** | Trung bình chuẩn hóa của `Conventions` & `Sentence Fluency` | `Conventions` | `Language` *(nhãn gộp đại diện)* | Sets 1, 2, 7, 8: $w = 1.0$; Sets 3–6: $w = 0.5$ |
| **Vocabulary (Từ vựng)** | `Word Choice` | `Style` | `Language` *(nhãn gộp đại diện)* | Sets 1, 2, 7, 8: $w = 1.0$; Sets 3–6: $w = 0.5$ |
| **Coherence (Độ mạch lạc)** | `Organization` | `Organization` | Trung bình chuẩn hóa của `Narrativity` & `Prompt Adherence` | Sets 1, 2, 7, 8: $w = 1.0$; Sets 3–6: $w = 0.7$ |

*Lý do kỹ thuật:* Trên Sets 3–6, ASAP++ gộp Ngữ pháp và Từ vựng thành tiêu chí chung `Language`. Việc hạ trọng số học ($w = 0.5$) cho nhánh Grammar và Vocabulary trên Sets 3–6 giúp mô hình không bị ép đánh đồng tuyệt đối 2 tiêu chí này, trong khi vẫn khai thác đầy đủ hơn 7.100 mẫu của Sets 3–6 để học biểu diễn ngôn ngữ và điểm tổng.

### 2.3. Chuẩn hóa thang điểm 0–10 và Quy đổi ngược
Mỗi bộ đề $p \in \{1..8\}$ và mỗi tiêu chí $t \in \{\text{overall}, \text{grammar}, \text{vocabulary}, \text{coherence}\}$ có khoảng điểm gốc $[y_{\min}^{(p,t)}, y_{\max}^{(p,t)}]$.

1. **Chuẩn hóa nhãn khi huấn luyện về đoạn $[0, 1]$:**

$$y_{\text{norm}}^{(p,t)} = \frac{y^{(p,t)} - y_{\min}^{(p,t)}}{y_{\max}^{(p,t)} - y_{\min}^{(p,t)}} \in [0, 1]$$

2. **Chuyển đổi sang thang điểm hiển thị 0–10 cho giáo viên:**

$$S_{10}^{(t)} = \text{round}\!\left(\hat{y}_{\text{norm}}^{(t)} \times 10,\; 1\right)$$

3. **Quy đổi ngược về thang điểm gốc ASAP** *(áp dụng khi tính QWK trên tập test và khi giáo viên chọn chấm theo đúng 1 trong 8 đề ASAP)*:

$$\hat{y}_{\text{raw}}^{(p)} = \text{clip}\!\left(\text{round}\!\left(\hat{y}_{\text{norm}}^{(\text{overall})} \cdot \left(y_{\max}^{(p)} - y_{\min}^{(p)}\right) + y_{\min}^{(p)}\right),\; y_{\min}^{(p)},\; y_{\max}^{(p)}\right)$$

### 2.4. Tiền xử lý văn bản và Định dạng đầu vào Cross-Prompt
1. **Xử lý thẻ ẩn danh đặc thù của ASAP:** Dữ liệu ASAP thay tên riêng, tổ chức, địa danh bằng thẻ như `@PERSON1`, `@ORGANIZATION1`, `@LOCATION1`, `@DATE1`, `@CAPS1`, `@NUM1`.
   - Để tránh lệch phân phối (*domain shift*) khi giáo viên chấm bài luận thực tế của học sinh, quá trình tiền xử lý tập huấn luyện thay các thẻ này bằng đại diện tự nhiên tương đương (`@PERSON\d+` → `"Alex"`, `@ORGANIZATION\d+` → `"the organization"`, `@LOCATION\d+` → `"the city"`, `@DATE\d+` → `"the date"`, `@NUM\d+` → `"10"`, `@CAPS\d+` → `"Term"`).
   - **Không** tự động sửa lỗi chính tả, **không** xóa stopwords và **không** stemming/lemmatization nhằm giữ nguyên tín hiệu về ngữ pháp và từ vựng của bài làm.
2. **Định dạng đầu vào Cross-Prompt cho Transformer:**
   ```text
   [CLS] Prompt: <nội_dung_đề_bài> [SEP] Essay: <nội_dung_bài_luận> [SEP]
   ```
   Khi giáo viên để trống đề bài, hệ thống sử dụng ngữ cảnh mặc định `"General English Essay"`.
3. **Xử lý bài luận dài (> 512 tokens):**
   - Tận dụng *Disentangled Relative Positional Attention* của DeBERTa-v3 để cấu hình `max_length = 768` lúc huấn luyện (bao phủ > 96% bài luận trong ASAP).
   - Với bài dài hơn 768 tokens khi suy luận trên máy (như Set 8 hoặc bài luận dài), áp dụng **Sliding Window + Mean Pooling**: chia văn bản thành các cửa sổ chồng lấn (`window = 512`, `stride = 256`, mỗi cửa sổ giữ nguyên phần `Prompt`), chạy qua encoder rồi lấy trung bình vector biểu diễn trước khi đưa vào lớp hồi quy.

---

## 3. Kiến trúc mô hình AI lai và Pipeline huấn luyện

### 3.1. Tổng quan kiến trúc lai (Hybrid AI Architecture)
Tương tự cách `DemoProject` tách biệt bước huấn luyện (`train_triplet.py` → `my_face_model.keras`) và bước suy luận cục bộ (`main.py`), hệ thống tách bạch:
- **Mô hình DeBERTa-v3-base (chạy 100% cục bộ trên máy):** Phụ trách **chấm điểm định lượng** (4 điểm chuẩn hóa 0–10). Kết quả ổn định (*deterministic*), không trôi điểm, chạy được hoàn toàn offline không tốn phí API.
- **Google Gemini API (tùy chọn khi có mạng, có Local Fallback):** Phụ trách **giải thích chi tiết và gợi ý sửa lỗi** theo cơ chế *Score-grounded Prompting* (nhận 4 điểm cố định từ DeBERTa-v3 để phân tích nhất quán, không tự chấm lại điểm).

```mermaid
flowchart LR
    subgraph Input["Đầu vào trong ứng dụng Desktop"]
        P["Đề bài (8 đề ASAP / Đề tự do)"]
        E["Bài luận (Nhập tay hoặc file .txt/.docx/.pdf)"]
    end

    subgraph Pre["Tiền xử lý cục bộ"]
        C["Làm sạch UTF-8 & Thống kê cơ bản\n(Số từ, số câu, TTR)"]
        T["DeBERTa-v3 Tokenizer\n(max_len=768 / Sliding Window)"]
    end

    subgraph Scorer["Nhánh 1: DeBERTa-v3 Scorer (Chạy trực tiếp trên máy)"]
        D["DeBERTa-v3-base (PyTorch / ONNX INT8)"]
        AP["Attention-Masked Mean Pooling"]
        H["Multi-Task Head (Sigmoid x 4)"]
        SC["4 Điểm thang 0-10\n(Overall, Grammar, Vocab, Coherence)"]
    end

    subgraph Explainer["Nhánh 2: Giải thích & Gợi ý sửa"]
        G["Gemini API\n(Score-grounded JSON Output)"]
        FB["Local Fallback\n(Offline / Không có API Key / Lỗi mạng)"]
    end

    OUT["Hiển thị trên GUI ttkbootstrap\n& Lưu ketqua_chamdiem.csv"]

    P --> C
    E --> C
    C --> T --> D --> AP --> H --> SC
    SC --> G
    E --> G
    P --> G
    SC -. "Offline / Tắt LLM / Lỗi" .-> FB
    C -. "Thống kê ngôn ngữ" .-> FB
    G --> OUT
    FB --> OUT
```

### 3.2. Thiết kế mô hình chính: `DeBERTa-v3-base` Multi-Task Regressor
- **Backbone:** `microsoft/deberta-v3-base` (~86M tham số encoder, hidden size $d = 768$).
- **Pooling:** Attention-masked Mean Pooling trên hidden state tầng cuối.
- **Multi-Task Regression Head:** `Dropout(0.2)` → `Linear(768 → 256)` → `GELU` → `LayerNorm` → `Linear(256 → 4)` → `Sigmoid`.
- **Hàm mất mát kết hợp (Weighted Masked Smooth L1 + Batch Pearson Correlation Loss):**

$$\mathcal{L}_{\text{reg}} = \frac{\sum_{i=1}^{B} \sum_{t=1}^{4} w_{i,t} \cdot \text{SmoothL1}(\hat{y}_{i,t}, y_{i,t})}{\sum_{i=1}^{B} \sum_{t=1}^{4} w_{i,t} + \epsilon}$$

$$\mathcal{L}_{\text{corr}} = \frac{1}{4} \sum_{t=1}^{4} \left(1 - \text{Pearson}(\hat{\mathbf{y}}_{:,t}, \mathbf{y}_{:,t})\right)$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{reg}} + \alpha \cdot \mathcal{L}_{\text{corr}} \quad (\alpha = 0.2)$$

### 3.3. Các mô hình Baseline đối chứng (Cho báo cáo đồ án TTNT)
Cùng được đánh giá trên một bộ chia dữ liệu cố định (5-fold CV và Cross-prompt LOPO):

| Mô hình | Đặc trưng & Kiến trúc | Vai trò trong báo cáo |
| :--- | :--- | :--- |
| **Baseline 1 (ML truyền thống)** | `TF-IDF` (word 1–2 gram + char 3–5 gram) + **Đặc trưng ngôn ngữ thủ công** (số từ, số câu, độ dài câu TB, TTR, độ dài từ TB) → **Ridge Regression** & **LightGBM** (4 regressor riêng). | Mốc đối chứng học máy cổ điển, tốc độ huấn luyện cực nhanh trên CPU. |
| **Baseline 2 (Transformer cổ điển)** | `bert-base-uncased` (`max_length = 512`) + Multi-Task Regression Head tương đương. | Đối chứng trực tiếp giữa kiến trúc BERT truyền thống và DeBERTa-v3. |
| **Mô hình đề xuất (Proposed)** | `microsoft/deberta-v3-base` (`max_length = 768` / Sliding Window) + Weighted Masked Multi-Task Loss + Gemini Feedback Engine. | Mô hình chính đóng gói vào thư mục `models/` để ứng dụng Desktop nạp chạy cục bộ. |

### 3.4. Thiết kế Gemini Feedback Engine và Cơ chế Fallback cục bộ
- **Model mặc định:** `gemini-2.5-flash` (qua thư viện `google-genai`), `temperature = 0.2`, trả về JSON có cấu trúc cố định (`response_mime_type = "application/json"`).
- **Score-grounded Prompting:** Truyền đề bài + bài luận + 4 điểm số cố định từ DeBERTa-v3; yêu cầu Gemini giải thích bằng tiếng Việt sao cho nhất quán với 4 điểm đó, trích dẫn nguyên văn lỗi tiếng Anh trong bài và đưa câu đề xuất sửa.
- **Cấu trúc JSON phản hồi chuẩn:**
  ```json
  {
    "summary": "Nhận xét tổng quan về bài luận.",
    "grammar_comment": "Phân tích lỗi thì, hòa hợp chủ vị, cấu trúc câu và dấu câu.",
    "vocabulary_comment": "Phân tích độ đa dạng từ vựng, cách dùng từ theo ngữ cảnh.",
    "coherence_comment": "Phân tích bố cục đoạn văn, từ nối và sự mạch lạc.",
    "suggestions": [
      {
        "criterion": "grammar",
        "original_text": "He go to school yesterday.",
        "suggested_text": "He went to school yesterday.",
        "explanation": "Chia quá khứ đơn vì có trạng từ 'yesterday'."
      }
    ]
  }
  ```
- **Local Fallback (khi offline, chưa nhập API key, lỗi timeout > 15s hoặc chạm giới hạn 429):**
  - Không làm gián đoạn luồng chấm; giữ nguyên 4 điểm chuẩn từ DeBERTa-v3.
  - Tự động sinh nhận xét tóm tắt theo khung rubric tương ứng với từng mức điểm (0–4.0 / 4.1–6.5 / 6.6–8.0 / 8.1–10.0) kết hợp số liệu thống kê ngôn ngữ cục bộ (số từ, số câu, độ dài câu TB, độ đa dạng từ vựng TTR) và gắn nhãn nguồn `Local (Offline)`.

### 3.5. Quy trình huấn luyện trên Colab / Kaggle và Đóng gói chạy trên máy
1. **Huấn luyện trên Cloud GPU (Google Colab T4 / Kaggle T4-P100):**
   - `AdamW` (`weight_decay = 0.01`, LR `2e-5` cho backbone, `1e-4` cho regression head), Cosine warmup `10%`, Mixed Precision `fp16`, Effective Batch Size = `16`, `4–5` epochs, Early Stopping theo Validation Mean QWK.
   - Đánh giá theo 2 kịch bản: **5-Fold Stratified CV** (đo độ chính xác chuẩn trên 8 bộ ASAP) và **Cross-Prompt LOPO** (đo khả năng chấm đề bài tự do).
2. **Đóng gói trọng số mang về chạy trên máy cá nhân (giống `my_face_model.keras` của `DemoProject`):**
   - Xuất trọng số PyTorch (`models/deberta_aes/model.safetensors` + tokenizer) **và** bản tối ưu **ONNX Runtime INT8** (`models/deberta_aes_onnx/model_quantized.onnx` dung lượng chỉ ~180–250MB).
   - Khi mở ứng dụng Desktop trên máy cá nhân: `scorer.py` tự động ưu tiên dùng **CUDA GPU** nếu máy có card NVIDIA, nếu chỉ có CPU thì tự động dùng **ONNX INT8** để chấm nhanh chỉ **~1.5 – 3 giây/bài** mà không ngốn RAM.

### 3.6. Tiêu chí đánh giá và Mục tiêu định lượng
- **Độ đo chính:** **Quadratic Weighted Kappa (QWK)** theo chuẩn Kaggle ASAP, tính trung bình trên 8 bộ đề (Mean QWK):

$$\kappa = 1 - \frac{\sum_{i,j} w_{i,j} O_{i,j}}{\sum_{i,j} w_{i,j} E_{i,j}}, \quad w_{i,j} = \frac{(i - j)^2}{(N - 1)^2}$$

- **Độ đo bổ trợ:** **RMSE**, **MAE** (thang 0–10), **Pearson ($r$)** và **Spearman ($\rho$)** cho cả điểm tổng và 3 tiêu chí thành phần.
- **Mốc mục tiêu tham chiếu cho báo cáo đồ án:**

| Kịch bản & Mô hình | Mean QWK (Overall) | RMSE (thang 0–10) | Pearson $r$ (3 tiêu chí TB) |
| :--- | :---: | :---: | :---: |
| Baseline 1: TF-IDF + Linguistic + LightGBM (5-fold) | ~0.68 – 0.72 | ~1.30 – 1.50 | ~0.62 – 0.68 |
| Baseline 2: BERT-base Multi-Task (5-fold) | ~0.74 – 0.77 | ~1.05 – 1.25 | ~0.70 – 0.75 |
| **Proposed: DeBERTa-v3-base Multi-Task (5-fold)** | **≥ 0.78 – 0.81** | **≤ 0.95 – 1.10** | **≥ 0.75 – 0.80** |
| Proposed: DeBERTa-v3-base (Cross-prompt LOPO) | ≥ 0.60 – 0.68 | ≤ 1.40 | ≥ 0.58 – 0.65 |

---

## 4. Đặc tả yêu cầu chức năng (SRS)

### 4.1. Sơ đồ Use Case tổng quát

```mermaid
flowchart LR
    T(["Giáo viên\n(Desktop App trên máy cá nhân)"])

    UC1["Chọn đề bài\n(8 đề ASAP hoặc Đề tự do)"]
    UC2["Chấm bài đơn lẻ\n(Gõ text hoặc chọn 1 file)"]
    UC3["Chấm hàng loạt nhiều file\n(.txt / .docx / .pdf)"]
    UC4["Xem điểm chi tiết,\nBiểu đồ 3 tiêu chí & Giải thích lỗi"]
    UC5["Xem lịch sử chấm (Treeview)\nvà Xuất file CSV báo cáo"]
    UC6["Cấu hình Gemini API Key\nvà Bật/tắt chế độ giải thích LLM"]

    T --> UC1
    T --> UC2
    T --> UC3
    UC2 -. "include" .-> UC4
    UC3 -. "extend" .-> UC4
    T --> UC5
    T --> UC6
```

### 4.2. Chi tiết yêu cầu chức năng (FR)

| Mã FR | Tên chức năng | Mô tả chi tiết |
| :---: | :--- | :--- |
| **FR-01** | **Chọn và nhập đề bài (Prompts)** | - Cung cấp Combobox chọn sẵn **8 bộ đề ASAP** (nạp từ `prompts_asap.json` kèm thông tin thang điểm gốc) hoặc chế độ **"Đề bài tự do"** để giáo viên tự nhập đề bài bất kỳ.<br>- Có nút xem nhanh toàn văn đề bài ASAP đang chọn. |
| **FR-02** | **Chấm bài luận đơn lẻ** | - Giáo viên nhập/dán trực tiếp văn bản bài luận vào khung `ScrolledText` (hiển thị bộ đếm số từ) **hoặc** bấm nút *"📂 Mở file bài luận"* (`filedialog.askopenfilename`) để nạp nhanh 1 tệp `.txt`, `.docx`, `.pdf`.<br>- Cho phép nhập tên học sinh / tên bài (tự lấy tên file nếu mở từ tệp).<br>- Tích chọn bật/tắt *"Sinh giải thích chi tiết (Gemini AI)"*.<br>- Bấm *"▶ Chấm bài"* → chạy suy luận trên luồng nền (không đơ cửa sổ), tự động lưu dòng kết quả vào `ketqua_chamdiem.csv` và hiển thị ngay điểm số + biểu đồ + nhận xét. |
| **FR-03** | **Chấm hàng loạt nhiều tệp (.txt / .docx / .pdf)** | - Bấm nút *"📂 Chọn nhiều tệp bài luận"* (`filedialog.askopenfilenames`) hoặc *"📁 Chọn cả thư mục"* (`filedialog.askdirectory`) để nạp danh sách tệp `.txt`, `.docx`, `.pdf`.<br>- Chọn đề bài áp dụng chung và tùy chọn chế độ giải thích: *(1) Chấm nhanh toàn lô bằng DeBERTa-v3 local (khuyến nghị khi nhiều file)* hoặc *(2) Chấm kèm giải thích Gemini (có độ trễ điều tiết tránh chạm giới hạn tốc độ)*.<br>- Chạy trên `threading.Thread`, cập nhật trực tiếp thanh tiến độ `Progressbar` (`x / N bài`) và đổ từng dòng kết quả vào bảng `ttk.Treeview`.<br>- Nếu 1 tệp bị lỗi (hỏng, rỗng, PDF dạng ảnh quét), ghi rõ trạng thái lỗi trên dòng đó và **tiếp tục chấm các tệp còn lại**. |
| **FR-04** | **Xem điểm chi tiết và Giải thích lỗi** | - Hiển thị nổi bật **Điểm tổng (0–10)**, **Điểm quy đổi thang ASAP gốc** (nếu chấm theo đề ASAP) và **3 điểm thành phần (Ngữ pháp, Từ vựng, Độ mạch lạc — thang 0–10)** kèm biểu đồ thanh ngang/radar vẽ bằng `matplotlib` nhúng trực tiếp vào Tkinter.<br>- Hiển thị khung **Nhận xét tổng quan**, phân tích riêng cho từng tiêu chí và bảng/danh sách **Lỗi trích dẫn & Gợi ý sửa** (`Câu gốc` → `Câu sửa` + `Giải thích`).<br>- Khi đang xem bảng chấm hàng loạt hoặc bảng lịch sử: **nhấp đúp (Double-click)** vào một dòng bất kỳ sẽ mở cửa sổ chi tiết (`Toplevel`) xem đầy đủ bài luận, điểm thành phần và giải thích; có nút *"✨ Tạo giải thích Gemini"* nếu bài đó trước đó chỉ chấm điểm nhanh offline. |
| **FR-05** | **Quản lý lịch sử và Xuất CSV báo cáo** | - Đọc dữ liệu từ `ketqua_chamdiem.csv` hiển thị trên bảng `ttk.Treeview` (cột: STT, Thời gian, Tên bài/Học sinh, Đề bài, Tổng điểm, Ngữ pháp, Từ vựng, Mạch lạc, Nguồn nhận xét).<br>- Hỗ trợ ô tìm kiếm lọc theo tên học sinh/tên file, thống kê nhanh (Tổng số bài, Điểm TB, Cao nhất, Thấp nhất) giống phần tổng kết của `DemoProject`.<br>- Nút **"💾 Xuất CSV"** mở hộp thoại `filedialog.asksaveasfilename` xuất bảng điểm sạch chuẩn `utf-8-sig` mở trực tiếp bằng Excel không lỗi tiếng Việt; có nút xóa bản ghi hoặc làm mới lịch sử. |
| **FR-06** | **Cài đặt cục bộ và Trạng thái hệ thống** | - Thanh trạng thái (Status bar) ở đáy cửa sổ luôn hiển thị rõ tình trạng mô hình DeBERTa-v3 (*Đang nạp / Sẵn sàng CPU-ONNX / Sẵn sàng GPU*) và trạng thái kết nối Gemini.<br>- Tab Cài đặt cho phép nhập/lưu `GEMINI_API_KEY` vào file `.env` cục bộ, chọn chế độ mặc định (Hybrid hay Offline hoàn toàn) và nút *"Kiểm tra kết nối Gemini"*. |

---

## 5. Kiến trúc phần mềm Desktop Python và Luồng xử lý

### 5.1. So sánh ánh xạ trực tiếp với `DemoProject`

| Thành phần trong `DemoProject` (Nhận diện khuôn mặt) | Thành phần tương ứng trong dự án AES (Chấm điểm bài luận) |
| :--- | :--- |
| `train_triplet.py` → `my_face_model.keras` | `train_model.py` (hoặc Colab notebook) → `models/deberta_aes/` & `models/deberta_aes_onnx/` |
| `dataset/` (thư mục ảnh các lớp) | `dataset/` (`training_set_rel3.tsv` của ASAP + nhãn ASAP++) |
| `db.py` → `diemdanh.csv` | `db.py` → `ketqua_chamdiem.csv` (chuẩn `utf-8-sig`, `QUOTE_ALL`) |
| `main.py` (`ttkbootstrap` + `threading` + `Treeview` + `Xuất CSV`) | `main.py` (`ttkbootstrap` đa tab + `threading` + `root.after` + `Treeview` + Biểu đồ + `Xuất CSV`) |
| *(Chức năng bổ trợ riêng cho NLP)* | `file_parser.py` (đọc `.txt`/`.docx`/`.pdf`), `scorer.py` (DeBERTa-v3), `feedback.py` (Gemini + Local Fallback) |

### 5.2. Kiến trúc tổng thể (Single-Process Desktop App)

```mermaid
flowchart TB
    subgraph App["Ứng dụng Desktop Python (Chạy trực tiếp: python main.py)"]
        GUI["main.py — Giao diện ttkbootstrap\n(4 Tab Notebook + Toplevel Chi tiết + Biểu đồ Matplotlib)"]
        Thread["Worker Threads (threading.Thread)\n& Đồng bộ UI an toàn qua root.after()"]

        subgraph Core["Các module xử lý cục bộ"]
            Parser["file_parser.py\n(.txt / python-docx / PyMuPDF)"]
            Scorer["scorer.py\n(DeBERTa-v3 PyTorch / ONNX Runtime)"]
            FB["feedback.py\n(Gemini API Client + Local Fallback)"]
            DB["db.py\n(Đọc/Ghi/Xuất CSV chuẩn Excel)"]
        end
    end

    subgraph LocalFiles["Tệp cục bộ ngay trong thư mục dự án"]
        Weights[("models/deberta_aes_onnx/\nTrọng số đã huấn luyện")]
        Prompts[("prompts_asap.json\n8 bộ đề ASAP chuẩn")]
        CSV[("ketqua_chamdiem.csv\nLịch sử chấm bài")]
        ENV[(".env\nGEMINI_API_KEY")]
    end

    subgraph Cloud["Tùy chọn khi có mạng"]
        Gemini["Google Gemini API"]
    end

    GUI <--> |"Sự kiện nút bấm / Cập nhật tiến độ"| Thread
    GUI --> Prompts
    GUI --> DB
    Thread --> Parser
    Thread --> Scorer
    Thread --> FB
    Thread --> DB
    Scorer --> Weights
    DB <--> CSV
    FB --> ENV
    FB <--> |"HTTPS JSON (có timeout & fallback)"| Gemini
```

### 5.3. Công nghệ và Thư viện (`requirements.txt`)

| Nhóm | Thư viện Python | Vai trò |
| :--- | :--- | :--- |
| **Giao diện Desktop** | `ttkbootstrap`, `matplotlib` | Giao diện cửa sổ hiện đại (tương tự `DemoProject`), bảng `Treeview`, hộp thoại `filedialog`, biểu đồ điểm 3 tiêu chí nhúng trực tiếp. |
| **Đọc tệp bài luận** | `python-docx`, `PyMuPDF` (`fitz`) | Trích xuất văn bản sạch từ `.docx` và `.pdf` (kèm chuẩn `.txt` có sẵn của Python). |
| **Suy luận AI cục bộ** | `transformers`, `sentencepiece`, `torch` (và/hoặc `onnxruntime`) | Nạp tokenizer và mô hình DeBERTa-v3 chạy suy luận cục bộ trên CPU/GPU máy cá nhân. |
| **Giải thích LLM** | `google-genai`, `python-dotenv` | Gọi Gemini API với JSON Schema chuẩn, đọc `GEMINI_API_KEY` từ `.env`. |
| **Xử lý dữ liệu & CSV** | `pandas`, `numpy`, `scikit-learn` | Lưu/đọc/lọc/xuất `ketqua_chamdiem.csv` và tính các chỉ số thống kê. |
| **Huấn luyện (riêng cho Colab/Kaggle)** | `datasets`, `accelerate`, `lightgbm`, `scipy` | Phục vụ huấn luyện DeBERTa-v3, BERT-base và Baseline LightGBM. |

### 5.4. Sơ đồ tuần tự xử lý (Sequence Diagrams)

#### Luồng 1: Khởi động ứng dụng & Chấm bài đơn lẻ

```mermaid
sequenceDiagram
    actor GV as Giáo viên
    participant UI as main.py (GUI Main Thread)
    participant WK as Worker Thread
    participant SC as scorer.py (DeBERTa-v3)
    participant FB as feedback.py (Gemini/Fallback)
    participant DB as db.py (CSV)

    GV->>UI: Chạy python main.py
    UI->>DB: create_database() (tạo ketqua_chamdiem.csv nếu chưa có)
    UI->>WK: Khởi chạy luồng nền nạp mô hình DeBERTa-v3
    UI-->>GV: Hiện cửa sổ chính ngay (Trạng thái: Đang nạp AI...)
    WK->>SC: load_model("models/deberta_aes_onnx")
    SC-->>WK: Nạp thành công
    WK->>UI: root.after() -> Trạng thái "Sẵn sàng", bật nút Chấm bài

    GV->>UI: Chọn đề bài + Nhập text (hoặc chọn 1 file) -> Bấm "Chấm bài"
    UI->>WK: Chạy tác vụ chấm trên luồng nền (khóa nút tạm thời)
    WK->>SC: predict_scores(prompt_text, essay_text, asap_set_id)
    SC-->>WK: 4 điểm 0-10 + điểm gốc ASAP (nếu có)
    alt Tùy chọn Giải thích Gemini đang BẬT
        WK->>FB: generate_feedback(prompt, essay, scores)
        alt Gọi Gemini thành công
            FB-->>WK: JSON nhận xét & gợi ý sửa lỗi
        else Offline / Lỗi API / Timeout
            FB-->>WK: Nhận xét rút gọn từ Local Fallback
        end
    else Tùy chọn Giải thích đang TẮT
        WK->>FB: generate_local_fallback(essay, scores)
        FB-->>WK: Nhận xét rút gọn cục bộ
    end
    WK->>DB: save_result(record) -> ghi nối vào ketqua_chamdiem.csv
    WK->>UI: root.after() -> Hiển thị điểm, vẽ biểu đồ, điền nhận xét
```

#### Luồng 2: Chấm hàng loạt nhiều tệp (.txt / .docx / .pdf)

```mermaid
sequenceDiagram
    actor GV as Giáo viên
    participant UI as main.py (Tab Chấm hàng loạt)
    participant WK as Batch Worker Thread
    participant FP as file_parser.py
    participant SC as scorer.py (DeBERTa-v3)
    participant FB as feedback.py
    participant DB as db.py (CSV)

    GV->>UI: Bấm "Chọn nhiều file" -> Chọn N tệp (.txt/.docx/.pdf)
    GV->>UI: Chọn đề bài + Chế độ LLM -> Bấm "Bắt đầu chấm lô"
    UI->>WK: Khởi chạy luồng nền chấm N tệp (cờ stop_event hỗ trợ nút Dừng)

    loop Với từng tệp i = 1..N (khi chưa bấm Dừng)
        WK->>FP: extract_text(file_path)
        alt Đọc tệp hợp lệ
            FP-->>WK: Văn bản bài luận + thống kê số từ
            WK->>SC: predict_scores(prompt, text, asap_set_id)
            SC-->>WK: 4 điểm 0-10 + điểm ASAP
            WK->>FB: Sinh giải thích (Gemini có delay điều tiết hoặc Local Fallback)
            FB-->>WK: Kết quả nhận xét
            WK->>DB: save_result(record) vào ketqua_chamdiem.csv
            WK->>UI: root.after() -> Thêm dòng Thành công vào Treeview & tăng Progressbar
        else File hỏng / Rỗng / PDF scan không có text
            FP-->>WK: Ngoại lệ ParseError (mô tả rõ nguyên nhân)
            WK->>UI: root.after() -> Thêm dòng Lỗi vào Treeview & tăng Progressbar
        end
    end

    WK->>UI: root.after() -> Cập nhật thống kê lô (Điểm TB, Max, Min, Lỗi) & hiện messagebox hoàn tất
```

---

## 6. Thiết kế lưu trữ dữ liệu cục bộ (CSV & JSON)

### 6.1. Thiết kế tệp `ketqua_chamdiem.csv` (Tương tự `diemdanh.csv` của `DemoProject`)
Toàn bộ kết quả chấm bài (cả đơn lẻ lẫn hàng loạt) được lưu tập trung trong **1 tệp CSV duy nhất** là `ketqua_chamdiem.csv` đặt ngay tại thư mục dự án, quản lý hoàn toàn qua module `db.py`.

**Quy chuẩn an toàn CSV (tránh vỡ cột và lỗi font tiếng Việt):**
- **Mã hóa:** `utf-8-sig` (UTF-8 có BOM) để khi giáo viên nhấp đúp mở thẳng bằng Microsoft Excel trên Windows không bị lỗi phông chữ tiếng Việt.
- **Trích dẫn:** Sử dụng `csv.DictWriter` với `quoting=csv.QUOTE_ALL` và `newline=""` nhằm bảo vệ an toàn các ô có dấu phẩy hoặc ký tự xuống dòng (như nội dung bài luận hoặc nhận xét).

**Danh sách cột trong `ketqua_chamdiem.csv`:**

| STT | Tên cột | Kiểu dữ liệu | Mô tả |
| :---: | :--- | :---: | :--- |
| 1 | `Ma_Bai` | `string` | Mã định danh duy nhất (VD: `AES_20261214_143025_001`) |
| 2 | `Thoi_Gian` | `datetime` | Thời điểm chấm (`YYYY-MM-DD HH:MM:SS`) |
| 3 | `Ma_Lo` | `string` | Tên/mã lô chấm (để `Don_Le` nếu chấm bài đơn) |
| 4 | `Ten_Bai_Hoac_File` | `string` | Tên học sinh, tiêu đề nhập tay hoặc tên tệp gốc (VD: `NguyenVanA.docx`) |
| 5 | `Dinh_Dang` | `string` | `text`, `txt`, `docx`, hoặc `pdf` |
| 6 | `De_Bai` | `string` | Mã đề ASAP (`ASAP_1`..`ASAP_8`) hoặc `Tu_Do` |
| 7 | `So_Tu` | `int` | Tổng số từ của bài luận |
| 8 | `Tong_Diem` | `float` | Điểm tổng quan thang **0.0 – 10.0** |
| 9 | `Diem_Ngu_Phap` | `float` | Điểm Ngữ pháp (Grammar) thang **0.0 – 10.0** |
| 10 | `Diem_Tu_Vung` | `float` | Điểm Từ vựng (Vocabulary) thang **0.0 – 10.0** |
| 11 | `Diem_Mach_Lac` | `float` | Điểm Độ mạch lạc (Coherence) thang **0.0 – 10.0** |
| 12 | `Diem_ASAP_Goc` | `string` | Điểm quy đổi theo thang gốc ASAP (VD: `10/12`, hoặc `-` nếu đề tự do) |
| 13 | `Nguon_Nhan_Xet` | `string` | `Gemini AI` hoặc `Local Fallback` |
| 14 | `Nhan_Xet_Tong_Quan` | `string` | Nhận xét tóm tắt ngắn gọn (dễ đọc ngay trên Excel) |
| 15 | `Chi_Tiet_JSON` | `string` | Chuỗi JSON nén chứa nhận xét 3 tiêu chí và danh sách gợi ý sửa lỗi (phục vụ mở lại popup chi tiết trong ứng dụng) |
| 16 | `Noi_Dung_Bai_Luan` | `string` | Văn bản bài luận đã trích xuất (phục vụ xem lại hoặc bấm *"Tạo giải thích Gemini"* sau này) |

> [!TIP]
> **Tách biệt thông minh khi bấm nút "Xuất CSV báo cáo":** File `ketqua_chamdiem.csv` gốc lưu đủ 16 cột (gồm cả `Chi_Tiet_JSON` và `Noi_Dung_Bai_Luan`) để phần mềm mở lại xem đầy đủ mọi lúc. Khi giáo viên bấm nút **"💾 Xuất CSV báo cáo"** trên giao diện, `db.py` chỉ xuất **14 cột đầu tiên** (bỏ 2 cột nội dung dài/JSON) để bảng điểm Excel của giáo viên cực kỳ gọn gàng, sạch sẽ và in ấn được ngay!

### 6.2. Thiết kế tệp `prompts_asap.json`
Lưu tĩnh danh sách 8 bộ đề ASAP ngay trong thư mục dự án (nạp 1 lần khi mở ứng dụng):
```json
[
  {
    "asap_set_id": 1,
    "code": "ASAP_1",
    "title": "Set 1 — Effects of Computers on People (Persuasive)",
    "prompt_text": "Write a letter to your local newspaper in which you state your opinion on the effects computers have on people...",
    "raw_min": 2,
    "raw_max": 12
  }
]
```

---

## 7. Đặc tả giao diện hàm nội bộ (Module Contracts)

Do toàn bộ ứng dụng chạy trong 1 tiến trình Python duy nhất, dưới đây là đặc tả giao diện hàm giữa các module để triển khai lập trình rõ ràng, dễ kiểm thử từng phần:

### 7.1. `file_parser.py` — Trích xuất văn bản đa định dạng
```python
@dataclass
class ParsedEssay:
    filename: str
    source_format: str      # "txt" | "docx" | "pdf"
    text: str               # Văn bản sạch chuẩn hóa UTF-8
    word_count: int
    sentence_count: int

def extract_text_from_file(file_path: str, max_size_mb: float = 5.0) -> ParsedEssay:
    """
    Đọc nội dung .txt, .docx (python-docx), .pdf (PyMuPDF).
    Ném FileParseError nếu sai định dạng, vượt dung lượng, file hỏng,
    hoặc PDF dạng ảnh quét (văn bản trích xuất < 20 ký tự).
    """

def compute_text_stats(text: str) -> dict:
    """Trả về word_count, sentence_count, avg_sentence_length, type_token_ratio."""
```

### 7.2. `scorer.py` — Mô hình chấm điểm DeBERTa-v3 cục bộ
```python
@dataclass
class ScoreResult:
    overall: float               # 0.0 - 10.0
    grammar: float               # 0.0 - 10.0
    vocabulary: float            # 0.0 - 10.0
    coherence: float             # 0.0 - 10.0
    asap_raw_score: float | None # Điểm quy đổi thang gốc (nếu có asap_set_id)
    asap_scale: str | None       # VD: "2 - 12"
    inference_time_ms: int
    device_used: str             # "CUDA" | "ONNX-CPU" | "PyTorch-CPU"

class EssayScorer:
    def __init__(self, model_dir: str = "models/deberta_aes_onnx"): ...
    def load(self) -> None: ...
    def predict(
        self,
        essay_text: str,
        prompt_text: str = "General English Essay",
        asap_set_id: int | None = None
    ) -> ScoreResult: ...
```

### 7.3. `feedback.py` — Gemini API Feedback Engine & Local Fallback
```python
@dataclass
class SuggestionItem:
    criterion: str          # "grammar" | "vocabulary" | "coherence"
    original_text: str
    suggested_text: str
    explanation: str

@dataclass
class FeedbackResult:
    source: str             # "Gemini AI" | "Local Fallback"
    summary: str
    grammar_comment: str
    vocabulary_comment: str
    coherence_comment: str
    suggestions: list[SuggestionItem]
    warning: str | None = None

class FeedbackEngine:
    def generate(
        self,
        prompt_text: str,
        essay_text: str,
        scores: ScoreResult,
        use_gemini: bool = True
    ) -> FeedbackResult:
        """Gọi Gemini API (timeout 15s); tự động chuyển sang generate_fallback() nếu lỗi."""

    def generate_fallback(self, essay_text: str, scores: ScoreResult, reason: str = "") -> FeedbackResult: ...
```

### 7.4. `db.py` — Quản lý lưu trữ `ketqua_chamdiem.csv`
```python
def create_database(csv_path: str = "ketqua_chamdiem.csv") -> None:
    """Tạo file CSV với 16 cột chuẩn utf-8-sig nếu chưa tồn tại."""

def save_result(record: dict, csv_path: str = "ketqua_chamdiem.csv") -> str:
    """Ghi nối 1 dòng kết quả chấm bài và trả về Ma_Bai."""

def load_all_results(csv_path: str = "ketqua_chamdiem.csv") -> pd.DataFrame:
    """Đọc toàn bộ lịch sử chấm bài (sắp xếp mới nhất lên trên)."""

def update_feedback(ma_bai: str, feedback: FeedbackResult, csv_path: str = "ketqua_chamdiem.csv") -> None:
    """Cập nhật lại cột nhận xét khi giáo viên bấm 'Tạo giải thích Gemini' cho bài chấm nhanh."""

def delete_result(ma_bai: str, csv_path: str = "ketqua_chamdiem.csv") -> None: ...

def export_clean_csv(df: pd.DataFrame, destination_path: str) -> None:
    """Xuất báo cáo 14 cột sạch chuẩn utf-8-sig để giáo viên mở trực tiếp trên Excel."""
```

---

## 8. Thiết kế giao diện Desktop (`ttkbootstrap` UI/UX)

Ứng dụng sử dụng **`ttkbootstrap`** (cùng thư viện giao diện với `DemoProject`, chủ đề `flatly` hoặc `cosmo`), kích thước cửa sổ mặc định **`1150 × 720`** (cho phép phóng to toàn màn hình), tổ chức bằng thanh Tab (`ttk.Notebook`) rõ ràng:

| Tab / Cửa sổ | Thành phần giao diện chính |
| :--- | :--- |
| **Tab 1: 📝 Chấm bài đơn lẻ** | Chia 2 khung ngang (`PanedWindow` / Grid 50–50):<br>- **Khung trái (Đầu vào):** Combobox chọn đề bài (8 đề ASAP / Đề tự do), ô nhập Tên học sinh/Tên bài, nút *"📂 Mở file (.txt/.docx/.pdf)"*, khung `ScrolledText` nhập bài luận + nhãn đếm từ, Checkbox *"Sinh giải thích chi tiết (Gemini AI)"*, nút chính **"▶ Chấm bài"**.<br>- **Khung phải (Kết quả):** Thẻ điểm nổi bật (Tổng điểm 0–10 + quy đổi ASAP nếu có), biểu đồ thanh/radar 3 tiêu chí (`matplotlib` nhúng qua `FigureCanvasTkAgg`), khung `ScrolledText` trình bày nhận xét tổng quan, phân tích 3 tiêu chí và danh sách gợi ý sửa lỗi. |
| **Tab 2: 📚 Chấm hàng loạt** | - **Thanh điều khiển trên:** Chọn đề bài áp dụng chung, nút *"📂 Chọn nhiều tệp"* / *"📁 Chọn thư mục"*, Checkbox *"Sinh giải thích Gemini cho cả lô"* (mặc định tắt để chấm siêu nhanh, có thể bật), nút **"▶ Bắt đầu chấm lô"** và nút **"⏹ Dừng"**.<br>- **Khu vực tiến độ:** Thanh `ttk.Progressbar` + nhãn trạng thái (*"Đang chấm 7/20: student_07.docx..."*).<br>- **Bảng kết quả (`ttk.Treeview`):** Các cột STT, Tên tệp, Số từ, Tổng điểm, Ngữ pháp, Từ vựng, Mạch lạc, Trạng thái. **Nhấp đúp vào 1 dòng** mở cửa sổ chi tiết bài đó.<br>- **Thanh tổng kết đáy:** Nhãn thống kê (*Thành công, Lỗi, Điểm TB, Cao nhất, Thấp nhất*) + nút **"💾 Xuất CSV lô này"**. |
| **Tab 3: 📊 Lịch sử & Xuất CSV** | - Thanh tìm kiếm theo tên học sinh/tệp, bộ lọc theo Đề bài.<br>- Bảng `ttk.Treeview` tải toàn bộ dữ liệu từ `ketqua_chamdiem.csv` (nhấp đúp mở chi tiết bài luận).<br>- Các nút thao tác: *"🔄 Làm mới"*, *"🗑 Xóa bài đang chọn"*, **"💾 Xuất CSV báo cáo"** (`filedialog.asksaveasfilename`). |
| **Tab 4: ⚙️ Cài đặt & Hệ thống** | - Khung thông tin mô hình cục bộ (đường dẫn trọng số, thiết bị suy luận ONNX-CPU / CUDA GPU, kiểm tra tệp mô hình).<br>- Ô nhập `GEMINI_API_KEY` (ẩn ký tự dạng mật khẩu `show="*"`), nút *"Lưu vào .env"* và nút *"Kiểm tra kết nối Gemini"*.<br>- Nút mở thư mục chứa file `ketqua_chamdiem.csv`. |
| **Cửa sổ phụ (`Toplevel`): 🔍 Chi tiết bài luận** | Mở lên khi nhấp đúp một dòng ở Tab 2 hoặc Tab 3. Hiển thị 2 cột: **Trái** là toàn văn bài luận; **Phải** là 4 điểm số, biểu đồ 3 tiêu chí, nhận xét chi tiết, bảng gợi ý sửa lỗi và nút **"✨ Tạo / Cập nhật giải thích Gemini"** (cập nhật thẳng lại vào `ketqua_chamdiem.csv`). |

---

## 9. Yêu cầu phi chức năng và Xử lý ngoại lệ

### 9.1. Hiệu năng và Độ mượt giao diện trên máy cá nhân
- **Khởi động tức thì:** Cửa sổ `ttkbootstrap` hiển thị trong **< 1 giây**; quá trình nạp trọng số DeBERTa-v3 chạy trên luồng nền (mất khoảng 2–5 giây), không làm treo màn hình trắng lúc mở app.
- **An toàn đa luồng Tkinter (Thread-Safety):** Mọi thao tác suy luận AI, đọc file và gọi mạng đều chạy trên `threading.Thread(daemon=True)`. Tuyệt đối không cập nhật trực tiếp widget Tkinter từ luồng phụ — mọi cập nhật giao diện (`Treeview`, `Progressbar`, `Label`, `messagebox`) phải đẩy về luồng chính bằng `root.after(0, ...)`.
- **Tốc độ chấm trên máy cá nhân:**
  - DeBERTa-v3 trên CPU (ONNX INT8): **≤ 1.5 – 3.5 giây / bài** (GPU rời CUDA: **< 0.3 giây / bài**).
  - Gemini API Feedback: **2 – 6 giây / bài** (timeout cứng 15 giây, sau đó chuyển sang Local Fallback).
  - Dung lượng RAM tiêu thụ khi chạy ứng dụng: **≤ 1.5 GB** (với bản ONNX INT8), chạy ổn định trên laptop sinh viên RAM 8GB.

### 9.2. Xử lý các tình huống ngoại lệ (Edge Cases)

| Tình huống ngoại lệ | Cách xử lý |
| :--- | :--- |
| **Chưa tải trọng số mô hình vào thư mục `models/`** | Ứng dụng vẫn mở được cửa sổ, hiển thị cảnh báo rõ ở thanh trạng thái và hộp thoại hướng dẫn cách chép thư mục trọng số đã huấn luyện từ Colab/Kaggle vào đúng đường dẫn `models/`. |
| **Tệp PDF dạng ảnh quét (Scanned PDF)** | `PyMuPDF` trả về văn bản < 20 ký tự → Báo lỗi rõ *"File PDF không có lớp văn bản (ảnh quét chưa hỗ trợ OCR)"*. Trong chế độ chấm hàng loạt, chỉ đánh dấu lỗi dòng này và tiếp tục các tệp còn lại. |
| **Tệp `.docx`/`.pdf` hỏng hoặc vượt 5MB** | Bắt ngoại lệ an toàn trong `file_parser.py`, không làm văng (crash) chương trình. |
| **Bài luận rỗng hoặc quá ngắn (< 30 từ)** | Chặn bài rỗng; với bài < 30 từ vẫn cho chấm nhưng hiển thị cảnh báo độ tin cậy điểm số có thể thấp. |
| **Văn bản không phải tiếng Anh** | Kiểm tra nhanh tỷ lệ từ/ký tự tiếng Anh (hoặc `langdetect`); gắn cảnh báo nhỏ để giáo viên lưu ý. |
| **Mất mạng / Chưa nhập `GEMINI_API_KEY` / Lỗi 429** | Không báo lỗi làm hỏng kết quả chấm; vẫn trả đủ 4 điểm từ DeBERTa-v3 cục bộ, tự động sinh nhận xét bằng `Local Fallback` và ghi `Nguon_Nhan_Xet = "Local Fallback"`. |
| **Giáo viên đang mở `ketqua_chamdiem.csv` bằng Excel khi phần mềm ghi file** | Bắt ngoại lệ `PermissionError` của Windows và thông báo bằng `messagebox.showwarning`: *"File ketqua_chamdiem.csv đang được mở bởi Excel, vui lòng đóng Excel rồi thử lưu lại"*. |

### 9.3. Bảo mật và Quyền riêng tư cục bộ
- Toàn bộ bài luận học sinh và lịch sử chấm (`ketqua_chamdiem.csv`) lưu hoàn toàn trên máy cá nhân.
- `GEMINI_API_KEY` lưu trong tệp `.env` cục bộ (có khai báo trong `.gitignore`), không hardcode vào mã nguồn Python.
- Khi bật chế độ **Offline hoàn toàn** (tắt checkbox Gemini), 100% dữ liệu không rời khỏi máy tính.

---

## 10. Cấu trúc thư mục dự án và Kế hoạch triển khai

### 10.1. Cấu trúc thư mục chuẩn (Mở trực tiếp bằng PyCharm giống `DemoProject`)

```text
EssayScoringApp/
├── README.md                        # Hướng dẫn cài đặt và chạy nhanh ứng dụng
├── main.py                          # Điểm khởi chạy ứng dụng Desktop (ttkbootstrap GUI)
├── scorer.py                        # Nạp & chạy suy luận DeBERTa-v3 cục bộ (PyTorch / ONNX)
├── feedback.py                      # Gemini API Feedback Engine + Local Fallback
├── file_parser.py                   # Trích xuất văn bản .txt, .docx, .pdf & thống kê từ
├── db.py                            # Quản lý ketqua_chamdiem.csv & xuất báo cáo Excel-safe
├── prompts_asap.json                # Danh sách 8 bộ đề ASAP chuẩn (kèm min/max điểm gốc)
├── ketqua_chamdiem.csv              # Tự động khởi tạo khi chạy lần đầu (giống diemdanh.csv)
├── requirements.txt                 # Thư viện Python cho ứng dụng chạy trên máy
├── .env.example                     # Mẫu cấu hình GEMINI_API_KEY
├── .gitignore
├── docs/                            # Tài liệu đặc tả, lộ trình và quản lý tiến độ
│   ├── SYSTEM_SPECIFICATION.md      # Tài liệu đặc tả hệ thống (file này)
│   ├── roadmap.md                   # Lộ trình 6 Milestone & quản trị rủi ro
│   ├── taskboard.md                 # Bảng theo dõi tác vụ & checklist QA
│   ├── agents.md                    # Quy tắc kiến trúc & ngữ cảnh cho AI Agent
│   └── session_log.md               # Nhật ký tiến độ qua các phiên làm việc
├── models/                          # Thư mục đặt trọng số tải về từ Colab / Kaggle
│   └── deberta_aes_onnx/            # (Hoặc deberta_aes/ chứa model.safetensors + tokenizer)
│       ├── model_quantized.onnx
│       ├── tokenizer_config.json
│       └── spm.model
├── dataset/                         # Dữ liệu ASAP & ASAP++ (không đẩy file gốc lên Git)
│   ├── training_set_rel3.tsv
│   └── asap_pp_traits/
└── training/                        # Mã nguồn huấn luyện & thực nghiệm báo cáo TTNT (Colab/Kaggle)
    ├── 01_eda_and_prepare_data.ipynb
    ├── 02_train_baselines.py        # Baseline 1 (TF-IDF + Ridge/LightGBM) & Baseline 2 (BERT-base)
    ├── 03_train_deberta_v3.py       # Huấn luyện DeBERTa-v3 Multi-Task (5-fold & LOPO)
    ├── losses_and_metrics.py        # Masked SmoothL1 + Pearson Loss, QWK, RMSE, MAE
    ├── export_onnx.py               # Chuyển đổi & lượng tử hóa INT8 chạy nhanh trên CPU
    └── requirements-train.txt
```

### 10.2. Kế hoạch triển khai theo giai đoạn (Roadmap Đồ án TTNT)

| Giai đoạn | Công việc chính | Sản phẩm bàn giao (Deliverables) |
| :--- | :--- | :--- |
| **Giai đoạn 1: Dữ liệu & EDA** | Tải bộ dữ liệu ASAP (Kaggle) và nhãn thành phần ASAP++; phân tích phân bố; viết script ánh xạ 3 tiêu chí, chuẩn hóa thẻ ẩn danh `@PERSON` và chia sẵn 5-fold + LOPO. | Notebook EDA, dữ liệu sạch chuẩn hóa, file `prompts_asap.json` và số liệu thống kê cho báo cáo. |
| **Giai đoạn 2: Huấn luyện Baselines** | Chạy `02_train_baselines.py` để đánh giá Baseline 1 (TF-IDF + Linguistic + Ridge/LightGBM) và Baseline 2 (`bert-base-uncased`). | Bảng mốc kết quả QWK, RMSE, MAE, Pearson $r$ để đối chứng trong báo cáo TTNT. |
| **Giai đoạn 3: Huấn luyện DeBERTa-v3 & Xuất ONNX** | Huấn luyện `deberta-v3-base` Multi-Task trên Colab/Kaggle GPU (5-fold & LOPO); chạy `export_onnx.py` tạo bản lượng tử hóa INT8 rồi tải thư mục `models/deberta_aes_onnx/` về máy cá nhân. | Trọng số mô hình gọn nhẹ chạy mượt trên CPU, bảng so sánh hiệu năng hoàn chỉnh và phân tích lỗi. |
| **Giai đoạn 4: Các module xử lý cốt lõi** | Lập trình và kiểm thử độc lập `file_parser.py`, `scorer.py`, `feedback.py` (kèm Local Fallback) và `db.py` (`ketqua_chamdiem.csv` chuẩn `utf-8-sig`). | Các module hoạt động ổn định, vượt qua các ca kiểm thử ngoại lệ (PDF scan, file lỗi, offline). |
| **Giai đoạn 5: Giao diện Desktop `main.py`** | Xây dựng giao diện `ttkbootstrap` 4 Tab + Cửa sổ chi tiết + Biểu đồ `matplotlib` + đa luồng `threading` + `root.after` + nút Xuất CSV. | Ứng dụng Desktop hoàn chỉnh chạy ngay trên máy chỉ với `python main.py`. |
| **Giai đoạn 6: Kiểm thử thực tế & Báo cáo TTNT** | Kiểm thử chấm đơn lẻ & lô 20–30 file `.txt`/`.docx`/`.pdf` trên máy thật, đánh giá định tính nhận xét Gemini trên 30–50 mẫu, hoàn thiện báo cáo và slide bảo vệ. | Hệ thống demo ổn định 100% trên máy cá nhân + báo cáo đồ án hoàn chỉnh. |
