# Hệ thống Tự động Chấm điểm Bài luận Tiếng Anh (Automated Essay Scoring — AES)

> **Đồ án môn học Trí tuệ Nhân tạo (TTNT)**  
> Ứng dụng Desktop **100% Python** (`ttkbootstrap`) chạy trực tiếp trên máy cá nhân chỉ với 1 lệnh `python main.py`, ứng dụng **kiến trúc AI lai (Hybrid AI)**:
> - **Nhánh chấm điểm định lượng cục bộ (`DeBERTa-v3-base` Multi-Task — ONNX Weight-Only INT8):** Huấn luyện trên toàn bộ **12.978 bài luận** Kaggle **ASAP + ASAP++**, dự đoán đồng thời **Điểm tổng (Overall)** và **3 tiêu chí thành phần** (*Ngữ pháp, Từ vựng, Độ mạch lạc*) trên thang **0–10** kèm quy đổi thang gốc ASAP. Chạy hoàn toàn **Offline** trên CPU laptop chỉ **`0.855s/bài`** và **`1.03 GB` RAM**.
> - **Nhánh giải thích & gợi ý sửa lỗi (`Google Gemini API` + `Local Fallback`):** Sinh lời giải thích tiếng Việt nhất quán theo 4 điểm cố định (*Score-grounded Prompting* với JSON Schema cố định), trích dẫn nguyên văn lỗi tiếng Anh để đề xuất sửa; tự động chuyển mượt sang **Local Fallback** khi mất mạng, chưa nhập API Key hoặc chạm giới hạn tần suất.

![Giao diện Chấm bài đơn lẻ AES Desktop](docs/figures/gui/gui_tab1_single_scoring.png)

---

## 1. Kết quả Thực nghiệm Nổi bật (M2 & M3)

Toàn bộ mô hình được huấn luyện và kiểm định công bằng trên cùng một bộ chia cố định **5-Fold Stratified CV** và **8-Prompt Cross-Prompt LOPO** (`12.978` bài luận, `dataset/processed/asap_prepared.csv`):

| Mô hình | Kịch bản | Mean QWK (8 bộ đề) | RMSE (0–10) | MAE (0–10) | Overall $r$ | 3-Trait TB $r$ | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline 1: TF-IDF + Linguistic + Ridge | 5-Fold CV | `0.7511` | `1.3061` | `0.9781` | `0.8302` | `0.7783` | 45k sparse, CPU |
| Baseline 1: TF-IDF + Linguistic + LightGBM | 5-Fold CV | `0.7602` | `1.2990` | `0.9635` | `0.8322` | `0.7697` | 192 dense SVD + Ling |
| Baseline 2: `bert-base-uncased` Multi-Task | 5-Fold CV | `0.7772` | `1.2618` | `0.9492` | `0.8434` | `0.8053` | `max_len=512`, FP16 |
| **Proposed: `DeBERTa-v3-base` Multi-Task** | **5-Fold CV** | **`0.7962`** | **`1.2261`** | **`0.9222`** | **`0.8531`** | **`0.8211`** | **`max_len=768` + SW `768/384`; vượt 8/8 đề** |
| Proposed: `DeBERTa-v3-base` (ONNX INT8) | Fold 4 (`2.595` bài) | **`0.8011`** (`Δ=-0.0013`) | **`1.2039`** | **`0.9017`** | **`0.8587`** | **`0.8310`** | **`328.8 MB`, CPU `0.855s/bài`, RAM `1.03 GB`** |
| Proposed: `DeBERTa-v3-base` Multi-Task | Cross-Prompt LOPO | `0.5382` | `1.8972` | `1.5555` | `0.6517` | `0.4841` *(pooled)* | Within-Prompt TB Overall `r=0.7692`, 3-Trait `r=0.7333` |

---

## 2. Tính năng Chính của Ứng dụng Desktop (`main.py`)

1. **Tab 1 — Chấm bài đơn lẻ:**
   - Chọn **8 bộ đề ASAP chuẩn** (kèm nút *Xem đề*) hoặc nhập **Đề bài tự do (Cross-prompt)**.
   - Dán văn bản trực tiếp (đếm từ, câu, TTR theo thời gian thực) hoặc mở tệp `.txt`, `.docx`, `.pdf`.
   - Hiển thị 4 điểm thang 0–10 + quy đổi thang gốc ASAP + biểu đồ cột ngang `matplotlib` + nhận xét & gợi ý sửa lỗi; hỗ trợ nút *Lưu lại CSV* nếu Excel đang khóa tệp.
2. **Tab 2 — Chấm hàng loạt nhiều tệp:**
   - Chọn nhiều tệp hoặc cả thư mục (`.txt`, `.docx`, `.pdf`), xử lý trên luồng nền không treo cửa sổ, có thanh tiến độ và nút **Dừng**.
   - Mặc định tắt Gemini để chấm siêu nhanh bằng DeBERTa cục bộ (~`10s` cho 15 tệp hỗn hợp); tự bỏ qua & báo rõ từng tệp lỗi (PDF ảnh quét, tệp rỗng, sai định dạng); xuất CSV riêng cho từng lô.
3. **Cửa sổ chi tiết (`DetailWindow`):**
   - Nhấp đúp bất kỳ bài nào ở Tab 2 hoặc Tab 3 để xem toàn văn bài luận, 4 điểm, biểu đồ, bảng gợi ý sửa lỗi tiếng Anh và nút **"✨ Tạo / Cập nhật giải thích Gemini"** lưu trực tiếp lại vào `ketqua_chamdiem.csv`.
4. **Tab 3 — Lịch sử & Xuất CSV báo cáo:**
   - Tìm kiếm theo tên bài/mã/lô, lọc theo bộ đề, thống kê nhanh, xóa bản ghi và xuất **14 cột CSV sạch** (`utf-8-sig` + `QUOTE_ALL`) mở trực tiếp trên Microsoft Excel Windows không lỗi phông tiếng Việt hay vỡ cột.
5. **Tab 4 — Cài đặt & Hệ thống:**
   - Kiểm tra tệp trọng số cục bộ, chọn thư mục mô hình, nạp lại mô hình không cần tắt app, quản lý `GEMINI_API_KEY` lưu vào `.env` và kiểm tra kết nối API trực tiếp.

---

## 3. Cấu trúc Thư mục Dự án

```text
TTNT/
├── main.py                           # Ứng dụng Desktop ttkbootstrap 4 Tab (chạy: python main.py)
├── scorer.py                         # Suy luận DeBERTa-v3 cục bộ (CUDA -> ONNX-CPU -> PyTorch-CPU) + Sliding Window
├── feedback.py                       # Gemini API Score-grounded JSON Feedback + Local Fallback
├── file_parser.py                    # Đọc .txt, .docx, .pdf (PyMuPDF), bắt lỗi PDF scan/rỗng/quá 5MB
├── db.py                             # Quản lý ketqua_chamdiem.csv (16 cột lưu / 14 cột xuất Excel)
├── prompts_asap.json                 # Metadata & khoảng điểm gốc của 8 bộ đề ASAP
├── test_pipeline.py                  # CLI kiểm thử nhanh toàn chuỗi file_parser -> scorer -> feedback -> db
├── test_m4_modules.py                # 18 unit test cho 4 module lõi (M4)
├── test_m5_gui.py                    # 7 kiểm thử tự động giao diện Desktop 4 Tab (M5)
├── requirements.txt                  # Thư viện chạy ứng dụng trên máy cá nhân (không bắt buộc cài PyTorch)
├── .env.example                      # Mẫu cấu hình GEMINI_API_KEY
├── demo_samples/                     # 15 tệp mẫu (.txt, .docx, .pdf, PDF scan, file rỗng, PNG) & demo_manifest.csv
├── models/                           # Đặt thư mục trọng số deberta_aes_onnx/ (gitignored)
├── dataset/                          # Dữ liệu Kaggle ASAP & ASAP++ (gitignored)
├── training/                         # EDA, Baselines, Fine-tune DeBERTa-v3, Export ONNX INT8, eval T6.3 & biểu đồ
└── docs/                             # Đặc tả, Roadmap, Taskboard, Báo cáo TTNT, Slide & toàn bộ biểu đồ/ảnh chụp
    ├── SYSTEM_SPECIFICATION.md       # Đặc tả hệ thống & hợp đồng module
    ├── roadmap.md                    # Lộ trình 6 Milestone & quản trị rủi ro
    ├── taskboard.md                  # Bảng 41 đầu việc, QA Gate & nhật ký thực nghiệm
    ├── agents.md                     # Quy tắc kiến trúc dự án
    ├── session_log.md                # Nhật ký chi tiết 17 phiên làm việc
    ├── figures/                      # Biểu đồ EDA (fig01-07), M2 (fig08), M3 (fig09-10) & ảnh GUI thật
    └── reports/                      # Error Analysis (T3.4), QA (T6.2), Eval 40 bài (T6.3), Báo cáo & Slide TTNT
```

---

## 4. Hướng dẫn Cài đặt & Khởi chạy Từng bước (Windows / PyCharm)

### Bước 1: Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11 (hỗ trợ Linux/macOS có Tkinter).
- **Python:** Phiên bản **3.10 trở lên** (đã kiểm thử ổn định trên Python 3.14).
- **Phần cứng tối thiểu để chạy ứng dụng:** CPU laptop bất kỳ + RAM trống ≥ `2 GB` (không cần GPU rời khi dùng bản ONNX INT8).

### Bước 2: Clone dự án và cài đặt thư viện ứng dụng
Mở **PowerShell** tại thư mục dự án (hoặc Terminal trong PyCharm):

```powershell
git clone https://github.com/tiendolphin/TTNT.git
cd TTNT
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý trong PyCharm:** Mở thư mục `TTNT` → vào **Settings → Project → Python Interpreter** → chọn trình thông dịch `.venv\Scripts\python.exe`.

### Bước 3: Đặt trọng số mô hình đã huấn luyện (`models/`)
Vì tệp trọng số nặng (`~329 MB`) đã được loại trừ trong `.gitignore`, hãy tải thư mục `deberta_aes_onnx/` từ Google Drive của nhóm (hoặc tự xuất bằng `training/export_onnx.py`) và đặt đúng cấu trúc sau:

```text
models/
└── deberta_aes_onnx/
    ├── model_quantized.onnx      # Mô hình DeBERTa-v3 Weight-Only INT8 + FP16 Embeddings (~328.8 MB)
    ├── head_weights.npz          # Trọng số Multi-Task Regression Head (FP32)
    ├── aes_head_config.json      # Cấu hình max_length=768, kiến trúc head & danh sách tệp
    ├── config.json               # Cấu hình encoder DeBERTa-v3
    ├── tokenizer.json            # Bộ tách từ nhanh SentencePiece/DeBERTa-v3
    └── tokenizer_config.json     # Tham số tokenizer
```

Xem chi tiết thêm tại [models/README.md](./models/README.md).

### Bước 4: Cấu hình `GEMINI_API_KEY` *(tùy chọn — có thể bỏ qua để chạy Offline)*
1. Tạo tệp `.env` từ tệp mẫu:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Mở `.env` và dán khóa API lấy miễn phí từ [Google AI Studio](https://aistudio.google.com/apikey):
   ```ini
   GEMINI_API_KEY=AIzaSy...
   GEMINI_MODEL=gemini-3.5-flash-lite
   MODEL_DIR=models/deberta_aes_onnx
   ENABLE_LLM_DEFAULT=true
   ```
   *(Bạn cũng có thể nhập trực tiếp `GEMINI_API_KEY` trong **Tab 4 — Cài đặt & Hệ thống** của ứng dụng mà không cần sửa tay tệp `.env`.)*

### Bước 5: Chạy Ứng dụng Desktop
```powershell
python main.py
```
*(Hoặc nhấn chuột phải vào `main.py` trong PyCharm → **Run 'main'**.)*

- Cửa sổ mở trong **< 1 giây** và nạp mô hình ONNX INT8 trên luồng nền (~5–6 giây) → thanh trạng thái chuyển sang **`✅ Sẵn sàng (ONNX-CPU)`**.
- Thử ngay bộ **15 tệp mẫu** có sẵn trong [demo_samples/](./demo_samples/README.md) (bao gồm `.txt`, `.docx`, `.pdf`, bài dài Sliding Window, bài Đề tự do và 3 tệp lỗi để kiểm thử ngoại lệ).

---

## 5. Hướng dẫn Nạp Dữ liệu & Tái lập Thực nghiệm Huấn luyện (M1–M3)

Chỉ cần thực hiện bước này nếu bạn muốn chạy lại notebook EDA hoặc huấn luyện lại mô hình từ đầu (trên GPU cục bộ hoặc Google Colab/Kaggle):

1. **Cài thư viện huấn luyện:**
   ```powershell
   pip install -r training/requirements-train.txt
   ```
2. **Đặt dữ liệu gốc vào `dataset/raw/`:**
   - Tải `training_set_rel3.tsv` từ [Kaggle ASAP-AES](https://www.kaggle.com/c/asap-aes/data) → đặt vào `dataset/raw/training_set_rel3.tsv`.
   - Tải 6 tệp nhãn thành phần **ASAP++** (`Prompt-1.csv` → `Prompt-6.csv`, Mathias & Bhattacharyya, 2018) → đặt vào `dataset/raw/asap_pp_traits/`.
3. **Chạy pipeline theo thứ tự:**
   - **M1 (EDA & Tiền xử lý):** Chạy toàn bộ notebook `training/01_eda_and_prepare_data.ipynb` → sinh `dataset/processed/asap_prepared.csv` (`12.978 × 26`).
   - **M2 (Baselines):**
     ```powershell
     python training/02_train_baselines.py --mode all
     python training/summarize_baselines.py
     ```
   - **M3 (DeBERTa-v3 5-Fold CV, LOPO & Export ONNX INT8):**
     ```powershell
     # 5-Fold CV (hoặc mở training/colab_train_deberta_v3.ipynb trên Google Colab)
     python training/03_train_deberta_v3.py --mode cv --max-length 768 --epochs 4 --batch-size 4 --grad-accum 4 --eval-batch-size 4 --precision auto --freeze-word-embeddings --keep-only-best-overall --eval-sliding-window --sw-window 768 --sw-stride 384

     # Cross-Prompt LOPO (8 bộ đề)
     python training/03_train_deberta_v3.py --mode lopo --lopo-sets 1 2 3 4 5 6 7 8 --max-length 768 --epochs 4 --batch-size 4 --grad-accum 4 --eval-batch-size 4 --precision auto --freeze-word-embeddings --eval-sliding-window --sw-window 768 --sw-stride 384

     # Xuất ONNX Weight-Only INT8 + kiểm chứng QWK & đo tốc độ CPU/RAM
     python training/export_onnx.py --checkpoint training/results/deberta_v3/checkpoints/best_overall --output-dir models/deberta_aes_onnx --verify-data dataset/processed/asap_prepared.csv --verify-fold 4 --benchmark

     # Tổng hợp bảng so sánh & biểu đồ 300 DPI (fig09, fig10)
     python training/summarize_m3.py
     ```

---

## 6. Kiểm thử Tự động & Xác thực Hệ thống

```powershell
# Kiểm thử nhanh CLI trên mô hình thật (Offline + mock Online)
python test_pipeline.py --mode both --mock-online

# Chạy toàn bộ 52 ca kiểm thử đơn vị & tích hợp (M2 + M3 + M4 + M5)
python -m unittest training/test_losses_and_metrics.py training/test_m3_pipeline.py test_m4_modules.py test_m5_gui.py -v

# Chạy đánh giá chất lượng nhận xét trên 40 bài Fold 4 (thêm --mode gemini sau khi nhập API key)
python training/eval_feedback_t63.py --mode fallback
```

---

## 7. Xử lý Sự cố Thường gặp (Troubleshooting)

| Sự cố | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| Thanh trạng thái báo `Chưa có trọng số` | Chưa chép thư mục `models/deberta_aes_onnx/` | Đặt đúng 6 tệp trọng số vào `models/deberta_aes_onnx/` (hoặc chọn đường dẫn trong **Tab 4** → bấm **Nạp lại mô hình**). |
| Hiện cảnh báo `Chưa lưu được kết quả` (`PermissionError`) | Bạn đang mở `ketqua_chamdiem.csv` trong Microsoft Excel | Đóng Excel lại rồi nhấn nút **💾 Lưu lại kết quả vào CSV** ngay trên Tab 1 (điểm vừa chấm vẫn được giữ nguyên). |
| Lỗi `File PDF không có lớp văn bản (ảnh quét)` | Tệp PDF được scan từ ảnh chụp, không có text layer | Chuyển PDF qua công cụ OCR hoặc nộp tệp `.docx`/`.txt`/PDF xuất từ Word. |
| Nguồn nhận xét hiển thị `Local Fallback` thay vì `Gemini AI` | Chưa nhập `GEMINI_API_KEY`, mất mạng hoặc chạm giới hạn 429 | Kiểm tra khóa API trong **Tab 4 → Kiểm tra kết nối Gemini**; 4 điểm số DeBERTa-v3 vẫn hoàn toàn chính xác ở chế độ Offline. |
| Lỗi font tiếng Việt khi mở CSV bằng Excel cũ | Excel không tự nhận mã UTF-8 nếu không có BOM | Luôn dùng nút **💾 Xuất CSV báo cáo** trong ứng dụng (tự ghi `utf-8-sig` BOM + `QUOTE_ALL`). |

---

## 8. Tài liệu Báo cáo & Tham khảo trong Kho mã nguồn

- **Báo cáo Đồ án TTNT đầy đủ:** [docs/reports/BAO_CAO_DO_AN_TTNT.md](./docs/reports/BAO_CAO_DO_AN_TTNT.md) *(và bản Word `.docx` đính kèm)*
- **Slide Bảo vệ & Kịch bản Demo PyCharm:** [docs/reports/SLIDE_THUYET_TRINH_VA_KICH_BAN_DEMO.md](./docs/reports/SLIDE_THUYET_TRINH_VA_KICH_BAN_DEMO.md) · [SLIDE_BAO_VE_TTNT.html](./docs/reports/SLIDE_BAO_VE_TTNT.html)
- **Phân tích lỗi Top-20 (`T3.4`):** [docs/reports/t3_4_error_analysis_summary.md](./docs/reports/t3_4_error_analysis_summary.md)
- **Biên bản Kiểm thử Nghiệm thu (`T6.2`):** [docs/reports/t6_2_qa_checklist_results.md](./docs/reports/t6_2_qa_checklist_results.md)
- **Đánh giá Nhận xét 40 bài (`T6.3`):** [docs/reports/t6_3_feedback_eval_summary.md](./docs/reports/t6_3_feedback_eval_summary.md)
- **Đặc tả & Tiến độ:** [docs/SYSTEM_SPECIFICATION.md](./docs/SYSTEM_SPECIFICATION.md) · [docs/taskboard.md](./docs/taskboard.md) · [docs/session_log.md](./docs/session_log.md)
