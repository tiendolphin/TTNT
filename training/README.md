# Pipeline Huấn luyện & Thực nghiệm Đồ án TTNT (`training/`)

Các tệp trong thư mục này phục vụ giai đoạn **M1 – M3** (chạy trên máy có GPU cục bộ hoặc Google Colab / Kaggle GPU):

1. `01_eda_and_prepare_data.ipynb` (`T1.4` – `T1.7` ✅): Khám phá dữ liệu ASAP + ASAP++, ghép nhãn 4 mục tiêu, chuẩn hóa thẻ `@PERSON` và chia cố định 5-Fold CV + LOPO → `dataset/processed/asap_prepared.csv`.
2. `text_preprocessing.py` (`T1.6` ✅): Module chuẩn hóa 14 nhóm thẻ ẩn danh ASAP (`64.166 → 0`) và khôi phục lỗi mã hóa `cp1252`/mojibake, giữ nguyên chính tả/stopwords/dấu câu gốc.
3. `losses_and_metrics.py` & `test_losses_and_metrics.py` (`T2.1` – `T2.2` ✅): QWK, RMSE, MAE, Pearson $r$, Spearman $\rho$ và `WeightedMaskedMultiTaskLoss` (`25/25` unit test pass).
4. `02_train_baselines.py` & `summarize_baselines.py` (`T2.3` – `T2.5` ✅): Baseline 1 (TF-IDF + Linguistic + Ridge/LightGBM) và Baseline 2 (`bert-base-uncased` Multi-Task), tổng hợp bảng & biểu đồ `fig08`.
5. `03_train_deberta_v3.py` (`T3.1` ✅): Huấn luyện `microsoft/deberta-v3-base` Multi-Task (`max_length = 768`, `fp16/bf16`, `resume` nguyên tử từng epoch/fold) cho cả `--mode cv` (`T3.2`), `--mode lopo` (`T3.3`) và `--mode error-analysis` (`T3.4`).
6. `colab_train_deberta_v3.ipynb`: Notebook 1-click hướng dẫn `[@Data]` chạy `T3.2`–`T3.4` trên Google Colab / Kaggle GPU và tự động sao lưu Google Drive.
7. `export_onnx.py` (`T3.5`): Chuyển đổi bundle `model.safetensors` sang ONNX Runtime **INT8** (`models/deberta_aes_onnx/model_quantized.onnx` + `head_weights.npz` + tokenizer), kiểm chứng độ lệch QWK `< 0.005` và hỗ trợ `--benchmark-only` đo CPU/RAM cho `T3.6`.
8. `test_m3_pipeline.py`: Bộ kiểm thử tích hợp offline toàn chuỗi M3 (DeBERTa-v3 CV, LOPO, resume, Sliding Window & ONNX INT8).

Cài đặt thư viện huấn luyện trên Colab/Kaggle:
```bash
pip install -r training/requirements-train.txt
```
