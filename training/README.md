# Pipeline Huấn luyện & Thực nghiệm Đồ án TTNT (`training/`)

Các tệp trong thư mục này phục vụ giai đoạn **M1 – M3** (chạy trên Google Colab / Kaggle GPU):

1. `01_eda_and_prepare_data.ipynb` (`T1.4` – `T1.7`): Khám phá dữ liệu ASAP + ASAP++, chuẩn hóa thẻ `@PERSON`, ánh xạ 4 mục tiêu và chia cố định 5-Fold CV + LOPO.
2. `losses_and_metrics.py` (`T2.1` – `T2.2`): Cài đặt QWK, RMSE, MAE, Pearson $r$, Spearman $\rho$ và Weighted Masked Smooth L1 + Batch Pearson Loss.
3. `02_train_baselines.py` (`T2.3` – `T2.4`): Huấn luyện Baseline 1 (TF-IDF + Linguistic + Ridge/LightGBM) và Baseline 2 (`bert-base-uncased`).
4. `03_train_deberta_v3.py` (`T3.1` – `T3.3`): Huấn luyện `microsoft/deberta-v3-base` Multi-Task (5-fold CV & Cross-prompt LOPO).
5. `export_onnx.py` (`T3.5`): Chuyển đổi mô hình tốt nhất sang ONNX Runtime INT8 để chạy nhanh trên CPU máy cá nhân.

Cài đặt thư viện huấn luyện trên Colab/Kaggle:
```bash
pip install -r training/requirements-train.txt
```
