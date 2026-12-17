# Hướng dẫn đặt dữ liệu thô (`dataset/raw/`)

Đặt các tệp dữ liệu gốc vào thư mục này (không commit lên Git theo `.gitignore`):

1. **Kaggle ASAP-AES (`training_set_rel3.tsv`):**
   - Tải tại: https://www.kaggle.com/c/asap-aes/data
   - Lưu trực tiếp thành `dataset/raw/training_set_rel3.tsv`.

2. **Bộ nhãn thành phần ASAP++ (Sets 1–6):**
   - Đặt thư mục nhãn thành phần vào `dataset/raw/asap_pp_traits/` (chứa các tệp CSV điểm trait của từng Prompt 1–6 để ghép với `training_set_rel3.tsv` theo `essay_id`).

Sau khi đặt đủ dữ liệu, chạy notebook chuẩn bị dữ liệu trong `training/` (`T1.4` – `T1.7`) để sinh tệp sạch `dataset/processed/asap_prepared.csv`.
