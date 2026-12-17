# Hướng dẫn đặt trọng số mô hình (`models/`)

Sau khi huấn luyện `DeBERTa-v3-base` Multi-Task trên Google Colab / Kaggle GPU (`training/03_train_deberta_v3.py`) và xuất bản tối ưu ONNX INT8 (`training/export_onnx.py`), chép thư mục trọng số về đây:

```text
models/
└── deberta_aes_onnx/          # Ưu tiên cho máy chỉ có CPU (nhanh, RAM <= 1.5GB)
    ├── model_quantized.onnx
    ├── config.json
    ├── tokenizer_config.json
    └── spm.model
```

Hoặc đặt checkpoint PyTorch vào `models/deberta_aes/` nếu máy có GPU rời NVIDIA CUDA.
Trọng số được loại trừ khỏi Git trong `.gitignore` vì dung lượng lớn.
