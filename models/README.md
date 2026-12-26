# Hướng dẫn Đặt Trọng số Mô hình (`models/`)

Sau khi huấn luyện `DeBERTa-v3-base` Multi-Task (`training/03_train_deberta_v3.py`) và xuất bản tối ưu **ONNX Weight-Only INT8 + FP16 Embeddings** (`training/export_onnx.py`), đặt thư mục trọng số vào đúng đường dẫn sau:

```text
models/
└── deberta_aes_onnx/              # Bản triển khai chuẩn cho Desktop App (~329.6 MB, CPU 0.855s/bài, RAM 1.03 GB)
    ├── model_quantized.onnx       # Encoder DeBERTa-v3 Weight-Only INT8 + FP16 word_embeddings (~328.84 MB)
    ├── head_weights.npz           # Trọng số Multi-Task Regression Head FP32 (~0.76 MB)
    ├── aes_head_config.json       # Cấu hình max_length=768, kiến trúc head & tên tệp ONNX
    ├── config.json                # Cấu hình kiến trúc DeBERTa-v3-base
    ├── tokenizer.json             # Tokenizer nhanh (SentencePiece JSON)
    ├── tokenizer_config.json      # Thiết lập tokenizer
    ├── onnx_export_report.json    # (Tùy chọn) Báo cáo kiểm chứng độ lệch QWK (Δ=-0.0013)
    └── cpu_benchmark_t36.json     # (Tùy chọn) Báo cáo tốc độ CPU & RAM
```

Nếu máy có GPU rời NVIDIA CUDA và muốn chạy bản PyTorch FP32/BF16, đặt bundle checkpoint (`model.safetensors`, `aes_head_config.json`, `config.json`, `tokenizer.json`, `tokenizer_config.json`) vào `models/deberta_aes/` và chọn đường dẫn trong **Tab 4 — Cài đặt & Hệ thống**.

> Toàn bộ tệp trọng số nặng nằm trong `.gitignore` và được chia sẻ giữa các thành viên qua Google Drive chung.
