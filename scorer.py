"""
scorer.py — Nạp mô hình DeBERTa-v3 cục bộ (CUDA / ONNX-CPU / PyTorch-CPU) và dự đoán 4 điểm.

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 3.2, 3.5 & 7.2)
Taskboard: T4.3
"""

from dataclasses import dataclass


class ModelNotLoadedError(Exception):
    """Ngoại lệ phát sinh khi gọi predict() trước khi nạp xong trọng số mô hình."""


@dataclass
class ScoreResult:
    overall: float               # Thang 0.0 - 10.0
    grammar: float               # Thang 0.0 - 10.0
    vocabulary: float            # Thang 0.0 - 10.0
    coherence: float             # Thang 0.0 - 10.0
    asap_raw_score: float | None # Điểm quy đổi thang gốc ASAP (nếu có asap_set_id)
    asap_scale: str | None       # Ví dụ: "2 - 12"
    inference_time_ms: int
    device_used: str             # "CUDA" | "ONNX-CPU" | "PyTorch-CPU"


class EssayScorer:
    """Bộ suy luận cục bộ DeBERTa-v3 Multi-Task hỗ trợ Sliding Window cho bài luận dài."""

    def __init__(self, model_dir: str = "models/deberta_aes_onnx") -> None:
        self.model_dir = model_dir
        self.is_loaded = False
        self.device_used = "UNLOADED"

    def load(self) -> None:
        """Nạp tokenizer và trọng số (ưu tiên CUDA -> ONNX INT8 CPU -> PyTorch CPU)."""
        # TODO (T4.3): Nạp trọng số từ self.model_dir.
        raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.3.")

    def predict(
        self,
        essay_text: str,
        prompt_text: str = "General English Essay",
        asap_set_id: int | None = None,
    ) -> ScoreResult:
        """Dự đoán 4 điểm thành phần (0-10) và quy đổi điểm gốc ASAP nếu thuộc 1 trong 8 bộ đề."""
        # TODO (T4.3): Cài đặt tokenization, Sliding Window Pooling và quy đổi thang điểm.
        raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.3.")
