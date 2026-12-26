"""
scorer.py — Nạp mô hình DeBERTa-v3 cục bộ (CUDA / ONNX-CPU / PyTorch-CPU) và dự đoán 4 điểm.

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 2.3, 2.4, 3.2, 3.5 & 7.2)
Taskboard: T4.3

Đặc điểm nổi bật:
- Tự động chọn thiết bị: ưu tiên `CUDA` (nếu có bundle PyTorch + GPU NVIDIA)
  -> `ONNX-CPU` (`model_quantized.onnx` / `model.onnx`, KHÔNG cần import PyTorch)
  -> `PyTorch-CPU` (nếu chỉ có `model.safetensors`).
- Hỗ trợ **Sliding Window + Mean Pooling** cho bài luận dài hơn `max_length` (mặc định 768 tokens):
  giữ nguyên phần `Prompt:` ở mỗi cửa sổ (`window=512`, `stride=256`), suy luận qua encoder
  theo lô nhỏ để tiết kiệm RAM, trung bình vector biểu diễn `pooled` rồi chạy qua regression head
  (bằng NumPy thuần từ `head_weights.npz` ở chế độ ONNX, hoặc `model.head` ở chế độ PyTorch).
- Không import Tkinter và không gọi mạng (100% cục bộ, `local_files_only=True`).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL_DIR = "models/deberta_aes_onnx"
FALLBACK_PYTORCH_DIR = "models/deberta_aes"
DEFAULT_PROMPT_TEXT = "General English Essay"

# Khoảng điểm rubric gốc [raw_min, raw_max] của 8 bộ đề ASAP (đồng bộ prompts_asap.json)
# Định nghĩa trực tiếp tại đây (không import training.losses_and_metrics) để nhánh ONNX-CPU
# không vô tình nạp PyTorch vào RAM khi chạy Desktop App.
ASAP_SCORE_RANGES: dict[int, tuple[int, int]] = {
    1: (2, 12),
    2: (1, 6),
    3: (0, 3),
    4: (0, 3),
    5: (0, 4),
    6: (0, 4),
    7: (0, 30),
    8: (0, 60),
}

AES_HEAD_CONFIG_NAME = "aes_head_config.json"
HEAD_WEIGHTS_NPZ_NAME = "head_weights.npz"
ONNX_INT8_NAME = "model_quantized.onnx"
ONNX_FP32_NAME = "model.onnx"
PYTORCH_WEIGHTS_NAME = "model.safetensors"

_PROJECT_ROOT = Path(__file__).resolve().parent
_VALID_PREFER_DEVICES = ("auto", "cuda", "onnx", "cpu")


class ModelNotLoadedError(Exception):
    """Ngoại lệ phát sinh khi gọi predict() trước khi nạp xong trọng số mô hình."""


@dataclass
class ScoreResult:
    overall: float                # Thang 0.0 - 10.0
    grammar: float                # Thang 0.0 - 10.0
    vocabulary: float             # Thang 0.0 - 10.0
    coherence: float              # Thang 0.0 - 10.0
    asap_raw_score: float | None  # Điểm quy đổi thang gốc ASAP (nếu có asap_set_id)
    asap_scale: str | None        # Ví dụ: "2 - 12"
    inference_time_ms: int
    device_used: str              # "CUDA" | "ONNX-CPU" | "PyTorch-CPU"

    def format_asap_score(self) -> str:
        """Định dạng chuỗi điểm ASAP gốc gọn cho bảng/CSV (VD: '10/12' hoặc '-')."""
        if self.asap_raw_score is None or not self.asap_scale:
            return "-"
        raw_int = int(round(float(self.asap_raw_score)))
        parts = [p.strip() for p in self.asap_scale.split("-")]
        if len(parts) == 2 and parts[1].isdigit():
            return f"{raw_int}/{parts[1]}"
        return f"{raw_int} ({self.asap_scale})"


def load_asap_score_ranges(prompts_json_path: str | Path | None = None) -> dict[int, tuple[int, int]]:
    """Đọc bảng khoảng điểm gốc [raw_min, raw_max] từ `prompts_asap.json` (fallback về hằng chuẩn)."""
    candidate = Path(prompts_json_path) if prompts_json_path is not None else (_PROJECT_ROOT / "prompts_asap.json")
    if not candidate.is_file():
        return dict(ASAP_SCORE_RANGES)
    with open(candidate, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(item["asap_set_id"]): (int(item["raw_min"]), int(item["raw_max"])) for item in data}


def to_scale_10(norm_score: float, decimals: int = 1) -> float:
    """Chuyển điểm chuẩn hóa [0, 1] sang thang điểm 0–10 hiển thị cho giáo viên."""
    clipped = min(1.0, max(0.0, float(norm_score)))
    return float(np.round(clipped * 10.0, decimals=decimals))


def denormalize_asap_score(
    norm_score: float,
    asap_set_id: int,
    score_ranges: dict[int, tuple[int, int]] = ASAP_SCORE_RANGES,
) -> int:
    """Quy đổi ngược điểm chuẩn hóa [0, 1] về thang điểm nguyên gốc từng bộ đề ASAP (Mục 2.3)."""
    r_min, r_max = score_ranges[int(asap_set_id)]
    raw = int(np.round(min(1.0, max(0.0, float(norm_score))) * (r_max - r_min) + r_min))
    return max(r_min, min(r_max, raw))


def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    """GELU khớp `torch.nn.GELU(approximate='none')` (ưu tiên scipy, fallback math.erf thuần)."""
    try:
        from scipy.special import erf as sp_erf

        return 0.5 * x * (1.0 + sp_erf(x / np.sqrt(2.0)))
    except ImportError:
        vec_erf = np.vectorize(math.erf, otypes=[np.float64])
        return (0.5 * x * (1.0 + vec_erf(x / math.sqrt(2.0)))).astype(np.float32)


def _run_numpy_regression_head(
    pooled: np.ndarray,
    head_weights: dict[str, np.ndarray],
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Chạy lại chính xác lớp hồi quy Multi-Task bằng NumPy thuần (khớp `training/export_onnx.py`):
        Linear(H -> 256) -> GELU -> LayerNorm(256) -> Linear(256 -> 4) -> Sigmoid
    """
    x = pooled.astype(np.float32) @ head_weights["fc1_weight"].T + head_weights["fc1_bias"]
    x = _gelu_exact_np(x)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x = (x - mean) / np.sqrt(var + eps)
    x = x * head_weights["ln_weight"] + head_weights["ln_bias"]
    logits = x @ head_weights["fc2_weight"].T + head_weights["fc2_bias"]
    logits = np.clip(logits, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def _load_tokenizer_offline(model_dir: Path):
    """Nạp tokenizer cục bộ (ưu tiên fast tokenizer, fallback slow SentencePiece cho DeBERTa-v3)."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện 'transformers'. Vui lòng cài đặt bằng lệnh: pip install transformers sentencepiece"
        ) from exc

    try:
        return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(str(model_dir), use_fast=False, local_files_only=True)


def _build_pytorch_model(
    model_dir: Path,
    weights_path: Path,
    head_cfg: dict[str, Any],
    device_str: str,
):
    """
    Khởi tạo và nạp `DebertaV3MultiTaskRegressor` cục bộ (lazy-import PyTorch để nhánh ONNX
    không cần nạp PyTorch vào RAM).
    """
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class _MultiTaskRegressor(nn.Module):
        def __init__(
            self,
            encoder: nn.Module,
            hidden_size: int,
            head_hidden_dim: int,
            dropout: float,
            num_targets: int,
        ) -> None:
            super().__init__()
            self.encoder = encoder
            self.uses_token_type_ids = int(getattr(encoder.config, "type_vocab_size", 0)) > 0
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, head_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(head_hidden_dim),
                nn.Linear(head_hidden_dim, num_targets),
                nn.Sigmoid(),
            )

        def encode_pooled(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if self.uses_token_type_ids and token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            last_hidden = self.encoder(**kwargs).last_hidden_state
            mask_f = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
            return (last_hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.head(self.encode_pooled(input_ids, attention_mask, token_type_ids))

    enc_config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    if hasattr(enc_config, "use_cache"):
        enc_config.use_cache = False
    if hasattr(enc_config, "dtype"):
        enc_config.dtype = "float32"
    if hasattr(enc_config, "torch_dtype"):
        enc_config.torch_dtype = "float32"

    encoder = AutoModel.from_config(enc_config).float()
    if hasattr(encoder, "set_use_kernels"):
        try:
            encoder.set_use_kernels(False)
        except Exception:
            pass

    model = _MultiTaskRegressor(
        encoder=encoder,
        hidden_size=int(head_cfg.get("hidden_size", enc_config.hidden_size)),
        head_hidden_dim=int(head_cfg.get("head_hidden_dim", 256)),
        dropout=float(head_cfg.get("dropout", 0.2)),
        num_targets=int(head_cfg.get("num_targets", 4)),
    )

    if weights_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file as safetensors_load_file

        state_dict = safetensors_load_file(str(weights_path), device="cpu")
    else:
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)

    model.load_state_dict(state_dict, strict=True)
    device = torch.device(device_str)
    model.to(device)
    model.eval()
    return model, device


class EssayScorer:
    """Bộ suy luận cục bộ DeBERTa-v3 Multi-Task hỗ trợ Sliding Window cho bài luận dài."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        prefer_device: str = "auto",
        prompts_json_path: str | Path | None = None,
        onnx_num_threads: int = 0,
        chunk_batch_size: int = 8,
    ) -> None:
        pref = prefer_device.strip().lower()
        if pref not in _VALID_PREFER_DEVICES:
            raise ValueError(
                f"prefer_device không hợp lệ: '{prefer_device}'. "
                f"Chỉ chấp nhận: {', '.join(_VALID_PREFER_DEVICES)}."
            )

        self.model_dir = str(model_dir)
        self.prefer_device = pref
        self.onnx_num_threads = int(onnx_num_threads)
        self.chunk_batch_size = max(1, int(chunk_batch_size))

        self.resolved_dir: Path | None = None
        self.is_loaded: bool = False
        self.device_used: str = "UNLOADED"
        self.head_config: dict[str, Any] = {}
        self.max_length: int = 768
        self.window_size: int = 768
        self.stride: int = 384
        self.last_num_windows: int = 0

        self._score_ranges: dict[int, tuple[int, int]] = (
            load_asap_score_ranges(prompts_json_path) or dict(ASAP_SCORE_RANGES)
        )
        self._tokenizer = None
        self._ort_session = None
        self._onnx_output_names: list[str] = []
        self._head_weights: dict[str, np.ndarray] | None = None
        self._pt_model = None
        self._pt_device = None
        self._uses_token_type_ids: bool = False

    def unload(self) -> None:
        """Giải phóng phiên ONNX / mô hình PyTorch đang nạp trong bộ nhớ."""
        self._ort_session = None
        self._onnx_output_names = []
        self._head_weights = None
        self._pt_model = None
        self._pt_device = None
        self._tokenizer = None
        self.is_loaded = False
        self.device_used = "UNLOADED"
        self.last_num_windows = 0

    def get_model_info(self) -> dict[str, Any]:
        """Trả về thông tin tóm tắt trạng thái mô hình (phục vụ Tab Cài đặt & thanh trạng thái)."""
        return {
            "model_dir": str(self.resolved_dir or self.model_dir),
            "is_loaded": self.is_loaded,
            "device_used": self.device_used,
            "max_length": self.max_length,
            "window_size": self.window_size,
            "stride": self.stride,
            "has_numpy_head": self._head_weights is not None,
            "quantization": self.head_config.get("quantization"),
        }

    def _resolve_model_dir(self) -> Path:
        raw = Path(self.model_dir)
        candidates: list[Path] = [raw]
        if not raw.is_absolute():
            candidates.append(_PROJECT_ROOT / raw)
            # Nếu người dùng dùng đường dẫn mặc định nhưng lại chép bản PyTorch vào models/deberta_aes/
            if self.model_dir.replace("\\", "/").rstrip("/") == DEFAULT_MODEL_DIR:
                candidates.append(Path(FALLBACK_PYTORCH_DIR))
                candidates.append(_PROJECT_ROOT / FALLBACK_PYTORCH_DIR)

        for cand in candidates:
            if cand.is_dir():
                return cand

        raise FileNotFoundError(
            f"Không tìm thấy thư mục trọng số mô hình tại '{self.model_dir}'. "
            "Vui lòng chép thư mục trọng số đã huấn luyện (models/deberta_aes_onnx/ "
            "hoặc models/deberta_aes/) từ Colab/Kaggle vào đúng đường dẫn dự án."
        )

    @staticmethod
    def _find_onnx_file(model_dir: Path, head_cfg: dict[str, Any]) -> Path | None:
        names = [
            head_cfg.get("onnx_model_file"),
            ONNX_INT8_NAME,
            head_cfg.get("onnx_fp32_file"),
            ONNX_FP32_NAME,
        ]
        for name in names:
            if name and (model_dir / str(name)).is_file():
                return model_dir / str(name)
        return None

    @staticmethod
    def _find_pytorch_file(model_dir: Path, head_cfg: dict[str, Any]) -> Path | None:
        if not (model_dir / "config.json").is_file() or not (model_dir / AES_HEAD_CONFIG_NAME).is_file():
            return None
        names = [head_cfg.get("weights_file"), PYTORCH_WEIGHTS_NAME, "pytorch_model.bin"]
        for name in names:
            if name and (model_dir / str(name)).is_file():
                return model_dir / str(name)
        return None

    def _load_onnx_backend(self, model_dir: Path, onnx_path: Path, head_cfg: dict[str, Any]) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "Thiếu thư viện 'onnxruntime' để chạy mô hình ONNX. "
                "Vui lòng cài đặt bằng lệnh: pip install onnxruntime"
            ) from exc

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.onnx_num_threads > 0:
            opts.intra_op_num_threads = self.onnx_num_threads

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        head_weights: dict[str, np.ndarray] | None = None
        npz_name = head_cfg.get("head_weights_npz", HEAD_WEIGHTS_NPZ_NAME)
        npz_path = model_dir / str(npz_name)
        if npz_path.is_file():
            with np.load(npz_path) as hw:
                head_weights = {k: hw[k].astype(np.float32, copy=True) for k in hw.files}

        self._ort_session = session
        self._onnx_output_names = [o.name for o in session.get_outputs()]
        self._head_weights = head_weights
        self._uses_token_type_ids = False
        self.device_used = "ONNX-CPU"

    def _load_pytorch_backend(
        self,
        model_dir: Path,
        weights_path: Path,
        head_cfg: dict[str, Any],
        device_str: str,
    ) -> None:
        model, device = _build_pytorch_model(model_dir, weights_path, head_cfg, device_str)
        self._pt_model = model
        self._pt_device = device
        self._uses_token_type_ids = bool(model.uses_token_type_ids)
        self.device_used = "CUDA" if device.type == "cuda" else "PyTorch-CPU"

    @staticmethod
    def _is_cuda_available() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except ImportError:
            return False

    def load(self) -> None:
        """Nạp tokenizer và trọng số cục bộ (ưu tiên CUDA -> ONNX-CPU -> PyTorch-CPU)."""
        self.unload()
        model_dir = self._resolve_model_dir()

        head_cfg: dict[str, Any] = {}
        cfg_path = model_dir / AES_HEAD_CONFIG_NAME
        if cfg_path.is_file():
            with open(cfg_path, "r", encoding="utf-8") as f:
                head_cfg = json.load(f)

        onnx_path = self._find_onnx_file(model_dir, head_cfg)
        pt_path = self._find_pytorch_file(model_dir, head_cfg)
        if onnx_path is None and pt_path is None:
            raise FileNotFoundError(
                f"Thư mục '{model_dir}' không chứa tệp trọng số hợp lệ. "
                f"Cần '{ONNX_INT8_NAME}' (ONNX) hoặc cặp '{PYTORCH_WEIGHTS_NAME}' + "
                f"'config.json' + '{AES_HEAD_CONFIG_NAME}' (PyTorch)."
            )

        self.head_config = head_cfg
        self.max_length = max(64, int(head_cfg.get("max_length", 768)))
        # Tôn trọng max_position_embeddings đối với kiến trúc vị trí tuyệt đối (không phải DeBERTa-v2/v3)
        enc_cfg_path = model_dir / "config.json"
        if enc_cfg_path.is_file():
            try:
                with open(enc_cfg_path, "r", encoding="utf-8") as f:
                    enc_meta = json.load(f)
                model_type = str(enc_meta.get("model_type", "")).lower()
                max_pos = enc_meta.get("max_position_embeddings")
                if max_pos and "deberta" not in model_type:
                    self.max_length = min(self.max_length, int(max_pos))
            except (OSError, ValueError):
                pass

        self.window_size = self.max_length
        self.stride = max(32, self.window_size // 2)

        if self.prefer_device == "cuda":
            if pt_path is None:
                raise FileNotFoundError(
                    f"Chế độ CUDA cần bundle PyTorch ('{PYTORCH_WEIGHTS_NAME}') trong '{model_dir}'."
                )
            if not self._is_cuda_available():
                raise RuntimeError("Không phát hiện GPU NVIDIA CUDA khả dụng trên máy.")
            self._load_pytorch_backend(model_dir, pt_path, head_cfg, "cuda")
        elif self.prefer_device == "onnx":
            if onnx_path is None:
                raise FileNotFoundError(
                    f"Chế độ ONNX cần tệp '{ONNX_INT8_NAME}' hoặc '{ONNX_FP32_NAME}' trong '{model_dir}'."
                )
            self._load_onnx_backend(model_dir, onnx_path, head_cfg)
        elif self.prefer_device == "cpu":
            if pt_path is None:
                raise FileNotFoundError(
                    f"Chế độ PyTorch-CPU cần bundle PyTorch ('{PYTORCH_WEIGHTS_NAME}') trong '{model_dir}'."
                )
            self._load_pytorch_backend(model_dir, pt_path, head_cfg, "cpu")
        else:
            # auto: CUDA (nếu có PyTorch + GPU) -> ONNX-CPU (không import PyTorch) -> PyTorch-CPU
            if pt_path is not None and self._is_cuda_available():
                self._load_pytorch_backend(model_dir, pt_path, head_cfg, "cuda")
            elif onnx_path is not None:
                self._load_onnx_backend(model_dir, onnx_path, head_cfg)
            else:
                assert pt_path is not None
                self._load_pytorch_backend(model_dir, pt_path, head_cfg, "cpu")

        self._tokenizer = _load_tokenizer_offline(model_dir)
        self.resolved_dir = model_dir
        self.is_loaded = True

    def _encode_inputs(
        self,
        prompt_text: str,
        essay_text: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """
        Tạo ma trận (input_ids, attention_mask, token_type_ids) dạng int64.
        - Nếu tổng token <= max_length: trả về 1 chuỗi duy nhất.
        - Nếu dài hơn: tách thành các cửa sổ chồng lấn (window, stride), giữ nguyên phần `Prompt:`.
        """
        tok = self._tokenizer
        assert tok is not None

        clean_prompt = (prompt_text or "").strip() or DEFAULT_PROMPT_TEXT
        clean_essay = essay_text.strip()
        prompt_str = f"Prompt: {clean_prompt}"
        essay_str = f"Essay: {clean_essay}"

        # Tạm nâng `model_max_length` khi đo độ dài chuỗi để transformers không in cảnh báo giả
        # (chúng ta sẽ tự cắt theo `max_length` / Sliding Window ngay bên dưới).
        prev_model_max_len = getattr(tok, "model_max_length", None)
        try:
            if prev_model_max_len is not None and prev_model_max_len < 1_000_000:
                tok.model_max_length = 1_000_000
            prompt_ids: list[int] = tok(
                prompt_str,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["input_ids"]
            essay_ids: list[int] = tok(
                essay_str,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["input_ids"]
        finally:
            if prev_model_max_len is not None:
                tok.model_max_length = prev_model_max_len

        cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
        sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        special_count = (1 if cls_id is not None else 0) + (2 if sep_id is not None else 0)

        if len(prompt_ids) + len(essay_ids) + special_count <= self.max_length:
            enc = tok(
                prompt_str,
                essay_str,
                truncation="only_second",
                max_length=self.max_length,
                return_attention_mask=True,
                return_token_type_ids=self._uses_token_type_ids,
                return_tensors="np",
            )
            ids_np = np.asarray(enc["input_ids"], dtype=np.int64)
            mask_np = np.asarray(enc["attention_mask"], dtype=np.int64)
            tti_np = (
                np.asarray(enc["token_type_ids"], dtype=np.int64)
                if self._uses_token_type_ids and "token_type_ids" in enc
                else None
            )
            return ids_np, mask_np, tti_np

        # Sliding Window căn lề phải đủ độ dài (tránh tạo đoạn cụt ở cửa sổ cuối làm tụt điểm bài dài)
        window = self.window_size
        prompt_budget = min(len(prompt_ids), max(32, window // 3))
        prompt_slice = prompt_ids[:prompt_budget]
        essay_chunk_size = max(32, window - prompt_budget - special_count)
        step_size = max(16, min(self.stride, essay_chunk_size))

        prefix = ([cls_id] if cls_id is not None else []) + prompt_slice + ([sep_id] if sep_id is not None else [])
        suffix = [sep_id] if sep_id is not None else []

        if len(essay_ids) <= essay_chunk_size:
            starts = [0]
        else:
            last_start = len(essay_ids) - essay_chunk_size
            starts = list(range(0, last_start, step_size))
            if not starts or starts[-1] != last_start:
                starts.append(last_start)

        win_seqs: list[list[int]] = []
        win_ttis: list[list[int]] = []
        for s in starts:
            chunk = essay_ids[s:s + essay_chunk_size]
            seq = (prefix + chunk + suffix)[:window]
            win_seqs.append(seq)
            if self._uses_token_type_ids:
                seg_a = min(len(prefix), len(seq))
                seg_b = len(seq) - seg_a
                win_ttis.append([0] * seg_a + [1] * seg_b)

        pad_to = max(len(s) for s in win_seqs)
        num_win = len(win_seqs)
        ids_np = np.full((num_win, pad_to), int(pad_id), dtype=np.int64)
        mask_np = np.zeros((num_win, pad_to), dtype=np.int64)
        tti_np = np.zeros((num_win, pad_to), dtype=np.int64) if self._uses_token_type_ids else None

        for i, seq in enumerate(win_seqs):
            ids_np[i, :len(seq)] = seq
            mask_np[i, :len(seq)] = 1
            if tti_np is not None:
                tti_np[i, :len(seq)] = win_ttis[i]

        return ids_np, mask_np, tti_np

    def _infer_onnx(self, ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        sess = self._ort_session
        assert sess is not None
        num_windows = ids_np.shape[0]
        score_out = "scores" if "scores" in self._onnx_output_names else self._onnx_output_names[0]

        if num_windows == 1:
            (scores,) = sess.run([score_out], {"input_ids": ids_np, "attention_mask": mask_np})
            return np.asarray(scores[0], dtype=np.float32)

        use_pooled_head = "pooled" in self._onnx_output_names and self._head_weights is not None
        if use_pooled_head:
            assert self._head_weights is not None
            pooled_chunks: list[np.ndarray] = []
            for start in range(0, num_windows, self.chunk_batch_size):
                end = start + self.chunk_batch_size
                (pooled,) = sess.run(
                    ["pooled"],
                    {"input_ids": ids_np[start:end], "attention_mask": mask_np[start:end]},
                )
                pooled_chunks.append(np.asarray(pooled, dtype=np.float32))
            mean_pooled = np.vstack(pooled_chunks).mean(axis=0, keepdims=True)
            return _run_numpy_regression_head(mean_pooled, self._head_weights)[0]

        # Fallback nếu tệp ONNX tùy chỉnh không kèm `head_weights.npz` hoặc đầu ra `pooled`
        score_chunks: list[np.ndarray] = []
        for start in range(0, num_windows, self.chunk_batch_size):
            end = start + self.chunk_batch_size
            (scores,) = sess.run(
                [score_out],
                {"input_ids": ids_np[start:end], "attention_mask": mask_np[start:end]},
            )
            score_chunks.append(np.asarray(scores, dtype=np.float32))
        return np.vstack(score_chunks).mean(axis=0)

    def _infer_pytorch(
        self,
        ids_np: np.ndarray,
        mask_np: np.ndarray,
        tti_np: np.ndarray | None,
    ) -> np.ndarray:
        import torch

        model = self._pt_model
        device = self._pt_device
        assert model is not None and device is not None
        num_windows = ids_np.shape[0]

        with torch.no_grad():
            if num_windows == 1:
                ids_t = torch.from_numpy(ids_np).to(device)
                mask_t = torch.from_numpy(mask_np).to(device)
                tti_t = torch.from_numpy(tti_np).to(device) if tti_np is not None else None
                out = model(ids_t, mask_t, token_type_ids=tti_t)
                return out.float().cpu().numpy()[0]

            pooled_chunks = []
            for start in range(0, num_windows, self.chunk_batch_size):
                end = start + self.chunk_batch_size
                ids_t = torch.from_numpy(ids_np[start:end]).to(device)
                mask_t = torch.from_numpy(mask_np[start:end]).to(device)
                tti_t = torch.from_numpy(tti_np[start:end]).to(device) if tti_np is not None else None
                pooled_chunks.append(model.encode_pooled(ids_t, mask_t, token_type_ids=tti_t))

            mean_pooled = torch.cat(pooled_chunks, dim=0).mean(dim=0, keepdim=True)
            scores = model.head(mean_pooled)
            return scores.float().cpu().numpy()[0]

    def predict(
        self,
        essay_text: str,
        prompt_text: str = DEFAULT_PROMPT_TEXT,
        asap_set_id: int | None = None,
    ) -> ScoreResult:
        """Dự đoán 4 điểm thành phần (0–10) và quy đổi điểm gốc ASAP nếu thuộc 1 trong 8 bộ đề."""
        if not self.is_loaded:
            raise ModelNotLoadedError(
                "Mô hình chấm điểm chưa được nạp. Vui lòng gọi scorer.load() trước khi chấm bài."
            )

        if not essay_text or not essay_text.strip():
            raise ValueError("Nội dung bài luận không được để trống.")

        if asap_set_id is not None and int(asap_set_id) not in self._score_ranges:
            valid_ids = ", ".join(str(k) for k in sorted(self._score_ranges))
            raise ValueError(f"asap_set_id không hợp lệ: {asap_set_id} (cần thuộc {valid_ids}).")

        t0 = time.perf_counter()
        ids_np, mask_np, tti_np = self._encode_inputs(prompt_text, essay_text)
        self.last_num_windows = int(ids_np.shape[0])

        if self.device_used == "ONNX-CPU":
            raw_norm = self._infer_onnx(ids_np, mask_np)
        else:
            raw_norm = self._infer_pytorch(ids_np, mask_np, tti_np)

        norm_scores = np.clip(np.asarray(raw_norm, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if norm_scores.size != 4:
            raise RuntimeError(f"Mô hình trả về {norm_scores.size} đầu ra thay vì 4 tiêu chí chuẩn.")

        overall_10 = float(to_scale_10(float(norm_scores[0]), decimals=1))
        grammar_10 = float(to_scale_10(float(norm_scores[1]), decimals=1))
        vocab_10 = float(to_scale_10(float(norm_scores[2]), decimals=1))
        coherence_10 = float(to_scale_10(float(norm_scores[3]), decimals=1))

        asap_raw_score: float | None = None
        asap_scale: str | None = None
        if asap_set_id is not None:
            sid = int(asap_set_id)
            r_min, r_max = self._score_ranges[sid]
            asap_raw_score = int(denormalize_asap_score(float(norm_scores[0]), sid, self._score_ranges))
            asap_scale = f"{r_min} - {r_max}"

        elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))

        return ScoreResult(
            overall=overall_10,
            grammar=grammar_10,
            vocabulary=vocab_10,
            coherence=coherence_10,
            asap_raw_score=asap_raw_score,
            asap_scale=asap_scale,
            inference_time_ms=elapsed_ms,
            device_used=self.device_used,
        )
