"""
training/03_train_deberta_v3.py — Fine-tune microsoft/deberta-v3-base Multi-Task (5-Fold CV & LOPO).

Tính năng đầy đủ theo docs/SYSTEM_SPECIFICATION.md (Mục 2.4, 3.2, 3.5) & docs/taskboard.md (T3.1–T3.4):
- Kiến trúc `DebertaV3MultiTaskRegressor`:
    Backbone (`microsoft/deberta-v3-base`, hidden=768)
    -> Attention-Masked Mean Pooling
    -> Dropout(0.2) -> Linear(768->256) -> GELU -> LayerNorm(256) -> Linear(256->4) -> Sigmoid
- Định dạng đầu vào Cross-Prompt: `[CLS] Prompt: <prompt_text> [SEP] Essay: <essay_clean> [SEP]`
  với `truncation="only_second"`, `max_length = 768` (bao phủ ~94.7% bài luận ASAP).
- Hàm mất mát: `WeightedMaskedMultiTaskLoss` (Weighted Masked Smooth L1 + alpha * Batch Pearson Loss).
- Tối ưu GPU (chạy mượt từ RTX 3050 4GB đến Colab T4 16GB / Kaggle P100-T4 / A100):
    + Mixed Precision `--precision {auto,fp16,bf16,fp32}` (`auto` ưu tiên `bf16` trên Ampere+, `fp16` trên T4/P100)
    + Activation/Gradient Checkpointing (`use_reentrant=False`) + Gradient Accumulation
    + `LengthGroupedBatchSampler` + Dynamic Padding (bội số 8 cho Tensor Cores)
    + Differential LR (`backbone=2e-5`, `head=1e-4`), `AdamW` (`weight_decay=0.01`), Cosine Warmup `10%`
    + Tự động lưu & khôi phục checkpoint nguyên tử sau từng epoch (`_resume_*.pt`, tự xóa khi xong fold)
- 3 chế độ chạy CLI:
    1. `--mode cv`             : Huấn luyện 5-Fold Stratified CV (`T3.2`), tự lưu `best_overall/` (`.safetensors` + tokenizer)
                                 và tự sinh bảng phân tích lỗi `error_analysis_top20.csv` (`T3.4`).
    2. `--mode lopo`           : Đánh giá Cross-Prompt Leave-One-Prompt-Out (`T3.3`, 8 tập — zero leakage đề test).
    3. `--mode error-analysis` : Xuất lại bảng top bài sai số lớn nhất từ bất kỳ tệp OOF CSV nào.

Ví dụ chạy trên Google Colab / Kaggle GPU:
    # T3.2 — 5-Fold Stratified CV (lưu thẳng vào Google Drive để an toàn khi ngắt phiên)
    python training/03_train_deberta_v3.py --mode cv --folds 0 1 2 3 4 --max-length 768 --epochs 4 \\
        --batch-size 4 --grad-accum 4 --eval-batch-size 16 \\
        --output-dir /content/drive/MyDrive/TTNT_AES/deberta_cv

    # T3.3 — Cross-Prompt LOPO (8 bộ đề giữ lại)
    python training/03_train_deberta_v3.py --mode lopo --lopo-sets 1 2 3 4 5 6 7 8 --max-length 768 --epochs 4 \\
        --batch-size 4 --grad-accum 4 --eval-batch-size 16 \\
        --output-dir /content/drive/MyDrive/TTNT_AES/deberta_lopo

Taskboard: T3.1 [P0] ([@Dev]) — mở khóa thực thi cho T3.2, T3.3, T3.4 ([@Data])
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

# Đảm bảo import được package `training` dù chạy từ thư mục gốc hay thư mục `training/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.losses_and_metrics import (
    TARGET_NAMES,
    WeightedMaskedMultiTaskLoss,
    denormalize_asap_score,
    evaluate_predictions,
    format_metrics_summary,
    load_asap_score_ranges,
)

TARGET_COLS = [f"y_{name}" for name in TARGET_NAMES]
WEIGHT_COLS = [f"w_{name}" for name in TARGET_NAMES]

AES_HEAD_CONFIG_NAME = "aes_head_config.json"
MODEL_WEIGHTS_NAME = "model.safetensors"
DEFAULT_BACKBONE = "microsoft/deberta-v3-base"


# =============================================================================
# 1. KIẾN TRÚC MÔ HÌNH & ĐÓNG GÓI BUNDLE (DÙNG CHUNG CHO TRAIN / ONNX / SCORER)
# =============================================================================

def _from_pretrained_offline_safe_kwargs(model_name_or_path: str | Path) -> dict[str, Any]:
    """Tắt `use_kernels` tự động của transformers 5.x và bật `local_files_only` khi là thư mục cục bộ."""
    kwargs: dict[str, Any] = {}
    if "use_kernels" in inspect.signature(AutoModel.from_pretrained).parameters:
        kwargs["use_kernels"] = False
    if Path(str(model_name_or_path)).exists():
        kwargs["local_files_only"] = True
    return kwargs


def _disable_hub_kernels(encoder: nn.Module) -> None:
    if hasattr(encoder, "set_use_kernels"):
        try:
            encoder.set_use_kernels(False)
        except Exception:
            pass


def _enable_checkpointing_safe(encoder: nn.Module) -> None:
    """Bật activation/gradient checkpointing tương thích cả transformers 4.x và 5.x (dùng use_reentrant=False)."""
    if hasattr(encoder, "config") and hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False

    if hasattr(encoder, "activation_checkpointing_enable"):
        fn = encoder.activation_checkpointing_enable
    elif hasattr(encoder, "gradient_checkpointing_enable"):
        fn = encoder.gradient_checkpointing_enable
    else:
        return

    sig = inspect.signature(fn).parameters
    if "gradient_checkpointing_kwargs" in sig:
        fn(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        fn()


def load_tokenizer_safe(model_name_or_path: str | Path):
    """Nạp tokenizer DeBERTa-v3 an toàn (ưu tiên fast tokenizer, fallback slow SentencePiece nếu cần)."""
    is_local = Path(str(model_name_or_path)).exists()
    common_kwargs: dict[str, Any] = {"local_files_only": True} if is_local else {}
    try:
        return AutoTokenizer.from_pretrained(str(model_name_or_path), **common_kwargs)
    except Exception:
        return AutoTokenizer.from_pretrained(str(model_name_or_path), use_fast=False, **common_kwargs)


class DebertaV3MultiTaskRegressor(nn.Module):
    """
    Mô hình chấm luận đa tiêu chí theo Mục 3.2 của docs/SYSTEM_SPECIFICATION.md:
        Backbone (DeBERTa-v3-base) -> Attention-Masked Mean Pooling
        -> Dropout(0.2) -> Linear(H, 256) -> GELU -> LayerNorm(256) -> Linear(256, 4) -> Sigmoid
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int | None = None,
        head_hidden_dim: int = 256,
        dropout: float = 0.2,
        num_targets: int = len(TARGET_NAMES),
    ) -> None:
        super().__init__()
        self.encoder = encoder
        _disable_hub_kernels(self.encoder)
        enc_hidden = int(hidden_size if hidden_size is not None else self.encoder.config.hidden_size)
        self.hidden_size = enc_hidden
        self.head_hidden_dim = int(head_hidden_dim)
        self.dropout = float(dropout)
        self.num_targets = int(num_targets)
        self.uses_token_type_ids = int(getattr(self.encoder.config, "type_vocab_size", 0)) > 0

        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.head_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.head_hidden_dim),
            nn.Linear(self.head_hidden_dim, self.num_targets),
            nn.Sigmoid(),
        )

    @classmethod
    def from_pretrained_backbone(
        cls,
        backbone_name_or_path: str | Path,
        enable_checkpointing: bool = True,
        head_hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> "DebertaV3MultiTaskRegressor":
        kwargs = _from_pretrained_offline_safe_kwargs(backbone_name_or_path)
        sig = inspect.signature(AutoModel.from_pretrained).parameters
        if "dtype" in sig:
            kwargs["dtype"] = torch.float32
        elif "torch_dtype" in sig:
            kwargs["torch_dtype"] = torch.float32
        # Ép FP32 master weights để tránh transformers 5.x tự nạp checkpoint fp16 gây underflow khi train AMP
        encoder = AutoModel.from_pretrained(str(backbone_name_or_path), **kwargs).float()
        if enable_checkpointing:
            _enable_checkpointing_safe(encoder)
        return cls(encoder=encoder, head_hidden_dim=head_hidden_dim, dropout=dropout)

    def encode_pooled(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Trả về vector biểu diễn (B, H) sau Attention-Masked Mean Pooling trên tầng cuối."""
        enc_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self.uses_token_type_ids and token_type_ids is not None:
            enc_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**enc_kwargs)
        last_hidden = outputs.last_hidden_state  # (B, L, H)
        mask_f = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
        return (last_hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        return_pooled: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        pooled = self.encode_pooled(input_ids, attention_mask, token_type_ids=token_type_ids)
        scores = self.head(pooled)
        if return_pooled:
            return scores, pooled
        return scores


def save_model_bundle(
    model: DebertaV3MultiTaskRegressor,
    tokenizer,
    save_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Lưu trọn gói checkpoint chuẩn (`model.safetensors`, `config.json`, `aes_head_config.json`, tokenizer)
    để `training/export_onnx.py` và `scorer.py` nạp lại hoàn toàn offline mà không cần tải lại backbone.
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lưu config backbone (đồng bộ dtype=float32 để transformers 5.x không khởi tạo nhầm Half) & tokenizer
    if hasattr(model.encoder.config, "dtype"):
        model.encoder.config.dtype = "float32"
    if hasattr(model.encoder.config, "torch_dtype"):
        model.encoder.config.torch_dtype = "float32"
    model.encoder.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # Lưu toàn bộ state_dict sang safetensors (contiguous tensor trên CPU, định dạng FP32 chuẩn)
    state_dict_cpu = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(state_dict_cpu, str(out_dir / MODEL_WEIGHTS_NAME))

    # Lưu metadata cấu hình head & kết quả huấn luyện
    head_cfg: dict[str, Any] = {
        "architecture": "DebertaV3MultiTaskRegressor",
        "hidden_size": model.hidden_size,
        "head_hidden_dim": model.head_hidden_dim,
        "dropout": model.dropout,
        "num_targets": model.num_targets,
        "target_names": list(TARGET_NAMES),
        "uses_token_type_ids": model.uses_token_type_ids,
        "weights_file": MODEL_WEIGHTS_NAME,
    }
    if metadata:
        head_cfg.update(metadata)
    with open(out_dir / AES_HEAD_CONFIG_NAME, "w", encoding="utf-8") as f:
        json.dump(head_cfg, f, ensure_ascii=False, indent=2)

    return out_dir


def load_model_bundle(
    bundle_dir: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[DebertaV3MultiTaskRegressor, Any, dict[str, Any]]:
    """Nạp lại `DebertaV3MultiTaskRegressor` + tokenizer hoàn toàn offline từ thư mục bundle."""
    bdir = Path(bundle_dir)
    cfg_path = bdir / AES_HEAD_CONFIG_NAME
    if not cfg_path.exists():
        raise FileNotFoundError(f"Thiếu tệp cấu hình head: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        head_cfg = json.load(f)

    enc_config = AutoConfig.from_pretrained(str(bdir), local_files_only=True)
    # Tắt use_cache và ép float32 trước khi khởi tạo encoder từ config (tránh transformers 5.x tạo encoder Half)
    if hasattr(enc_config, "use_cache"):
        enc_config.use_cache = False
    if hasattr(enc_config, "dtype"):
        enc_config.dtype = "float32"
    if hasattr(enc_config, "torch_dtype"):
        enc_config.torch_dtype = "float32"
    encoder = AutoModel.from_config(enc_config).float()
    model = DebertaV3MultiTaskRegressor(
        encoder=encoder,
        hidden_size=int(head_cfg["hidden_size"]),
        head_hidden_dim=int(head_cfg.get("head_hidden_dim", 256)),
        dropout=float(head_cfg.get("dropout", 0.2)),
        num_targets=int(head_cfg.get("num_targets", len(TARGET_NAMES))),
    )

    weights_path = bdir / head_cfg.get("weights_file", MODEL_WEIGHTS_NAME)
    if weights_path.suffix == ".safetensors":
        state_dict = safetensors_load_file(str(weights_path), device="cpu")
    else:
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    tokenizer = load_tokenizer_safe(bdir)
    return model, tokenizer, head_cfg


# =============================================================================
# 2. DATASET, DYNAMIC PADDING & SLIDING WINDOW ĐÁNH GIÁ
# =============================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EssayMultiTaskDataset(Dataset):
    """Tokenize sẵn cặp (Prompt, Essay) với truncation='only_second' để không bao giờ cắt mất đề bài."""

    def __init__(
        self,
        tokenizer,
        prompts: list[str],
        essays: list[str],
        targets: np.ndarray,
        weights: np.ndarray,
        max_length: int = 768,
        include_token_type_ids: bool = False,
    ) -> None:
        encoded = tokenizer(
            [f"Prompt: {p}" for p in prompts],
            [f"Essay: {e}" for e in essays],
            truncation="only_second",
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
            return_token_type_ids=include_token_type_ids,
        )
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        self.token_type_ids = encoded.get("token_type_ids") if include_token_type_ids else None
        self.targets = targets.astype(np.float32)
        self.weights = weights.astype(np.float32)

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "targets": self.targets[idx],
            "weights": self.weights[idx],
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        return item


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Gom nhóm bài có độ dài tương đương vào cùng micro-batch (kèm nhiễu ngẫu nhiên) rồi xáo trộn thứ tự batch."""

    def __init__(self, lengths: list[int], batch_size: int, base_seed: int, jitter: float = 40.0) -> None:
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.batch_size = int(batch_size)
        self.base_seed = int(base_seed)
        self.jitter = float(jitter)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.base_seed + self.epoch * 997)
        noisy = self.lengths + rng.uniform(-self.jitter, self.jitter, size=len(self.lengths))
        order = np.argsort(noisy)
        batches = [order[i:i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_dynamic_pad_collate(pad_token_id: int, max_length: int):
    """Tạo collate_fn đệm động theo chuỗi dài nhất trong batch (làm tròn bội số 8 cho Tensor Cores)."""
    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        longest = max(len(x["input_ids"]) for x in batch)
        pad_to = min(max_length, max(8, ((longest + 7) // 8) * 8))
        bsz = len(batch)

        input_ids = torch.full((bsz, pad_to), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, pad_to), dtype=torch.long)
        has_tti = "token_type_ids" in batch[0]
        token_type_ids = torch.zeros((bsz, pad_to), dtype=torch.long) if has_tti else None

        for i, item in enumerate(batch):
            seq_len = min(len(item["input_ids"]), pad_to)
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"][:seq_len], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(item["attention_mask"][:seq_len], dtype=torch.long)
            if token_type_ids is not None:
                token_type_ids[i, :seq_len] = torch.tensor(item["token_type_ids"][:seq_len], dtype=torch.long)

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "targets": torch.tensor(np.stack([x["targets"] for x in batch]), dtype=torch.float32),
            "weights": torch.tensor(np.stack([x["weights"] for x in batch]), dtype=torch.float32),
        }
        if token_type_ids is not None:
            out["token_type_ids"] = token_type_ids
        return out

    return _collate


def resolve_amp_dtype(precision: str, device: torch.device) -> tuple[bool, torch.dtype | None, bool]:
    """Trả về (amp_enabled, amp_dtype, use_grad_scaler) tương thích GPU Turing/Ampere/Hopper & CPU."""
    if device.type != "cuda" or precision == "fp32":
        return False, None, False
    if precision == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        print("  [Cảnh báo] GPU không hỗ trợ bf16, tự động chuyển sang fp16.", flush=True)
        return True, torch.float16, True
    if precision == "fp16":
        return True, torch.float16, True
    # precision == "auto": ưu tiên bf16 trên Ampere+ (RTX 30xx/40xx/L4/A100) để tránh tràn số DeBERTa-v3
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def predict_loader(
    model: DebertaV3MultiTaskRegressor,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> np.ndarray:
    """Suy luận trên DataLoader trả về mảng (N, 4) chuẩn hóa [0, 1]."""
    model.eval()
    chunks: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        tti = batch.get("token_type_ids")
        if tti is not None:
            tti = tti.to(device, non_blocking=True)
        if amp_enabled and amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tti)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tti)
        chunks.append(out.float().cpu().numpy())
    return np.clip(np.vstack(chunks), 0.0, 1.0)


@torch.no_grad()
def predict_single_sliding_window(
    model: DebertaV3MultiTaskRegressor,
    tokenizer,
    prompt_text: str,
    essay_text: str,
    device: torch.device,
    max_length: int = 768,
    window: int = 768,
    stride: int = 384,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """
    Suy luận Sliding Window + Mean Pooling cho bài luận dài > max_length tokens (Mục 2.4 đặc tả):
    giữ nguyên phần `Prompt:` ở mỗi cửa sổ, trượt trên phần `Essay:` bằng các cửa sổ **đủ độ dài
    căn lề phải** (cửa sổ cuối neo tại `len(essay_ids) - essay_chunk_size` để không tạo đoạn cụt
    kéo tụt điểm bài dài), rồi trung bình vector biểu diễn trước khi đưa qua regression head.
    """
    model.eval()
    prev_max = getattr(tokenizer, "model_max_length", None)
    try:
        if prev_max is not None and prev_max < 1_000_000:
            tokenizer.model_max_length = 1_000_000
        prompt_ids = tokenizer(f"Prompt: {prompt_text}", add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        essay_ids = tokenizer(f"Essay: {essay_text}", add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    finally:
        if prev_max is not None:
            tokenizer.model_max_length = prev_max

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    special_count = (1 if cls_id is not None else 0) + (2 if sep_id is not None else 0)
    if len(prompt_ids) + len(essay_ids) + special_count <= max_length:
        enc = tokenizer(
            f"Prompt: {prompt_text}",
            f"Essay: {essay_text}",
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        if amp_enabled and amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                scores = model(ids, mask)
        else:
            scores = model(ids, mask)
        return np.clip(scores.float().cpu().numpy()[0], 0.0, 1.0)

    # Cắt cửa sổ chồng lấn đủ độ dài (căn lề phải ở cửa sổ cuối để tránh tạo đoạn cụt)
    prompt_budget = min(len(prompt_ids), max(32, window // 3))
    prompt_slice = prompt_ids[:prompt_budget]
    essay_chunk_size = max(32, window - prompt_budget - special_count)
    step_size = max(16, min(stride, essay_chunk_size))

    prefix = ([cls_id] if cls_id is not None else []) + prompt_slice + ([sep_id] if sep_id is not None else [])
    suffix = [sep_id] if sep_id is not None else []

    if len(essay_ids) <= essay_chunk_size:
        starts = [0]
    else:
        last_start = len(essay_ids) - essay_chunk_size
        starts = list(range(0, last_start, step_size))
        if not starts or starts[-1] != last_start:
            starts.append(last_start)

    win_seqs: list[list[int]] = [
        (prefix + essay_ids[s:s + essay_chunk_size] + suffix)[:window] for s in starts
    ]

    pad_to = max(len(s) for s in win_seqs)
    ids_t = torch.full((len(win_seqs), pad_to), pad_id, dtype=torch.long, device=device)
    mask_t = torch.zeros((len(win_seqs), pad_to), dtype=torch.long, device=device)
    for i, s in enumerate(win_seqs):
        ids_t[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask_t[i, :len(s)] = 1

    if amp_enabled and amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            pooled = model.encode_pooled(ids_t, mask_t)
            mean_pooled = pooled.mean(dim=0, keepdim=True)
            scores = model.head(mean_pooled)
    else:
        pooled = model.encode_pooled(ids_t, mask_t)
        mean_pooled = pooled.mean(dim=0, keepdim=True)
        scores = model.head(mean_pooled)

    return np.clip(scores.float().cpu().numpy()[0], 0.0, 1.0)


def _atomic_torch_save(obj: Any, target_path: Path) -> None:
    """Ghi checkpoint an toàn qua tệp `.tmp` rồi đổi tên để tránh hỏng file nếu bị ngắt điện/Colab."""
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


# =============================================================================
# 3. VÒNG LẶP HUẤN LUYỆN 1 SPLIT (DÙNG CHUNG CHO CẢ 5-FOLD CV & LOPO)
# =============================================================================

def train_single_split(
    split_tag: str,
    df: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    test_idx: np.ndarray | None,
    tokenizer,
    output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    score_ranges: dict[int, tuple[int, int]],
    save_split_bundle: bool,
    split_seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Huấn luyện 1 split (1 fold của CV hoặc 1 tập held-out của LOPO), có tự động resume sau từng epoch.
    Trả về: (split_summary_dict, eval_preds_for_target_idx).
      - Nếu `test_idx is None` (chế độ CV): trả về dự đoán OOF trên `va_idx`.
      - Nếu `test_idx is not None` (chế độ LOPO): chọn checkpoint tốt nhất theo `va_idx` (Early Stopping),
        sau đó suy luận và trả về dự đoán trên `test_idx` (đề bài chưa từng thấy).
    """
    eval_idx = va_idx if test_idx is None else test_idx
    oof_path = output_dir / f"{split_tag}_oof.csv"
    metrics_path = output_dir / f"{split_tag}_metrics.json"
    bundle_dir = output_dir / "checkpoints" / split_tag
    resume_ckpt_path = output_dir / f"_resume_{split_tag}.pt"
    best_tmp_state_path = output_dir / f"_best_state_{split_tag}.pt"

    # Phục hồi ngay nếu split đã hoàn tất trước đó
    if (not args.no_resume) and args.max_samples_per_fold is None and oof_path.exists() and metrics_path.exists():
        df_saved = pd.read_csv(oof_path)
        if len(df_saved) == len(eval_idx):
            with open(metrics_path, "r", encoding="utf-8") as f:
                saved_meta = json.load(f)
            saved_preds = df_saved[[f"pred_{t}" for t in TARGET_NAMES]].to_numpy(dtype=np.float64)
            print(
                f"\n--- {split_tag}: Đã nạp kết quả lưu sẵn (resume) | "
                f"Mean QWK={saved_meta['mean_qwk']:.4f} | RMSE10={saved_meta['overall_rmse_10']:.4f} ---",
                flush=True,
            )
            return saved_meta, saved_preds

    seed_everything(split_seed)
    split_start = time.perf_counter()
    amp_enabled, amp_dtype, use_scaler = resolve_amp_dtype(args.precision, device)

    print(
        f"\n=== [{split_tag}] Train={len(tr_idx):,} | Val={len(va_idx):,}"
        + (f" | Test(unseen)={len(test_idx):,}" if test_idx is not None else "")
        + f" | amp={amp_dtype if amp_enabled else 'fp32'} ===",
        flush=True,
    )

    model = DebertaV3MultiTaskRegressor.from_pretrained_backbone(
        args.model_name,
        enable_checkpointing=not args.no_grad_checkpointing,
        dropout=args.dropout,
    ).to(device)
    if args.freeze_word_embeddings:
        emb = getattr(getattr(model.encoder, "embeddings", None), "word_embeddings", None)
        if emb is not None:
            emb.requires_grad_(False)
            print("  -> Đã đóng băng word_embeddings (giữ nguyên toàn bộ 12 tầng Transformer + head được huấn luyện).", flush=True)
    include_tti = model.uses_token_type_ids

    prompts_all = df["prompt_text"].astype(str).tolist()
    essays_all = df["essay_clean"].astype(str).tolist()
    y_all = df[TARGET_COLS].to_numpy(dtype=np.float64)
    w_all = df[WEIGHT_COLS].to_numpy(dtype=np.float64)
    sets_all = df["essay_set"].to_numpy(dtype=np.int64)
    raw_overall_all = df["domain1_score"].to_numpy(dtype=np.int64)

    train_ds = EssayMultiTaskDataset(
        tokenizer,
        [prompts_all[i] for i in tr_idx],
        [essays_all[i] for i in tr_idx],
        y_all[tr_idx],
        w_all[tr_idx],
        max_length=args.max_length,
        include_token_type_ids=include_tti,
    )

    def _build_sorted_eval_loader(indices: np.ndarray) -> tuple[DataLoader, np.ndarray]:
        lens = [len(essays_all[i]) for i in indices]
        order = np.argsort(lens)
        inv_order = np.argsort(order)
        sorted_idx = indices[order]
        ds = EssayMultiTaskDataset(
            tokenizer,
            [prompts_all[i] for i in sorted_idx],
            [essays_all[i] for i in sorted_idx],
            y_all[sorted_idx],
            w_all[sorted_idx],
            max_length=args.max_length,
            include_token_type_ids=include_tti,
        )
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        loader = DataLoader(
            ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=make_dynamic_pad_collate(pad_id, args.max_length),
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        return loader, inv_order

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_dynamic_pad_collate(pad_id, args.max_length)
    train_lengths = [len(ids) for ids in train_ds.input_ids]
    train_sampler = LengthGroupedBatchSampler(train_lengths, batch_size=args.batch_size, base_seed=split_seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader, val_inv = _build_sorted_eval_loader(va_idx)

    criterion = WeightedMaskedMultiTaskLoss(alpha=args.alpha_corr, beta=args.smooth_l1_beta)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    raw_param_groups = [
        {
            "params": [p for n, p in model.encoder.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
            "lr": args.backbone_lr,
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.encoder.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
            "lr": args.backbone_lr,
            "weight_decay": 0.0,
        },
        {
            "params": [p for n, p in model.head.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
            "lr": args.head_lr,
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.head.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
            "lr": args.head_lr,
            "weight_decay": 0.0,
        },
    ]
    param_groups = [g for g in raw_param_groups if len(g["params"]) > 0]
    trainable_params = [p for g in param_groups for p in g["params"]]
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    opt_kwargs: dict[str, Any] = {}
    if device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        # Fused CUDA AdamW cập nhật tại chỗ (tiết kiệm ~700-900 MB VRAM đỉnh trên GPU 4GB & nhanh hơn ~35%)
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)
    steps_per_epoch = max(1, (len(train_loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_qwk = -1e9
    best_val_preds: np.ndarray | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    start_epoch = 1
    prior_seconds = 0.0

    # Khôi phục giữa chừng nếu Colab/server bị ngắt sau 1 epoch (nạp trên CPU rồi xóa `ckpt` để tránh giữ bản sao 736MB trên VRAM)
    if (not args.no_resume) and args.max_samples_per_fold is None and resume_ckpt_path.exists():
        ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if use_scaler and "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        best_val_qwk = float(ckpt["best_val_qwk"])
        best_val_preds = ckpt["best_val_preds"]
        best_val_metrics = ckpt["best_val_metrics"]
        best_epoch = int(ckpt["best_epoch"])
        no_improve = int(ckpt["no_improve"])
        history = list(ckpt["history"])
        start_epoch = int(ckpt["epoch"]) + 1
        prior_seconds = float(ckpt.get("elapsed_seconds", 0.0))
        del ckpt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  -> Đã khôi phục checkpoint tạm từ Epoch {start_epoch - 1}/{args.epochs} "
            f"(best Val QWK={best_val_qwk:.4f} tại Epoch {best_epoch})",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        ep_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_reg = 0.0
        running_corr = 0.0
        n_batches = len(train_loader)
        log_interval = max(1, n_batches // 4) if n_batches >= 200 else 0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            tti = batch.get("token_type_ids")
            if tti is not None:
                tti = tti.to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            weights = batch["weights"].to(device, non_blocking=True)

            if amp_enabled and amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    preds = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tti)
                    loss, comps = criterion(preds, targets, weights, return_components=True)
                    loss_scaled = loss / float(args.grad_accum)
            else:
                preds = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tti)
                loss, comps = criterion(preds, targets, weights, return_components=True)
                loss_scaled = loss / float(args.grad_accum)

            scaler.scale(loss_scaled).backward()
            running_loss += comps["loss_total"]
            running_reg += comps["loss_reg"]
            running_corr += comps["loss_corr"]

            if step % args.grad_accum == 0 or step == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                old_scale = scaler.get_scale() if use_scaler else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not use_scaler) or (scaler.get_scale() >= old_scale):
                    scheduler.step()

            if log_interval and step % log_interval == 0 and step < n_batches:
                print(
                    f"    [Ep {epoch}] step {step}/{n_batches} | avg_loss={running_loss / step:.4f}",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_preds = predict_loader(model, val_loader, device, amp_enabled, amp_dtype)[val_inv]
        val_metrics = evaluate_predictions(
            y_all[va_idx],
            val_preds,
            sets_all[va_idx],
            weights=w_all[va_idx],
            score_ranges=score_ranges,
            y_true_raw_overall=raw_overall_all[va_idx],
        )
        ep_sec = time.perf_counter() - ep_start
        ep_info = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 5),
            "train_reg": round(running_reg / max(1, n_batches), 5),
            "train_corr": round(running_corr / max(1, n_batches), 5),
            "val_mean_qwk": round(val_metrics["mean_qwk"], 4),
            "val_rmse10": round(val_metrics["overall_rmse_10"], 4),
            "val_mae10": round(val_metrics["overall_mae_10"], 4),
            "val_3trait_r": round(val_metrics["mean_trait_pearson"], 4),
            "epoch_seconds": round(ep_sec, 1),
        }
        history.append(ep_info)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

        print(
            f"  Epoch {epoch}/{args.epochs} ({ep_sec:.1f}s, VRAM peak={peak_mb:.0f}MB) | "
            f"loss={ep_info['train_loss']:.4f} (reg={ep_info['train_reg']:.4f}, corr={ep_info['train_corr']:.4f}) | "
            f"Val QWK={val_metrics['mean_qwk']:.4f} | RMSE10={val_metrics['overall_rmse_10']:.4f} | "
            f"3-Trait r={val_metrics['mean_trait_pearson']:.4f}",
            flush=True,
        )

        if val_metrics["mean_qwk"] > best_val_qwk:
            best_val_qwk = val_metrics["mean_qwk"]
            best_val_preds = val_preds.copy()
            best_val_metrics = val_metrics
            best_epoch = epoch
            no_improve = 0
            if save_split_bundle or test_idx is not None:
                _atomic_torch_save(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    best_tmp_state_path,
                )
        else:
            no_improve += 1

        # Lưu checkpoint tạm giữa split nếu chưa kết thúc (tránh mất tiến độ khi Colab ngắt)
        if (not args.no_resume) and args.max_samples_per_fold is None and epoch < args.epochs and no_improve < args.patience:
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "best_val_qwk": best_val_qwk,
                    "best_val_preds": best_val_preds,
                    "best_val_metrics": best_val_metrics,
                    "best_epoch": best_epoch,
                    "no_improve": no_improve,
                    "history": history,
                    "elapsed_seconds": prior_seconds + (time.perf_counter() - split_start),
                },
                resume_ckpt_path,
            )

        if no_improve >= args.patience:
            print(
                f"  -> Early stopping tại epoch {epoch} (tốt nhất ở epoch {best_epoch}: Val QWK={best_val_qwk:.4f})",
                flush=True,
            )
            break

        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert best_val_preds is not None and best_val_metrics is not None

    # Nạp lại trọng số tốt nhất để lưu bundle / suy luận tập test (hoặc sliding window)
    if best_tmp_state_path.exists():
        best_sd = torch.load(best_tmp_state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best_sd)
        del best_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if save_split_bundle and args.max_samples_per_fold is None:
        save_model_bundle(
            model=model,
            tokenizer=tokenizer,
            save_dir=bundle_dir,
            metadata={
                "backbone_name": str(args.model_name),
                "split_tag": split_tag,
                "max_length": int(args.max_length),
                "best_epoch": int(best_epoch),
                "val_mean_qwk": float(best_val_qwk),
                "score_ranges": {str(k): list(v) for k, v in score_ranges.items()},
            },
        )

    # Suy luận cuối cùng trên tập mục tiêu (CV = va_idx, LOPO = test_idx)
    if test_idx is not None:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        test_loader, test_inv = _build_sorted_eval_loader(test_idx)
        eval_preds = predict_loader(model, test_loader, device, amp_enabled, amp_dtype)[test_inv]
        final_metrics = evaluate_predictions(
            y_all[test_idx],
            eval_preds,
            sets_all[test_idx],
            weights=w_all[test_idx],
            score_ranges=score_ranges,
            y_true_raw_overall=raw_overall_all[test_idx],
        )
        print(
            f"  -> [LOPO Unseen Test] Mean QWK={final_metrics['mean_qwk']:.4f} | "
            f"RMSE10={final_metrics['overall_rmse_10']:.4f} | 3-Trait r={final_metrics['mean_trait_pearson']:.4f}",
            flush=True,
        )
    else:
        eval_preds = best_val_preds
        final_metrics = best_val_metrics

    # Tùy chọn Sliding Window cho bài vượt max_length khi đánh giá (Mục 2.4)
    if args.eval_sliding_window:
        long_count = 0
        prev_tok_max = getattr(tokenizer, "model_max_length", None)
        try:
            if prev_tok_max is not None and prev_tok_max < 1_000_000:
                tokenizer.model_max_length = 1_000_000
            for local_i, global_i in enumerate(eval_idx):
                tok_len = len(
                    tokenizer(
                        f"Prompt: {prompts_all[global_i]}",
                        f"Essay: {essays_all[global_i]}",
                        truncation=False,
                        verbose=False,
                    )["input_ids"]
                )
                if tok_len > args.max_length:
                    eval_preds[local_i] = predict_single_sliding_window(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_text=prompts_all[global_i],
                        essay_text=essays_all[global_i],
                        device=device,
                        max_length=args.max_length,
                        window=args.sw_window,
                        stride=args.sw_stride,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                    )
                    long_count += 1
        finally:
            if prev_tok_max is not None:
                tokenizer.model_max_length = prev_tok_max
        if long_count > 0:
            final_metrics = evaluate_predictions(
                y_all[eval_idx],
                eval_preds,
                sets_all[eval_idx],
                weights=w_all[eval_idx],
                score_ranges=score_ranges,
                y_true_raw_overall=raw_overall_all[eval_idx],
            )
            print(
                f"  -> [Sliding Window] Đã chấm lại {long_count} bài > {args.max_length} tok | "
                f"QWK mới={final_metrics['mean_qwk']:.4f}",
                flush=True,
            )

    split_sec = prior_seconds + (time.perf_counter() - split_start)
    split_summary = {
        "split_tag": split_tag,
        "best_epoch": int(best_epoch),
        "val_best_qwk": float(best_val_qwk),
        "train_seconds": round(split_sec, 1),
        "mean_qwk": float(final_metrics["mean_qwk"]),
        "overall_rmse_10": float(final_metrics["overall_rmse_10"]),
        "overall_mae_10": float(final_metrics["overall_mae_10"]),
        "overall_pearson": float(final_metrics["overall_pearson"]),
        "overall_spearman": float(final_metrics["overall_spearman"]),
        "mean_trait_pearson": float(final_metrics["mean_trait_pearson"]),
        "per_prompt_qwk": final_metrics["per_prompt_qwk"],
        "bundle_dir": str(bundle_dir) if (save_split_bundle and args.max_samples_per_fold is None) else None,
        "history": history,
    }

    if args.max_samples_per_fold is None:
        df_oof = df.iloc[eval_idx][
            ["essay_id", "essay_set", "cv_fold", "domain1_score", *TARGET_COLS, *WEIGHT_COLS]
        ].copy()
        for t_i, t_name in enumerate(TARGET_NAMES):
            df_oof[f"pred_{t_name}"] = np.round(eval_preds[:, t_i], 6)
        df_oof.to_csv(oof_path, index=False, encoding="utf-8-sig")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(split_summary, f, ensure_ascii=False, indent=2)

    # Dọn các tệp checkpoint tạm ngay khi split hoàn tất
    for tmp_f in (resume_ckpt_path, best_tmp_state_path):
        if tmp_f.exists():
            tmp_f.unlink()

    del model, optimizer, scheduler, scaler, train_ds, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return split_summary, eval_preds


# =============================================================================
# 4. HỖ TRỢ PHÂN TÍCH LỖI TỰ ĐỘNG CHO T3.4 ([@Data])
# =============================================================================

def generate_error_analysis_report(
    oof_csv_path: str | Path,
    prepared_csv_path: str | Path,
    out_csv_path: str | Path,
    top_k: int = 20,
) -> Path:
    """
    Lọc ra Top-K bài luận có sai số điểm tổng (thang 0–10) lớn nhất giữa mô hình và giám khảo
    để `[@Data]` mở bằng Excel/Google Sheets điền nguyên nhân lỗi ở tác vụ T3.4.
    """
    df_oof = pd.read_csv(oof_csv_path)
    df_prep = pd.read_csv(
        prepared_csv_path,
        usecols=["essay_id", "genre", "prompt_code", "word_count_clean", "essay_clean"],
    )
    score_ranges = load_asap_score_ranges()

    merged = df_oof.merge(df_prep, on="essay_id", how="left")
    merged["pred_raw_overall"] = denormalize_asap_score(
        merged["pred_overall"].to_numpy(),
        merged["essay_set"].to_numpy(),
        score_ranges=score_ranges,
    )
    merged["true_score_10"] = np.round(merged["y_overall"] * 10.0, 2)
    merged["pred_score_10"] = np.round(merged["pred_overall"] * 10.0, 2)
    merged["abs_error_10"] = np.round(np.abs(merged["pred_score_10"] - merged["true_score_10"]), 2)
    merged["abs_error_raw"] = np.abs(merged["pred_raw_overall"] - merged["domain1_score"])
    merged["error_direction"] = np.where(
        merged["pred_score_10"] > merged["true_score_10"], "May_cham_cao", "May_cham_thap"
    )
    merged["essay_excerpt_400"] = merged["essay_clean"].fillna("").astype(str).str[:400]
    merged["root_cause_category"] = ""
    merged["root_cause_note"] = ""

    cols = [
        "essay_id", "essay_set", "prompt_code", "genre", "cv_fold", "word_count_clean",
        "domain1_score", "pred_raw_overall", "abs_error_raw",
        "true_score_10", "pred_score_10", "abs_error_10", "error_direction",
        "essay_excerpt_400", "root_cause_category", "root_cause_note",
    ]
    top_df = merged.sort_values("abs_error_10", ascending=False).head(top_k)[cols]
    out_path = Path(out_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Đã xuất bảng Error Analysis Top-{len(top_df)} tại: {out_path}")
    return out_path


# =============================================================================
# 5. ĐIỀU PHỐI CV (T3.2) & LOPO (T3.3)
# =============================================================================

def run_cv(df: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    score_ranges = load_asap_score_ranges()
    tokenizer = load_tokenizer_safe(args.model_name)

    print(
        f"[DeBERTa-v3 CV] Device={device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f" | backbone={args.model_name} | max_len={args.max_length} | "
        + f"bs={args.batch_size}×accum={args.grad_accum} (eff={args.batch_size * args.grad_accum})",
        flush=True,
    )

    cv_folds = df["cv_fold"].to_numpy(dtype=np.int64)
    y_all = df[TARGET_COLS].to_numpy(dtype=np.float64)
    w_all = df[WEIGHT_COLS].to_numpy(dtype=np.float64)
    sets_all = df["essay_set"].to_numpy(dtype=np.int64)
    raw_overall_all = df["domain1_score"].to_numpy(dtype=np.int64)

    oof_preds = np.full((len(df), len(TARGET_NAMES)), np.nan, dtype=np.float64)
    fold_summaries: list[dict[str, Any]] = []
    best_overall_qwk = -1e9
    best_overall_tag: str | None = None
    best_overall_dir = output_dir / "checkpoints" / "best_overall"

    for fold in args.folds:
        val_mask = cv_folds == fold
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        if args.max_samples_per_fold is not None:
            tr_idx = tr_idx[:args.max_samples_per_fold]
            va_idx = va_idx[: min(len(va_idx), max(16, args.max_samples_per_fold // 2))]

        tag = f"deberta_cv_fold{fold}"
        summary, preds = train_single_split(
            split_tag=tag,
            df=df,
            tr_idx=tr_idx,
            va_idx=va_idx,
            test_idx=None,
            tokenizer=tokenizer,
            output_dir=output_dir,
            args=args,
            device=device,
            score_ranges=score_ranges,
            save_split_bundle=True,
            split_seed=args.seed + fold,
        )
        oof_preds[va_idx] = preds
        fold_summaries.append({"fold": fold, **summary})

        if summary["mean_qwk"] > best_overall_qwk:
            best_overall_qwk = summary["mean_qwk"]
            best_overall_tag = tag
            src_bundle = output_dir / "checkpoints" / tag
            if src_bundle.exists() and args.max_samples_per_fold is None:
                if best_overall_dir.exists():
                    shutil.rmtree(best_overall_dir)
                shutil.copytree(src_bundle, best_overall_dir)
                print(f"  ★ Cập nhật checkpoint tốt nhất toàn cục: {best_overall_dir} (Fold {fold}, QWK={best_overall_qwk:.4f})", flush=True)

        # Tùy chọn chỉ giữ lại 1 bản best_overall để tiết kiệm dung lượng Google Drive (15GB free)
        if args.keep_only_best_overall and args.max_samples_per_fold is None:
            for prev_sum in fold_summaries:
                prev_tag = prev_sum["split_tag"]
                prev_dir = output_dir / "checkpoints" / prev_tag
                if prev_tag != best_overall_tag and prev_dir.exists():
                    shutil.rmtree(prev_dir)

    valid_mask = np.isfinite(oof_preds[:, 0])
    oof_metrics = evaluate_predictions(
        y_all[valid_mask],
        oof_preds[valid_mask],
        sets_all[valid_mask],
        weights=w_all[valid_mask],
        score_ranges=score_ranges,
        y_true_raw_overall=raw_overall_all[valid_mask],
    )
    fold_qwks = [s["mean_qwk"] for s in fold_summaries]
    fold_rmses = [s["overall_rmse_10"] for s in fold_summaries]
    payload = {
        "mode": "cv",
        "backbone": str(args.model_name),
        "max_length": int(args.max_length),
        "epochs": int(args.epochs),
        "effective_batch_size": int(args.batch_size * args.grad_accum),
        "folds": list(args.folds),
        "best_overall_split": best_overall_tag,
        "best_overall_qwk": float(best_overall_qwk),
        "best_overall_dir": str(best_overall_dir) if best_overall_dir.exists() else None,
        "cv_mean_qwk_across_folds": float(np.mean(fold_qwks)),
        "cv_std_qwk_across_folds": float(np.std(fold_qwks)),
        "cv_mean_rmse10_across_folds": float(np.mean(fold_rmses)),
        "oof_metrics": oof_metrics,
        "per_fold_metrics": fold_summaries,
    }

    if args.max_samples_per_fold is None:
        metrics_json = output_dir / "deberta_cv_metrics.json"
        with open(metrics_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        oof_csv = output_dir / "deberta_cv_oof.csv"
        df_oof = df.loc[
            valid_mask,
            ["essay_id", "essay_set", "cv_fold", "domain1_score", *TARGET_COLS, *WEIGHT_COLS],
        ].copy()
        for t_i, t_name in enumerate(TARGET_NAMES):
            df_oof[f"pred_{t_name}"] = np.round(oof_preds[valid_mask, t_i], 6)
        df_oof.to_csv(oof_csv, index=False, encoding="utf-8-sig")

        # Tự sinh sẵn bảng Error Analysis Top-20 cho T3.4 ([@Data])
        generate_error_analysis_report(
            oof_csv_path=oof_csv,
            prepared_csv_path=args.data,
            out_csv_path=output_dir / "error_analysis_top20.csv",
            top_k=20,
        )
        print(f"Đã lưu CV metrics JSON: {metrics_json}")
        print(f"Đã lưu CV OOF CSV     : {oof_csv}")

    print("\n" + format_metrics_summary(oof_metrics, title=f"OOF {len(args.folds)}-Fold CV — DeBERTa-v3"))
    print(f"  {len(args.folds)}-Fold Mean QWK ± SD : {np.mean(fold_qwks):.4f} ± {np.std(fold_qwks):.4f}")
    return payload


def run_lopo(df: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    """Đánh giá Cross-Prompt Leave-One-Prompt-Out (T3.3): giữ lại từng bộ đề p chưa từng thấy làm Test."""
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    score_ranges = load_asap_score_ranges()
    tokenizer = load_tokenizer_safe(args.model_name)

    lopo_col = df["lopo_test_set"].to_numpy(dtype=np.int64)
    cv_folds = df["cv_fold"].to_numpy(dtype=np.int64)
    y_all = df[TARGET_COLS].to_numpy(dtype=np.float64)
    w_all = df[WEIGHT_COLS].to_numpy(dtype=np.float64)
    sets_all = df["essay_set"].to_numpy(dtype=np.int64)
    raw_overall_all = df["domain1_score"].to_numpy(dtype=np.int64)

    oof_preds = np.full((len(df), len(TARGET_NAMES)), np.nan, dtype=np.float64)
    lopo_summaries: list[dict[str, Any]] = []

    for held_out in args.lopo_sets:
        seen_mask = lopo_col != held_out
        test_mask = lopo_col == held_out
        # Dùng cv_fold == 0 trong 7 bộ đề đã thấy làm Validation Early Stopping (tuyệt đối không rò rỉ held_out)
        tr_idx = np.where(seen_mask & (cv_folds != 0))[0]
        va_idx = np.where(seen_mask & (cv_folds == 0))[0]
        te_idx = np.where(test_mask)[0]

        if args.max_samples_per_fold is not None:
            tr_idx = tr_idx[:args.max_samples_per_fold]
            va_idx = va_idx[: min(len(va_idx), max(16, args.max_samples_per_fold // 2))]
            te_idx = te_idx[: min(len(te_idx), max(16, args.max_samples_per_fold // 2))]

        tag = f"deberta_lopo_set{held_out}"
        summary, preds = train_single_split(
            split_tag=tag,
            df=df,
            tr_idx=tr_idx,
            va_idx=va_idx,
            test_idx=te_idx,
            tokenizer=tokenizer,
            output_dir=output_dir,
            args=args,
            device=device,
            score_ranges=score_ranges,
            save_split_bundle=False,
            split_seed=args.seed + 100 + held_out,
        )
        oof_preds[te_idx] = preds
        lopo_summaries.append({"held_out_set": held_out, **summary})

    valid_mask = np.isfinite(oof_preds[:, 0])
    oof_metrics = evaluate_predictions(
        y_all[valid_mask],
        oof_preds[valid_mask],
        sets_all[valid_mask],
        weights=w_all[valid_mask],
        score_ranges=score_ranges,
        y_true_raw_overall=raw_overall_all[valid_mask],
    )
    lopo_qwks = [s["mean_qwk"] for s in lopo_summaries]
    payload = {
        "mode": "lopo",
        "backbone": str(args.model_name),
        "max_length": int(args.max_length),
        "lopo_sets": list(args.lopo_sets),
        "lopo_mean_qwk": float(np.mean(lopo_qwks)),
        "lopo_std_qwk": float(np.std(lopo_qwks)),
        "oof_metrics": oof_metrics,
        "per_prompt_results": lopo_summaries,
    }

    if args.max_samples_per_fold is None:
        metrics_json = output_dir / "deberta_lopo_metrics.json"
        with open(metrics_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        oof_csv = output_dir / "deberta_lopo_oof.csv"
        df_oof = df.loc[
            valid_mask,
            ["essay_id", "essay_set", "cv_fold", "domain1_score", *TARGET_COLS, *WEIGHT_COLS],
        ].copy()
        for t_i, t_name in enumerate(TARGET_NAMES):
            df_oof[f"pred_{t_name}"] = np.round(oof_preds[valid_mask, t_i], 6)
        df_oof.to_csv(oof_csv, index=False, encoding="utf-8-sig")
        print(f"Đã lưu LOPO metrics JSON: {metrics_json}")
        print(f"Đã lưu LOPO OOF CSV     : {oof_csv}")

    print("\n" + format_metrics_summary(oof_metrics, title=f"Cross-Prompt LOPO ({len(args.lopo_sets)} sets) — DeBERTa-v3"))
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện DeBERTa-v3-base Multi-Task (5-Fold CV & Cross-Prompt LOPO)."
    )
    parser.add_argument("--mode", choices=["cv", "lopo", "error-analysis"], default="cv")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "dataset" / "processed" / "asap_prepared.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "training" / "results" / "deberta_v3")
    parser.add_argument("--model-name", type=str, default=DEFAULT_BACKBONE, help="Tên HuggingFace hoặc đường dẫn cục bộ.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Danh sách fold cho --mode cv.")
    parser.add_argument("--lopo-sets", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8], help="Danh sách bộ đề test cho --mode lopo.")
    parser.add_argument("--max-length", type=int, default=768, help="Độ dài tối đa token (mặc định 768).")
    parser.add_argument("--epochs", type=int, default=4, help="Số epoch tối đa mỗi split (khuyến nghị 4–5).")
    parser.add_argument("--batch-size", type=int, default=4, help="Micro-batch size trên GPU (T4 16GB: 4–8; RTX 3050 4GB: 2–4).")
    parser.add_argument("--eval-batch-size", type=int, default=16, help="Batch size khi đánh giá validation/test.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation (effective bs = bs * accum = 16).")
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--alpha-corr", type=float, default=0.2)
    parser.add_argument("--smooth-l1-beta", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument(
        "--freeze-word-embeddings",
        action="store_true",
        help="Đóng băng bảng tra từ word_embeddings (~98M tham số) để tiết kiệm ~1.2GB VRAM trên GPU 4GB và giảm overfitting từ vựng Cross-Prompt.",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--keep-only-best-overall", action="store_true", help="Chỉ giữ checkpoint fold tốt nhất để tiết kiệm dung lượng Drive.")
    parser.add_argument("--eval-sliding-window", action="store_true", help="Áp dụng Sliding Window căn lề phải đủ độ dài khi đánh giá bài > max_length.")
    parser.add_argument("--sw-window", type=int, default=768)
    parser.add_argument("--sw-stride", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples-per-fold", type=int, default=None, help="Giới hạn số mẫu để chạy smoke test nhanh.")
    parser.add_argument("--oof-csv", type=Path, default=None, help="Đường dẫn OOF CSV cho --mode error-analysis.")
    parser.add_argument("--top-k", type=int, default=20, help="Số bài sai số lớn nhất cần xuất ở --mode error-analysis.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.mode == "error-analysis":
        oof_path = args.oof_csv or (args.output_dir / "deberta_cv_oof.csv")
        if not oof_path.exists():
            raise FileNotFoundError(f"Không tìm thấy OOF CSV: {oof_path}")
        generate_error_analysis_report(
            oof_csv_path=oof_path,
            prepared_csv_path=args.data,
            out_csv_path=args.output_dir / f"error_analysis_top{args.top_k}.csv",
            top_k=args.top_k,
        )
        return

    if not args.data.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu chuẩn hóa: {args.data}. Vui lòng tải `asap_prepared.csv` từ M1."
        )

    df = pd.read_csv(args.data)
    print(f"Đã nạp dữ liệu: {args.data} ({len(df):,} bài luận × {df.shape[1]} cột)", flush=True)

    if args.mode == "cv":
        run_cv(df, args)
    elif args.mode == "lopo":
        run_lopo(df, args)


if __name__ == "__main__":
    main()
