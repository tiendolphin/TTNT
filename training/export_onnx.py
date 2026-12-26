"""
training/export_onnx.py — Xuất checkpoint DeBERTa-v3 sang ONNX Runtime INT8 & benchmark CPU/RAM.

Tính năng theo docs/SYSTEM_SPECIFICATION.md (Mục 2.4 & 3.5) và docs/taskboard.md (T3.5, T3.6):
1. Nạp trọn gói bundle PyTorch (`model.safetensors` + `config.json` + `aes_head_config.json` + tokenizer)
   được lưu bởi `training/03_train_deberta_v3.py` (mặc định: `checkpoints/best_overall/`).
2. Xuất 1 tệp ONNX duy nhất `model.onnx` nhận `(input_ids, attention_mask)` (dynamic batch & seq_len)
   và trả về 2 đầu ra `(scores [B, 4], pooled [B, H])`, kèm `head_weights.npz` (trọng số lớp hồi quy
   ~800 KB) để `scorer.py` có thể chạy **Sliding Window + Mean Pooling** 100% bằng ONNX + NumPy
   mà không cần cài PyTorch khi chạy Desktop App!
3. Lượng tử hóa động INT8 (`QuantType.QInt8`, `op_types_to_quantize=["MatMul", "Gemm"]`) -> `model_quantized.onnx`.
4. Kiểm chứng độ lệch số học & độ sụt giảm **QWK < 0.005** giữa PyTorch FP32 và ONNX INT8 trên tập validation.
5. Benchmark tốc độ suy luận CPU (mục tiêu ≤ 3.5 giây/bài) và RAM RSS (mục tiêu ≤ 1.5 GB) cho `T3.6`
   (hỗ trợ `--benchmark-only` để `[@Data]` chạy 1 lệnh sau khi tải `models/deberta_aes_onnx/` về máy).

Ví dụ sử dụng:
    # T3.5 — Xuất ONNX INT8 + kiểm chứng QWK trên fold tốt nhất + benchmark CPU
    python training/export_onnx.py \\
        --checkpoint training/results/deberta_v3/checkpoints/best_overall \\
        --output-dir models/deberta_aes_onnx \\
        --verify-data dataset/processed/asap_prepared.csv \\
        --verify-fold 0 \\
        --benchmark

    # T3.6 ([@Data]) — Chỉ đo tốc độ CPU & RAM sau khi chép models/deberta_aes_onnx/ về máy
    python training/export_onnx.py --benchmark-only --output-dir models/deberta_aes_onnx

Taskboard: T3.5 [P0] ([@Dev]), hỗ trợ benchmark cho T3.6 [P0] ([@Data])
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.losses_and_metrics import (
    TARGET_NAMES,
    evaluate_predictions,
    format_metrics_summary,
    load_asap_score_ranges,
)

TARGET_COLS = [f"y_{name}" for name in TARGET_NAMES]
WEIGHT_COLS = [f"w_{name}" for name in TARGET_NAMES]

AES_HEAD_CONFIG_NAME = "aes_head_config.json"
HEAD_WEIGHTS_NPZ_NAME = "head_weights.npz"
ONNX_FP32_NAME = "model.onnx"
ONNX_INT8_NAME = "model_quantized.onnx"
REPORT_JSON_NAME = "onnx_export_report.json"

MAX_ALLOWED_QWK_DROP = 0.005
TARGET_MAX_CPU_LATENCY_S = 3.5
TARGET_MAX_RAM_GB = 1.5

_TOKENIZER_FILE_PATTERNS: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
    "config.json",
)


def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    """GELU khớp `torch.nn.GELU(approximate='none')` dùng NumPy + scipy.special.erf."""
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def run_numpy_regression_head(pooled: np.ndarray, head_weights: dict[str, np.ndarray], eps: float = 1e-5) -> np.ndarray:
    """
    Chạy lại chính xác lớp hồi quy Multi-Task bằng NumPy thuần (dùng cho Sliding Window + Mean Pooling
    trong `scorer.py` mà không cần PyTorch):
        Linear(H->256) -> GELU -> LayerNorm(256) -> Linear(256->4) -> Sigmoid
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


def extract_head_weights_npz(model, out_path: Path) -> Path:
    """Lưu trọng số 3 lớp có tham số trong `model.head` (Sequential: Dropout, Linear, GELU, LayerNorm, Linear, Sigmoid)."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.head.state_dict().items()}
    np.savez(
        out_path,
        fc1_weight=sd["1.weight"],
        fc1_bias=sd["1.bias"],
        ln_weight=sd["3.weight"],
        ln_bias=sd["3.bias"],
        fc2_weight=sd["4.weight"],
        fc2_bias=sd["4.bias"],
    )
    return out_path


def _create_ort_session(onnx_path: Path, num_threads: int = 0):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if num_threads > 0:
        opts.intra_op_num_threads = int(num_threads)
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _copy_tokenizer_assets(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for fname in _TOKENIZER_FILE_PATTERNS:
        src = src_dir / fname
        if src.exists():
            shutil.copy2(src, dst_dir / fname)
            copied.append(fname)
    return copied


def _compress_large_embedding_tables_fp16(onnx_path: Path, min_elements: int = 10_000_000) -> int:
    """
    Nén bảng tra từ lớn (VD: `word_embeddings` 128100×768 của DeBERTa-v3) từ FP32 sang FP16
    kèm 1 nút `Cast(FLOAT)` ngay sau `Gather`. Giảm ~197 MB dung lượng & RAM với sai số ≈ 0
    (do pretrained DeBERTa-v3 vốn ở FP16).
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model_proto = onnx.load(str(onnx_path))
    graph = model_proto.graph
    init_map = {init.name: idx for idx, init in enumerate(graph.initializer)}

    converted = 0
    new_nodes = []
    for node in graph.node:
        if node.op_type == "Gather" and len(node.input) >= 1 and node.input[0] in init_map:
            init_idx = init_map[node.input[0]]
            init = graph.initializer[init_idx]
            n_elems = int(np.prod(list(init.dims))) if init.dims else 0
            if init.data_type == TensorProto.FLOAT and n_elems >= min_elements:
                arr_fp16 = numpy_helper.to_array(init).astype(np.float16)
                graph.initializer[init_idx].CopyFrom(numpy_helper.from_array(arr_fp16, name=init.name))
                orig_out = node.output[0]
                fp16_out = f"{orig_out}_fp16"
                node.output[0] = fp16_out
                cast_node = helper.make_node(
                    "Cast",
                    inputs=[fp16_out],
                    outputs=[orig_out],
                    name=f"{node.name}_cast_fp32",
                    to=TensorProto.FLOAT,
                )
                new_nodes.append(node)
                new_nodes.append(cast_node)
                converted += 1
                continue
        new_nodes.append(node)

    if converted > 0:
        del graph.node[:]
        graph.node.extend(new_nodes)
        onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)
    return converted


def _quantize_onnx_int8(fp32_path: Path, int8_path: Path, hidden_size: int) -> str:
    """
    Lượng tử hóa Weight-Only INT8 block-wise (`MatMulNBitsQuantizer`, giữ activation & head ở FP32)
    để miễn nhiễm với activation outlier cực lớn của DeBERTa-v3 (~220 ở FFN), kèm nén FP16 không mất mát
    cho bảng `word_embeddings` 128K từ. Fallback về `quantize_dynamic` nếu ORT cũ không có `MatMulNBitsQuantizer`.
    """
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        q_logger = logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer")
        prev_level = q_logger.level
        q_logger.setLevel(logging.WARNING)
        try:
            block_size = 128 if hidden_size >= 128 else max(16, int(hidden_size))
            quantizer = MatMulNBitsQuantizer(
                model=str(fp32_path),
                bits=8,
                block_size=block_size,
                is_symmetric=True,
                op_types_to_quantize=("MatMul",),
            )
            quantizer.process()
            quantizer.model.save_model_to_file(str(int8_path))
        finally:
            q_logger.setLevel(prev_level)

        n_emb = _compress_large_embedding_tables_fp16(int8_path)
        suffix = "+fp16_embed" if n_emb > 0 else ""
        return f"weight_only_int8_block{block_size}_sym{suffix}"
    except Exception as exc:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        print(f"  [Cảnh báo] MatMulNBitsQuantizer không khả dụng ({exc}), fallback quantize_dynamic...", flush=True)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        return "dynamic_uint8_matmul_gemm"


def export_and_quantize(
    checkpoint_dir: Path,
    output_dir: Path,
    opset: int = 17,
    keep_fp32: bool = False,
    num_threads: int = 0,
) -> dict[str, Any]:
    """Xuất PyTorch bundle sang ONNX FP32 -> lượng tử hóa Weight-Only INT8 và đóng gói `models/deberta_aes_onnx/`."""
    import onnx
    import torch

    from training.losses_and_metrics import TARGET_NAMES as _T
    # Import theo tên tệp vì `03_train_deberta_v3` bắt đầu bằng chữ số
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_deberta_v3", Path(__file__).resolve().parent / "03_train_deberta_v3.py")
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    sys.modules["train_deberta_v3"] = train_mod
    spec.loader.exec_module(train_mod)

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / ONNX_FP32_NAME
    int8_path = output_dir / ONNX_INT8_NAME

    print(f"[ONNX Export] Đang nạp bundle PyTorch từ: {checkpoint_dir}", flush=True)
    model, tokenizer, head_cfg = train_mod.load_model_bundle(checkpoint_dir, device="cpu")
    model.eval()
    max_length = int(head_cfg.get("max_length", 768))

    class OnnxExportWrapper(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask, return_pooled=True)

    wrapper = OnnxExportWrapper(model).eval()
    dummy_seq_len = min(64, max_length)
    vocab_size = int(getattr(model.encoder.config, "vocab_size", 1000))
    dummy_ids = torch.randint(0, min(vocab_size, 500), (2, dummy_seq_len), dtype=torch.long)
    dummy_mask = torch.ones((2, dummy_seq_len), dtype=torch.long)
    dummy_mask[1, dummy_seq_len // 2:] = 0

    print(f"[ONNX Export] Xuất ONNX FP32 (opset={opset}) -> {fp32_path}", flush=True)
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["scores", "pooled"],
        "opset_version": opset,
        "do_constant_folding": True,
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "scores": {0: "batch_size"},
            "pooled": {0: "batch_size"},
        },
    }
    sig_params = inspect.signature(torch.onnx.export).parameters
    if "dynamo" in sig_params:
        # Ưu tiên legacy exporter (ổn định nhất cho dynamic_axes & DeBERTa-v3)
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, (dummy_ids, dummy_mask), str(fp32_path), **export_kwargs)
        except Exception as legacy_err:
            if "dynamo" in sig_params:
                print(f"  [Cảnh báo] Legacy exporter gặp lỗi ({legacy_err}), thử lại với dynamo=True...", flush=True)
                dyn_kwargs = {
                    "input_names": ["input_ids", "attention_mask"],
                    "output_names": ["scores", "pooled"],
                    "opset_version": max(opset, 18),
                    "dynamo": True,
                    "dynamic_shapes": (
                        {0: torch.export.Dim("batch_size", min=1), 1: torch.export.Dim("seq_len", min=1, max=max_length)},
                        {0: torch.export.Dim("batch_size", min=1), 1: torch.export.Dim("seq_len", min=1, max=max_length)},
                    ),
                }
                onnx_prog = torch.onnx.export(wrapper, (dummy_ids, dummy_mask), **dyn_kwargs)
                if onnx_prog is not None:
                    onnx_prog.save(str(fp32_path))
            else:
                raise

    # Gộp external data (.data) nếu có vào 1 tệp model.onnx duy nhất (khi < 2GB)
    ext_data = fp32_path.with_suffix(".onnx.data")
    if ext_data.exists():
        proto = onnx.load(str(fp32_path), load_external_data=True)
        if proto.ByteSize() < int(1.9 * (1024 ** 3)):
            onnx.save_model(proto, str(fp32_path), save_as_external_data=False)
            ext_data.unlink()

    # Kiểm chứng độ lệch số học PyTorch vs ONNX FP32 trên batch động (kích thước khác dummy để test dynamic axes!)
    test_len = min(96, max_length)
    test_ids = torch.randint(0, min(vocab_size, 500), (3, test_len), dtype=torch.long)
    test_mask = torch.ones((3, test_len), dtype=torch.long)
    test_mask[2, test_len // 3:] = 0

    with torch.no_grad():
        pt_scores, pt_pooled = wrapper(test_ids, test_mask)
        pt_scores_np = pt_scores.numpy()
        pt_pooled_np = pt_pooled.numpy()

    sess_fp32 = _create_ort_session(fp32_path, num_threads=num_threads)
    ort_fp32_scores, ort_fp32_pooled = sess_fp32.run(
        ["scores", "pooled"],
        {"input_ids": test_ids.numpy(), "attention_mask": test_mask.numpy()},
    )
    max_diff_fp32 = float(np.max(np.abs(pt_scores_np - ort_fp32_scores)))
    del sess_fp32

    # Lượng tử hóa Weight-Only INT8 (giữ activation FP32 tránh outlier DeBERTa-v3 + nén FP16 bảng word_embeddings)
    print(f"[ONNX Export] Lượng tử hóa Weight-Only INT8 -> {int8_path}", flush=True)
    quant_method = _quantize_onnx_int8(fp32_path, int8_path, hidden_size=int(model.hidden_size))

    sess_int8 = _create_ort_session(int8_path, num_threads=num_threads)
    ort_int8_scores, ort_int8_pooled = sess_int8.run(
        ["scores", "pooled"],
        {"input_ids": test_ids.numpy(), "attention_mask": test_mask.numpy()},
    )
    max_diff_int8 = float(np.max(np.abs(pt_scores_np - ort_int8_scores)))
    del sess_int8

    # Lưu trọng số head NumPy & xác thực khớp PyTorch head
    head_npz_path = extract_head_weights_npz(model, output_dir / HEAD_WEIGHTS_NPZ_NAME)
    with np.load(head_npz_path) as hw:
        hw_dict = {k: hw[k] for k in hw.files}
    np_head_scores = run_numpy_regression_head(pt_pooled_np, hw_dict)
    max_diff_np_head = float(np.max(np.abs(pt_scores_np - np_head_scores)))

    # Chép tokenizer & config vào output_dir
    copied_files = _copy_tokenizer_assets(checkpoint_dir, output_dir)
    fp32_mb = fp32_path.stat().st_size / (1024 ** 2)
    int8_mb = int8_path.stat().st_size / (1024 ** 2)

    onnx_cfg = dict(head_cfg)
    onnx_cfg.update({
        "onnx_model_file": ONNX_INT8_NAME,
        "onnx_fp32_file": ONNX_FP32_NAME if keep_fp32 else None,
        "head_weights_npz": HEAD_WEIGHTS_NPZ_NAME,
        "onnx_opset": opset,
        "onnx_outputs": ["scores", "pooled"],
        "quantization": quant_method,
        "size_fp32_mb": round(fp32_mb, 2),
        "size_int8_mb": round(int8_mb, 2),
        "target_names": list(_T),
    })
    with open(output_dir / AES_HEAD_CONFIG_NAME, "w", encoding="utf-8") as f:
        json.dump(onnx_cfg, f, ensure_ascii=False, indent=2)

    print(
        f"  -> Dung lượng: FP32 = {fp32_mb:.2f} MB | INT8 = {int8_mb:.2f} MB "
        f"(giảm {100.0 * (1.0 - int8_mb / max(fp32_mb, 1e-6)):.1f}%)",
        flush=True,
    )
    print(
        f"  -> Độ lệch max |PyTorch - ONNX|: FP32 = {max_diff_fp32:.6f} | "
        f"INT8 = {max_diff_int8:.6f} | NumPy head = {max_diff_np_head:.6f}",
        flush=True,
    )

    if not keep_fp32 and fp32_path.exists():
        fp32_path.unlink()

    return {
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        "size_fp32_mb": round(fp32_mb, 2),
        "size_int8_mb": round(int8_mb, 2),
        "max_abs_diff_fp32": max_diff_fp32,
        "max_abs_diff_int8": max_diff_int8,
        "max_abs_diff_numpy_head": max_diff_np_head,
        "copied_tokenizer_files": copied_files,
        "max_length": max_length,
        "model_ref": model,
        "tokenizer_ref": tokenizer,
        "train_mod_ref": train_mod,
    }


def verify_qwk_drift(
    pt_model,
    tokenizer,
    onnx_int8_path: Path,
    data_csv: Path,
    verify_fold: int,
    max_length: int,
    max_samples: int | None = None,
    batch_size: int = 8,
    num_threads: int = 0,
) -> dict[str, Any]:
    """Kiểm chứng độ sụt giảm QWK giữa PyTorch FP32 và ONNX INT8 trên tập validation (ngưỡng < 0.005)."""
    import torch

    df = pd.read_csv(data_csv)
    sub = df[df["cv_fold"] == verify_fold].reset_index(drop=True)
    if max_samples is not None:
        sub = sub.iloc[:max_samples].reset_index(drop=True)

    # Sắp xếp theo độ dài văn bản để giảm đệm thừa (tăng tốc CPU ~3×, kết quả số học giữ nguyên 100%)
    order = np.argsort(sub["essay_clean"].astype(str).str.len().to_numpy())
    sub = sub.iloc[order].reset_index(drop=True)

    prompts = [f"Prompt: {p}" for p in sub["prompt_text"].astype(str)]
    essays = [f"Essay: {e}" for e in sub["essay_clean"].astype(str)]
    y_true = sub[TARGET_COLS].to_numpy(dtype=np.float64)
    w_mat = sub[WEIGHT_COLS].to_numpy(dtype=np.float64)
    sets = sub["essay_set"].to_numpy(dtype=np.int64)
    raw_ov = sub["domain1_score"].to_numpy(dtype=np.int64)
    score_ranges = load_asap_score_ranges()

    print(f"\n[QWK Verification] Đối chiếu PyTorch vs ONNX INT8 trên {len(sub):,} bài (Fold {verify_fold})...", flush=True)
    sess = _create_ort_session(onnx_int8_path, num_threads=num_threads)
    pt_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_model.to(pt_device)
    pt_model.eval()

    pt_preds_list: list[np.ndarray] = []
    ort_preds_list: list[np.ndarray] = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, len(sub), batch_size):
            end = min(len(sub), start + batch_size)
            enc = tokenizer(
                prompts[start:end],
                essays[start:end],
                truncation="only_second",
                max_length=max_length,
                padding=True,
                return_tensors="np",
            )
            ids_np = enc["input_ids"].astype(np.int64)
            mask_np = enc["attention_mask"].astype(np.int64)

            pt_out = pt_model(
                torch.from_numpy(ids_np).to(pt_device),
                torch.from_numpy(mask_np).to(pt_device),
            ).float().cpu().numpy()
            ort_out = sess.run(["scores"], {"input_ids": ids_np, "attention_mask": mask_np})[0]
            pt_preds_list.append(np.clip(pt_out, 0.0, 1.0))
            ort_preds_list.append(np.clip(ort_out, 0.0, 1.0))

    pt_model.to("cpu")

    pt_preds = np.vstack(pt_preds_list)
    ort_preds = np.vstack(ort_preds_list)

    m_pt = evaluate_predictions(y_true, pt_preds, sets, weights=w_mat, score_ranges=score_ranges, y_true_raw_overall=raw_ov)
    m_ort = evaluate_predictions(y_true, ort_preds, sets, weights=w_mat, score_ranges=score_ranges, y_true_raw_overall=raw_ov)
    qwk_drop = float(m_pt["mean_qwk"] - m_ort["mean_qwk"])
    mean_abs_diff = float(np.mean(np.abs(pt_preds - ort_preds)))
    passed = qwk_drop < MAX_ALLOWED_QWK_DROP

    print(f"  -> Hoàn tất đối chiếu trong {time.perf_counter() - t0:.1f}s")
    print(f"  -> PyTorch FP32 Mean QWK : {m_pt['mean_qwk']:.4f} | RMSE10={m_pt['overall_rmse_10']:.4f}")
    print(f"  -> ONNX INT8    Mean QWK : {m_ort['mean_qwk']:.4f} | RMSE10={m_ort['overall_rmse_10']:.4f}")
    print(f"  -> Độ sụt giảm QWK       : {qwk_drop:+.5f} (ngưỡng < {MAX_ALLOWED_QWK_DROP}) -> {'✅ PASS' if passed else '⚠️ CẦN XEM LẠI'}")
    print(format_metrics_summary(m_ort, title="ONNX INT8 Validation Metrics"))

    return {
        "verify_fold": int(verify_fold),
        "n_samples": int(len(sub)),
        "pytorch_mean_qwk": float(m_pt["mean_qwk"]),
        "onnx_int8_mean_qwk": float(m_ort["mean_qwk"]),
        "qwk_drop": qwk_drop,
        "mean_abs_score_diff": mean_abs_diff,
        "passed_qwk_gate": bool(passed),
        "onnx_int8_metrics": m_ort,
    }


def benchmark_onnx_cpu(
    output_dir: Path,
    runs_per_length: int = 5,
    seq_lengths: list[int] | None = None,
    num_threads: int = 0,
) -> dict[str, Any]:
    """Đo tốc độ suy luận CPU (giây/bài) và RAM RSS (GB) của `model_quantized.onnx` cho tác vụ T3.6."""
    import psutil

    cfg_path = output_dir / AES_HEAD_CONFIG_NAME
    if not cfg_path.exists():
        raise FileNotFoundError(f"Thiếu {cfg_path} trong {output_dir}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    onnx_file = output_dir / cfg.get("onnx_model_file", ONNX_INT8_NAME)
    if not onnx_file.exists():
        raise FileNotFoundError(f"Thiếu tệp ONNX: {onnx_file}")

    max_length = int(cfg.get("max_length", 768))
    lengths = [min(L, max_length) for L in (seq_lengths or [256, 384, 512, 768])]
    # Loại bỏ trùng sau khi cắt theo max_length
    lengths = sorted(set(lengths))

    proc = psutil.Process(os.getpid())
    ram_before_mb = proc.memory_info().rss / (1024 ** 2)
    sess = _create_ort_session(onnx_file, num_threads=num_threads)

    # Warm-up 2 lượt
    warm_ids = np.ones((1, min(128, max_length)), dtype=np.int64)
    warm_mask = np.ones((1, min(128, max_length)), dtype=np.int64)
    for _ in range(2):
        sess.run(["scores"], {"input_ids": warm_ids, "attention_mask": warm_mask})

    per_len_stats: dict[str, dict[str, float]] = {}
    all_times: list[float] = []
    peak_ram_mb = proc.memory_info().rss / (1024 ** 2)

    print(f"\n[CPU Benchmark — T3.6] Đo tốc độ {onnx_file.name} ({runs_per_length} lượt/độ dài)...", flush=True)
    for seq_len in lengths:
        ids = np.ones((1, seq_len), dtype=np.int64)
        mask = np.ones((1, seq_len), dtype=np.int64)
        times: list[float] = []
        for _ in range(runs_per_length):
            t0 = time.perf_counter()
            sess.run(["scores"], {"input_ids": ids, "attention_mask": mask})
            times.append(time.perf_counter() - t0)
            peak_ram_mb = max(peak_ram_mb, proc.memory_info().rss / (1024 ** 2))
        all_times.extend(times)
        per_len_stats[f"len_{seq_len}"] = {
            "mean_s": round(float(np.mean(times)), 4),
            "p50_s": round(float(np.median(times)), 4),
            "p95_s": round(float(np.percentile(times, 95)), 4),
        }
        print(f"  - seq_len={seq_len:<3} : TB={np.mean(times):.3f}s | P50={np.median(times):.3f}s | P95={np.percentile(times, 95):.3f}s")

    # Độ dài 384–512 đại diện cho bài luận trung bình ~250–380 từ của ASAP
    mean_all_s = float(np.mean(all_times))
    peak_ram_gb = peak_ram_mb / 1024.0
    pass_speed = mean_all_s <= TARGET_MAX_CPU_LATENCY_S
    pass_ram = peak_ram_gb <= TARGET_MAX_RAM_GB

    print(
        f"  -> Tổng kết: TB={mean_all_s:.3f}s/bài (mục tiêu ≤ {TARGET_MAX_CPU_LATENCY_S}s: {'✅' if pass_speed else '⚠️'}) | "
        f"RAM đỉnh={peak_ram_gb:.2f} GB (trước nạp {ram_before_mb / 1024:.2f} GB, mục tiêu ≤ {TARGET_MAX_RAM_GB} GB: {'✅' if pass_ram else '⚠️'})"
    )
    return {
        "onnx_file": str(onnx_file),
        "num_threads": int(num_threads),
        "runs_per_length": int(runs_per_length),
        "per_length": per_len_stats,
        "overall_mean_latency_s": round(mean_all_s, 4),
        "peak_rss_ram_gb": round(peak_ram_gb, 3),
        "passed_speed_target": bool(pass_speed),
        "passed_ram_target": bool(pass_ram),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Xuất DeBERTa-v3 Multi-Task sang ONNX INT8 và benchmark CPU/RAM.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "training" / "results" / "deberta_v3" / "checkpoints" / "best_overall",
        help="Thư mục bundle PyTorch đã lưu bởi 03_train_deberta_v3.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "deberta_aes_onnx",
        help="Thư mục đích chứa model_quantized.onnx + tokenizer (mặc định models/deberta_aes_onnx).",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--keep-fp32", action="store_true", help="Giữ lại tệp model.onnx FP32 sau khi lượng tử hóa INT8.")
    parser.add_argument("--verify-data", type=Path, default=None, help="Đường dẫn asap_prepared.csv để đối chiếu QWK.")
    parser.add_argument("--verify-fold", type=int, default=0, help="Fold validation dùng kiểm chứng QWK (nên chọn fold tốt nhất).")
    parser.add_argument("--verify-max-samples", type=int, default=None, help="Giới hạn mẫu khi kiểm chứng QWK nhanh.")
    parser.add_argument("--verify-batch-size", type=int, default=8)
    parser.add_argument("--benchmark", action="store_true", help="Chạy benchmark tốc độ CPU & RAM sau khi xuất.")
    parser.add_argument("--benchmark-only", action="store_true", help="Chỉ chạy benchmark trên models/deberta_aes_onnx có sẵn (T3.6).")
    parser.add_argument("--benchmark-runs", type=int, default=5)
    parser.add_argument("--num-threads", type=int, default=0, help="intra_op_num_threads cho ONNX Runtime (0 = mặc định).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report: dict[str, Any] = {}

    if args.benchmark_only:
        report["benchmark"] = benchmark_onnx_cpu(
            output_dir=args.output_dir,
            runs_per_length=args.benchmark_runs,
            num_threads=args.num_threads,
        )
        out_report = args.output_dir / "cpu_benchmark_t36.json"
        with open(out_report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Đã lưu báo cáo benchmark T3.6 tại: {out_report}")
        return

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục checkpoint: {args.checkpoint}. "
            "Cần hoàn tất T3.2 (train DeBERTa-v3) hoặc truyền đúng đường dẫn --checkpoint."
        )

    export_info = export_and_quantize(
        checkpoint_dir=args.checkpoint,
        output_dir=args.output_dir,
        opset=args.opset,
        keep_fp32=args.keep_fp32,
        num_threads=args.num_threads,
    )
    pt_model = export_info.pop("model_ref")
    tokenizer = export_info.pop("tokenizer_ref")
    export_info.pop("train_mod_ref")
    report["export"] = export_info

    if args.verify_data is not None:
        report["verification"] = verify_qwk_drift(
            pt_model=pt_model,
            tokenizer=tokenizer,
            onnx_int8_path=args.output_dir / ONNX_INT8_NAME,
            data_csv=args.verify_data,
            verify_fold=args.verify_fold,
            max_length=int(export_info["max_length"]),
            max_samples=args.verify_max_samples,
            batch_size=args.verify_batch_size,
            num_threads=args.num_threads,
        )

    if args.benchmark:
        report["benchmark"] = benchmark_onnx_cpu(
            output_dir=args.output_dir,
            runs_per_length=args.benchmark_runs,
            num_threads=args.num_threads,
        )

    report_path = args.output_dir / REPORT_JSON_NAME
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Đã xuất & đóng gói hoàn chỉnh ONNX INT8 tại: {args.output_dir}")
    print(f"   Báo cáo chi tiết: {report_path}")


if __name__ == "__main__":
    main()
