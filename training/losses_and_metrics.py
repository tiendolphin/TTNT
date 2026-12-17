"""
training/losses_and_metrics.py — Bộ độ đo chuẩn ASAP và hàm mất mát Weighted Masked Multi-Task.

Nội dung cài đặt theo docs/SYSTEM_SPECIFICATION.md (Mục 2.3, 3.2 & 3.6):
1. Quy đổi thang điểm ASAP:
   - `normalize_asap_score()`: điểm gốc -> [0, 1]
   - `denormalize_asap_score()`: [0, 1] -> điểm nguyên từng bộ đề ASAP (clip + round)
   - `to_scale_10()`: [0, 1] -> thang điểm 0–10 hiển thị cho giáo viên (làm tròn 1 chữ số thập phân)
2. Bộ độ đo định lượng (thuần NumPy, khớp chuẩn sklearn/scipy):
   - `compute_qwk()`: Quadratic Weighted Kappa chuẩn cuộc thi Kaggle ASAP
   - `compute_rmse()`, `compute_mae()`: sai số thang [0, 1] hoặc thang 0–10
   - `compute_pearson()`, `compute_spearman()`: tương quan tuyến tính & thứ hạng (xử lý hòa chuẩn)
   - `evaluate_prompt_qwk()`, `evaluate_predictions()`, `format_metrics_summary()`
3. Hàm mất mát huấn luyện Multi-Task (Weighted Masked Smooth L1 + Batch Pearson Loss):
   - `compute_multitask_loss_numpy()`: phiên bản NumPy tham chiếu / kiểm thử không cần GPU
   - `weighted_masked_smooth_l1_loss()`, `weighted_batch_pearson_loss()`, `WeightedMaskedMultiTaskLoss(nn.Module)` (PyTorch)

Taskboard: T2.1 [P0]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # Cho phép chạy Baseline CPU (TF-IDF / LightGBM) mà không cần PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

# Thứ tự chuẩn 4 đầu ra Multi-Task (khớp dataset/processed/asap_prepared.csv)
TARGET_NAMES: tuple[str, str, str, str] = (
    "overall",
    "grammar",
    "vocabulary",
    "coherence",
)
TRAIT_NAMES: tuple[str, str, str] = ("grammar", "vocabulary", "coherence")

# Khoảng điểm rubric gốc [raw_min, raw_max] của 8 bộ đề Kaggle ASAP (đồng bộ prompts_asap.json)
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


def load_asap_score_ranges(prompts_json_path: str | Path | None = None) -> dict[int, tuple[int, int]]:
    """Đọc bảng khoảng điểm gốc [raw_min, raw_max] từ prompts_asap.json (fallback về hằng chuẩn)."""
    if prompts_json_path is None:
        candidate = Path(__file__).resolve().parent.parent / "prompts_asap.json"
    else:
        candidate = Path(prompts_json_path)

    if not candidate.exists():
        return dict(ASAP_SCORE_RANGES)

    with open(candidate, "r", encoding="utf-8") as f:
        data = json.load(f)

    ranges: dict[int, tuple[int, int]] = {}
    for item in data:
        set_id = int(item["asap_set_id"])
        ranges[set_id] = (int(item["raw_min"]), int(item["raw_max"]))
    return ranges


# =============================================================================
# 1. CHUẨN HÓA & QUY ĐỔI THANG ĐIỂM ASAP (SYSTEM_SPECIFICATION.md Mục 2.3)
# =============================================================================

def normalize_asap_score(
    raw_scores: float | int | Sequence[float] | np.ndarray,
    essay_sets: int | Sequence[int] | np.ndarray,
    score_ranges: Mapping[int, tuple[int, int]] = ASAP_SCORE_RANGES,
) -> float | np.ndarray:
    """
    Chuẩn hóa điểm gốc ASAP về đoạn [0.0, 1.0]:
        y_norm = clip((y_raw - raw_min) / (raw_max - raw_min), 0, 1)
    Hỗ trợ cả giá trị đơn (scalar) và mảng NumPy 1 chiều (vectorized).
    """
    is_scalar = np.isscalar(raw_scores) and np.isscalar(essay_sets)
    raw_arr = np.asarray(raw_scores, dtype=np.float64)
    set_arr = np.asarray(essay_sets, dtype=np.int64)

    if set_arr.ndim == 0:
        set_id = int(set_arr.item())
        if set_id not in score_ranges:
            raise ValueError(f"essay_set không hợp lệ: {set_id} (cần thuộc {sorted(score_ranges)})")
        r_min, r_max = score_ranges[set_id]
        norm = np.clip((raw_arr - r_min) / float(r_max - r_min), 0.0, 1.0)
    else:
        if raw_arr.shape != set_arr.shape:
            raise ValueError(f"Kích thước không khớp: raw_scores={raw_arr.shape}, essay_sets={set_arr.shape}")
        mins = np.empty_like(raw_arr, dtype=np.float64)
        maxs = np.empty_like(raw_arr, dtype=np.float64)
        for set_id in np.unique(set_arr):
            sid = int(set_id)
            if sid not in score_ranges:
                raise ValueError(f"essay_set không hợp lệ: {sid} (cần thuộc {sorted(score_ranges)})")
            mask = set_arr == sid
            mins[mask], maxs[mask] = score_ranges[sid]
        norm = np.clip((raw_arr - mins) / (maxs - mins), 0.0, 1.0)

    return float(norm.item()) if is_scalar else norm


def denormalize_asap_score(
    norm_scores: float | Sequence[float] | np.ndarray,
    essay_sets: int | Sequence[int] | np.ndarray,
    score_ranges: Mapping[int, tuple[int, int]] = ASAP_SCORE_RANGES,
) -> int | np.ndarray:
    """
    Quy đổi ngược điểm chuẩn hóa [0, 1] về thang điểm nguyên gốc từng bộ đề ASAP:
        y_raw_hat = clip(round(y_norm * (raw_max - raw_min) + raw_min), raw_min, raw_max)
    Hỗ trợ cả giá trị đơn (trả về int) và mảng 1 chiều (trả về np.ndarray int64).
    """
    is_scalar = np.isscalar(norm_scores) and np.isscalar(essay_sets)
    norm_arr = np.asarray(norm_scores, dtype=np.float64)
    set_arr = np.asarray(essay_sets, dtype=np.int64)

    if set_arr.ndim == 0:
        set_id = int(set_arr.item())
        if set_id not in score_ranges:
            raise ValueError(f"essay_set không hợp lệ: {set_id} (cần thuộc {sorted(score_ranges)})")
        r_min, r_max = score_ranges[set_id]
        raw_hat = np.clip(np.round(norm_arr * (r_max - r_min) + r_min), r_min, r_max).astype(np.int64)
    else:
        if norm_arr.shape != set_arr.shape:
            raise ValueError(f"Kích thước không khớp: norm_scores={norm_arr.shape}, essay_sets={set_arr.shape}")
        mins = np.empty_like(norm_arr, dtype=np.float64)
        maxs = np.empty_like(norm_arr, dtype=np.float64)
        for set_id in np.unique(set_arr):
            sid = int(set_id)
            if sid not in score_ranges:
                raise ValueError(f"essay_set không hợp lệ: {sid} (cần thuộc {sorted(score_ranges)})")
            mask = set_arr == sid
            mins[mask], maxs[mask] = score_ranges[sid]
        raw_hat = np.clip(np.round(norm_arr * (maxs - mins) + mins), mins, maxs).astype(np.int64)

    return int(raw_hat.item()) if is_scalar else raw_hat


def to_scale_10(norm_scores: float | Sequence[float] | np.ndarray, decimals: int = 1) -> float | np.ndarray:
    """Chuyển điểm chuẩn hóa [0, 1] sang thang điểm hiển thị 0–10 cho giáo viên."""
    is_scalar = np.isscalar(norm_scores)
    arr = np.clip(np.asarray(norm_scores, dtype=np.float64), 0.0, 1.0) * 10.0
    scaled = np.round(arr, decimals=decimals)
    return float(scaled.item()) if is_scalar else scaled


# =============================================================================
# 2. CÁC ĐỘ ĐO ĐÁNH GIÁ CHUẨN (QWK, RMSE, MAE, PEARSON r, SPEARMAN rho)
# =============================================================================

def _as_1d_float_pair(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Kích thước y_true {yt.shape} khác y_pred {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Mảng đầu vào không được rỗng.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Phát hiện giá trị NaN hoặc Inf trong y_true / y_pred.")
    return yt, yp


def compute_qwk(
    y_true: Sequence[int | float] | np.ndarray,
    y_pred: Sequence[int | float] | np.ndarray,
    min_rating: int | None = None,
    max_rating: int | None = None,
) -> float:
    """
    Tính Quadratic Weighted Kappa (QWK) chuẩn Kaggle ASAP:
        kappa = 1 - sum(W * O) / sum(W * E), với W[i, j] = (i - j)^2 / (N - 1)^2.

    Tham số:
        y_true: Điểm nguyên thực tế (sẽ được làm tròn về số nguyên nếu là float).
        y_pred: Điểm nguyên dự đoán (sẽ được làm tròn & clip về [min_rating, max_rating]).
        min_rating, max_rating: Biên thang điểm nguyên của bộ đề (khuyến nghị truyền đúng rubric
            để giữ đầy đủ các mức điểm liên tiếp, khớp hoàn toàn với
            `sklearn.metrics.cohen_kappa_score(..., labels=range(min, max+1), weights='quadratic')`).
    """
    yt_f, yp_f = _as_1d_float_pair(y_true, y_pred)
    yt = np.rint(yt_f).astype(np.int64)
    yp = np.rint(yp_f).astype(np.int64)

    lo = int(min(yt.min(), yp.min())) if min_rating is None else int(min_rating)
    hi = int(max(yt.max(), yp.max())) if max_rating is None else int(max_rating)
    if hi < lo:
        raise ValueError(f"max_rating ({hi}) nhỏ hơn min_rating ({lo}).")

    yt = np.clip(yt, lo, hi)
    yp = np.clip(yp, lo, hi)

    num_ratings = hi - lo + 1
    if num_ratings <= 1:
        return 1.0 if np.array_equal(yt, yp) else 0.0

    # Ma trận nhầm lẫn quan sát O[i, j]
    yt_idx = yt - lo
    yp_idx = yp - lo
    conf_mat = np.zeros((num_ratings, num_ratings), dtype=np.float64)
    np.add.at(conf_mat, (yt_idx, yp_idx), 1.0)

    # Phân phối biên và ma trận kỳ vọng E[i, j] = hist_true[i] * hist_pred[j] / n_samples
    hist_true = conf_mat.sum(axis=1)
    hist_pred = conf_mat.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / float(yt.size)

    # Ma trận trọng số bậc hai W[i, j] = ((i - j) / (N - 1))^2
    grid = np.arange(num_ratings, dtype=np.float64)
    weights = ((grid[:, None] - grid[None, :]) / float(num_ratings - 1)) ** 2

    numerator = float(np.sum(weights * conf_mat))
    denominator = float(np.sum(weights * expected))

    if denominator == 0.0:
        return 1.0 if numerator == 0.0 else 0.0

    return float(1.0 - numerator / denominator)


def compute_rmse(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    scale: float = 1.0,
) -> float:
    """Tính Root Mean Squared Error (đặt scale=10.0 để báo cáo trên thang 0–10)."""
    yt, yp = _as_1d_float_pair(y_true, y_pred)
    diff = (yp - yt) * float(scale)
    return float(np.sqrt(np.mean(diff * diff)))


def compute_mae(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    scale: float = 1.0,
) -> float:
    """Tính Mean Absolute Error (đặt scale=10.0 để báo cáo trên thang 0–10)."""
    yt, yp = _as_1d_float_pair(y_true, y_pred)
    return float(np.mean(np.abs((yp - yt) * float(scale))))


def compute_pearson(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    """Tính hệ số tương quan Pearson r (trả về 0.0 an toàn nếu một trong hai chuỗi hằng số)."""
    yt, yp = _as_1d_float_pair(y_true, y_pred)
    if yt.size < 2:
        return 0.0
    yt_c = yt - yt.mean()
    yp_c = yp - yp.mean()
    denom = float(np.sqrt(np.sum(yt_c * yt_c) * np.sum(yp_c * yp_c)))
    if denom < 1e-12:
        return 0.0
    r_val = float(np.sum(yt_c * yp_c) / denom)
    return float(np.clip(r_val, -1.0, 1.0))


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Xếp hạng trung bình khi hòa (average tie-breaking), khớp chính xác scipy.stats.rankdata."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        # Hạng trung bình 1-based cho nhóm hòa từ vị trí i đến j-1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_spearman(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    """Tính hệ số tương quan thứ hạng Spearman rho (trả về 0.0 an toàn nếu chuỗi hằng số)."""
    yt, yp = _as_1d_float_pair(y_true, y_pred)
    if yt.size < 2:
        return 0.0
    return compute_pearson(_rankdata_average(yt), _rankdata_average(yp))


def evaluate_prompt_qwk(
    y_true_norm: Sequence[float] | np.ndarray,
    y_pred_norm: Sequence[float] | np.ndarray,
    essay_sets: Sequence[int] | np.ndarray,
    score_ranges: Mapping[int, tuple[int, int]] = ASAP_SCORE_RANGES,
    y_true_raw: Sequence[int | float] | np.ndarray | None = None,
) -> tuple[float, dict[int, float]]:
    """
    Quy đổi ngược điểm chuẩn hóa về thang nguyên từng bộ đề ASAP và tính QWK cho từng prompt
    cùng Mean QWK (trung bình không trọng số qua các bộ đề có mặt).
    """
    yt_norm, yp_norm = _as_1d_float_pair(y_true_norm, y_pred_norm)
    sets_arr = np.asarray(essay_sets, dtype=np.int64).reshape(-1)
    if sets_arr.shape != yt_norm.shape:
        raise ValueError(f"Kích thước essay_sets {sets_arr.shape} khác y_true {yt_norm.shape}.")

    if y_true_raw is not None:
        yt_raw_all = np.rint(np.asarray(y_true_raw, dtype=np.float64).reshape(-1)).astype(np.int64)
        if yt_raw_all.shape != yt_norm.shape:
            raise ValueError("Kích thước y_true_raw không khớp y_true_norm.")
    else:
        yt_raw_all = np.asarray(
            denormalize_asap_score(yt_norm, sets_arr, score_ranges=score_ranges),
            dtype=np.int64,
        )

    yp_raw_all = np.asarray(
        denormalize_asap_score(yp_norm, sets_arr, score_ranges=score_ranges),
        dtype=np.int64,
    )

    per_prompt: dict[int, float] = {}
    for set_id in sorted(int(s) for s in np.unique(sets_arr)):
        if set_id not in score_ranges:
            raise ValueError(f"essay_set không hợp lệ: {set_id}")
        r_min, r_max = score_ranges[set_id]
        mask = sets_arr == set_id
        per_prompt[set_id] = compute_qwk(
            yt_raw_all[mask],
            yp_raw_all[mask],
            min_rating=r_min,
            max_rating=r_max,
        )

    mean_qwk = float(np.mean(list(per_prompt.values()))) if per_prompt else 0.0
    return mean_qwk, per_prompt


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    essay_sets: Sequence[int] | np.ndarray,
    weights: np.ndarray | None = None,
    score_ranges: Mapping[int, tuple[int, int]] = ASAP_SCORE_RANGES,
    y_true_raw_overall: Sequence[int | float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Đánh giá tổng hợp chuẩn cho cả 4 đầu ra Multi-Task (Overall, Grammar, Vocabulary, Coherence)
    dùng chung cho Baseline 1 (Ridge/LightGBM), Baseline 2 (BERT-base) và Proposed (DeBERTa-v3).

    Tham số:
        y_true: Mảng shape (N, 4) nhãn chuẩn hóa [0, 1] theo thứ tự TARGET_NAMES.
        y_pred: Mảng shape (N, 4) dự đoán chuẩn hóa [0, 1] theo thứ tự TARGET_NAMES.
        essay_sets: Mảng shape (N,) mã bộ đề ASAP (1..8).
        weights: Mảng shape (N, 4) mặt nạ trọng số w_* (mẫu có w[:, t] <= 0 sẽ bị loại khỏi
                 độ đo tiêu chí t, ví dụ essay_id=4365 thiếu nhãn ASAP++). Nếu None, dùng toàn 1.0.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sets_arr = np.asarray(essay_sets, dtype=np.int64).reshape(-1)

    if yt.ndim != 2 or yt.shape[1] != len(TARGET_NAMES):
        raise ValueError(f"y_true phải có shape (N, 4), nhận được {yt.shape}.")
    if yp.shape != yt.shape:
        raise ValueError(f"y_pred có shape {yp.shape} khác y_true {yt.shape}.")
    if sets_arr.shape[0] != yt.shape[0]:
        raise ValueError(f"essay_sets có {sets_arr.shape[0]} phần tử, khác N={yt.shape[0]}.")

    if weights is None:
        w = np.ones_like(yt, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != yt.shape:
            raise ValueError(f"weights có shape {w.shape} khác y_true {yt.shape}.")

    # 1. Tính QWK theo từng prompt cho đầu ra Overall (chỉ trên mẫu có w_overall > 0)
    ov_mask = w[:, 0] > 0.0
    yt_raw_ov = (
        np.asarray(y_true_raw_overall, dtype=np.float64).reshape(-1)[ov_mask]
        if y_true_raw_overall is not None
        else None
    )
    mean_qwk, per_prompt_qwk = evaluate_prompt_qwk(
        yt[ov_mask, 0],
        yp[ov_mask, 0],
        sets_arr[ov_mask],
        score_ranges=score_ranges,
        y_true_raw=yt_raw_ov,
    )

    # 2. Tính RMSE (0–10 & 0–1), MAE (0–10 & 0–1), Pearson r và Spearman rho cho từng đầu ra
    per_target: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(TARGET_NAMES):
        mask = w[:, idx] > 0.0
        n_valid = int(np.sum(mask))
        if n_valid == 0:
            per_target[name] = {
                "n_valid": 0,
                "rmse_01": 0.0,
                "mae_01": 0.0,
                "rmse_10": 0.0,
                "mae_10": 0.0,
                "pearson": 0.0,
                "spearman": 0.0,
            }
            continue

        yt_t = yt[mask, idx]
        yp_t = yp[mask, idx]
        per_target[name] = {
            "n_valid": n_valid,
            "rmse_01": compute_rmse(yt_t, yp_t, scale=1.0),
            "mae_01": compute_mae(yt_t, yp_t, scale=1.0),
            "rmse_10": compute_rmse(yt_t, yp_t, scale=10.0),
            "mae_10": compute_mae(yt_t, yp_t, scale=10.0),
            "pearson": compute_pearson(yt_t, yp_t),
            "spearman": compute_spearman(yt_t, yp_t),
        }

    mean_trait_pearson = float(np.mean([per_target[t]["pearson"] for t in TRAIT_NAMES]))
    mean_trait_spearman = float(np.mean([per_target[t]["spearman"] for t in TRAIT_NAMES]))

    return {
        "mean_qwk": mean_qwk,
        "per_prompt_qwk": per_prompt_qwk,
        "overall_rmse_10": float(per_target["overall"]["rmse_10"]),
        "overall_mae_10": float(per_target["overall"]["mae_10"]),
        "overall_pearson": float(per_target["overall"]["pearson"]),
        "overall_spearman": float(per_target["overall"]["spearman"]),
        "mean_trait_pearson": mean_trait_pearson,
        "mean_trait_spearman": mean_trait_spearman,
        "per_target": per_target,
    }


def format_metrics_summary(metrics: Mapping[str, Any], title: str = "Kết quả Đánh giá AES") -> str:
    """Định dạng bảng tóm tắt dễ đọc cho terminal / log huấn luyện."""
    lines = [
        f"=== {title} ===",
        f"  Mean QWK (Overall)   : {metrics['mean_qwk']:.4f}",
        f"  Overall RMSE (0–10)  : {metrics['overall_rmse_10']:.4f} | MAE (0–10): {metrics['overall_mae_10']:.4f}",
        f"  Overall Pearson r    : {metrics['overall_pearson']:.4f} | Spearman rho: {metrics['overall_spearman']:.4f}",
        f"  Mean 3-Trait Pearson : {metrics['mean_trait_pearson']:.4f} | Spearman rho: {metrics['mean_trait_spearman']:.4f}",
        "  Chi tiết từng tiêu chí:",
    ]
    for name in TARGET_NAMES:
        m = metrics["per_target"][name]
        lines.append(
            f"    - {name:<10} (n={m['n_valid']:>5}): "
            f"RMSE10={m['rmse_10']:.4f} | MAE10={m['mae_10']:.4f} | "
            f"r={m['pearson']:.4f} | rho={m['spearman']:.4f}"
        )
    if metrics.get("per_prompt_qwk"):
        prompt_str = ", ".join(
            f"S{sid}={val:.4f}" for sid, val in sorted(metrics["per_prompt_qwk"].items())
        )
        lines.append(f"  QWK từng Set         : {prompt_str}")
    return "\n".join(lines)


# =============================================================================
# 3. HÀM MẤT MÁT WEIGHTED MASKED SMOOTH L1 + BATCH PEARSON LOSS (Mục 3.2)
# =============================================================================

@dataclass(frozen=True)
class LossBreakdown:
    """Chi tiết thành phần hàm mất mát để theo dõi hội tụ khi huấn luyện."""
    total: float
    reg: float
    corr: float


def compute_multitask_loss_numpy(
    preds: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.2,
    beta: float = 0.1,
    eps: float = 1e-8,
) -> LossBreakdown:
    """
    Phiên bản NumPy tham chiếu chính xác 100% công thức Weighted Masked Smooth L1 + Batch Pearson Loss:
        L_reg   = sum(w * SmoothL1(y_hat, y; beta)) / (sum(w) + eps)
        L_corr  = mean_{t trong cac tac vu hop le} (1 - WeightedPearson(y_hat[:, t], y[:, t], w[:, t]))
        L_total = L_reg + alpha * L_corr

    An toàn ngay cả khi ô bị che (w_{i,t} == 0) chứa NaN.
    """
    p = np.asarray(preds, dtype=np.float64)
    t_raw = np.asarray(targets, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)

    if p.shape != t_raw.shape or p.shape != w.shape or p.ndim != 2:
        raise ValueError(f"preds {p.shape}, targets {t_raw.shape}, weights {w.shape} phải cùng shape (B, T).")
    if beta <= 0.0:
        raise ValueError(f"beta phải > 0, nhận được {beta}.")

    # Thay giá trị tại ô bị che (w == 0) bằng 0.0 trước khi tính để tránh 0.0 * NaN = NaN
    valid_mask = w > 0.0
    t = np.where(valid_mask, t_raw, 0.0)

    # 1. Weighted Masked Smooth L1 (khớp chuẩn torch.nn.functional.smooth_l1_loss với beta)
    abs_diff = np.abs(p - t)
    smooth_l1 = np.where(abs_diff < beta, 0.5 * (abs_diff ** 2) / beta, abs_diff - 0.5 * beta)
    l_reg = float(np.sum(w * smooth_l1) / (np.sum(w) + eps))

    # 2. Weighted Masked Batch Pearson Correlation Loss
    num_tasks = p.shape[1]
    corr_losses: list[float] = []
    for col in range(num_tasks):
        w_col = w[:, col]
        active = w_col > 0.0
        if int(np.sum(active)) < 2:
            continue
        w_sum = float(np.sum(w_col))
        if w_sum <= eps:
            continue

        x = p[:, col]
        y = t[:, col]
        mean_x = float(np.sum(w_col * x) / w_sum)
        mean_y = float(np.sum(w_col * y) / w_sum)
        dx = x - mean_x
        dy = y - mean_y

        cov = float(np.sum(w_col * dx * dy))
        var_x = float(np.sum(w_col * dx * dx))
        var_y = float(np.sum(w_col * dy * dy))
        if var_y <= eps:
            # Batch có nhãn mục tiêu hằng số -> bỏ qua thành phần tương quan của task này
            continue

        pearson_r = cov / float(np.sqrt((var_x + eps) * (var_y + eps)))
        pearson_r = float(np.clip(pearson_r, -1.0, 1.0))
        corr_losses.append(1.0 - pearson_r)

    l_corr = float(np.mean(corr_losses)) if corr_losses else 0.0
    l_total = float(l_reg + alpha * l_corr)
    return LossBreakdown(total=l_total, reg=l_reg, corr=l_corr)


if TORCH_AVAILABLE:

    def weighted_masked_smooth_l1_loss(
        preds: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        beta: float = 0.1,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        Tính Weighted Masked Smooth L1 Loss trên PyTorch Tensor shape (B, T):
            L_reg = sum(w * SmoothL1(preds, targets; beta)) / (sum(w) + eps)
        Tự động bảo vệ không cho NaN tại ô có w == 0 lan truyền ngược vào gradient.
        """
        w = torch.clamp(weights.to(dtype=preds.dtype), min=0.0)
        safe_targets = torch.where(w > 0.0, targets.to(dtype=preds.dtype), torch.zeros_like(preds))
        per_elem = F.smooth_l1_loss(preds, safe_targets, reduction="none", beta=beta)
        return (w * per_elem).sum() / (w.sum() + eps)

    def weighted_batch_pearson_loss(
        preds: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        Tính Weighted Masked Batch Pearson Correlation Loss trên PyTorch Tensor shape (B, T):
            L_corr = mean_t (1 - WeightedPearson(preds[:, t], targets[:, t], w[:, t]))
        - Giữ gradient trơn, hữu hạn ngay cả khi batch đầu có phương sai dự đoán bằng 0.
        - Bỏ qua an toàn task có < 2 mẫu hợp lệ hoặc nhãn mục tiêu trong batch bị hằng số.
        """
        w = torch.clamp(weights.to(dtype=preds.dtype), min=0.0)
        safe_targets = torch.where(w > 0.0, targets.to(dtype=preds.dtype), torch.zeros_like(preds))

        task_losses: list[torch.Tensor] = []
        for col in range(preds.shape[1]):
            w_col = w[:, col]
            if int((w_col > 0.0).sum().item()) < 2:
                continue
            w_sum = w_col.sum()
            if float(w_sum.item()) <= eps:
                continue

            x = preds[:, col]
            y = safe_targets[:, col]
            mean_x = (w_col * x).sum() / w_sum
            mean_y = (w_col * y).sum() / w_sum
            dx = x - mean_x
            dy = y - mean_y

            var_y = (w_col * dy * dy).sum()
            if float(var_y.item()) <= eps:
                continue

            var_x = (w_col * dx * dx).sum()
            cov = (w_col * dx * dy).sum()
            pearson_r = cov / torch.sqrt((var_x + eps) * (var_y + eps))
            pearson_r = torch.clamp(pearson_r, min=-1.0, max=1.0)
            task_losses.append(1.0 - pearson_r)

        if not task_losses:
            return preds.sum() * 0.0
        return torch.stack(task_losses).mean()

    class WeightedMaskedMultiTaskLoss(nn.Module):
        """
        Hàm mất mát kết hợp cho BERT-base (M2) và DeBERTa-v3-base (M3) theo Mục 3.2:
            L_total = L_reg (Weighted Masked Smooth L1) + alpha * L_corr (Batch Pearson Loss)

        Tham số mặc định:
            alpha = 0.2 : Hệ số cân bằng thành phần tương quan Pearson (khớp đặc tả).
            beta  = 0.1 : Ngưỡng chuyển bậc L2 -> L1 của SmoothL1 (phù hợp thang chuẩn hóa [0, 1]).
            eps   = 1e-8: Hằng ổn định số học tránh chia 0 / căn bậc hai đạo hàm vô cực.
        """

        def __init__(self, alpha: float = 0.2, beta: float = 0.1, eps: float = 1e-8) -> None:
            super().__init__()
            if alpha < 0.0:
                raise ValueError(f"alpha phải >= 0, nhận được {alpha}.")
            if beta <= 0.0:
                raise ValueError(f"beta phải > 0, nhận được {beta}.")
            self.alpha = float(alpha)
            self.beta = float(beta)
            self.eps = float(eps)

        def forward(
            self,
            preds: torch.Tensor,
            targets: torch.Tensor,
            weights: torch.Tensor,
            return_components: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
            l_reg = weighted_masked_smooth_l1_loss(
                preds, targets, weights, beta=self.beta, eps=self.eps
            )
            l_corr = weighted_batch_pearson_loss(
                preds, targets, weights, eps=self.eps
            )
            l_total = l_reg + self.alpha * l_corr

            if return_components:
                components = {
                    "loss_total": float(l_total.detach().item()),
                    "loss_reg": float(l_reg.detach().item()),
                    "loss_corr": float(l_corr.detach().item()),
                }
                return l_total, components
            return l_total

else:

    class WeightedMaskedMultiTaskLoss:  # type: ignore[no-redef]
        """Lớp giữ chỗ khi chưa cài PyTorch — nhắc cài torch cho M2 (BERT) / M3 (DeBERTa-v3)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "Chưa cài đặt PyTorch (`torch`). Vui lòng cài `torch` để dùng "
                "`WeightedMaskedMultiTaskLoss`, hoặc dùng `compute_multitask_loss_numpy()`."
            )
