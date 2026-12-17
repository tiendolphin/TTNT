"""
training/test_losses_and_metrics.py — Bộ kiểm thử đơn vị (Unit Tests) cho losses_and_metrics.py.

Kiểm chứng toàn diện bằng dữ liệu giả (synthetic data) theo docs/taskboard.md (T2.2)
và docs/roadmap.md (Mục 3 - Giai đoạn 2):
1. Quy đổi thang điểm ASAP (normalize / denormalize / to_scale_10 / biên cắt clip).
2. Độ đo QWK: khớp công thức giải tích bằng tay, đối xứng, đơn điệu phạt bậc 2, ca biên hằng số,
   và đối chiếu chéo (< 1e-12) với `sklearn.metrics.cohen_kappa_score(..., weights="quadratic")`.
3. Độ đo RMSE, MAE, Pearson r, Spearman rho (kể cả xử lý hạng hòa) và đối chiếu chéo với `scipy.stats`.
4. Bộ tổng hợp `evaluate_predictions()` với mặt nạ `w_* = 0` và Mean QWK không trọng số theo prompt.
5. Hàm mất mát Weighted Masked Smooth L1 + Batch Pearson Loss: kiểm chứng giải tích vùng bậc 2/bậc 1,
   tính bất biến & an toàn trước NaN tại ô có `w = 0`, đạo hàm số bằng 0 tại ô bị che, batch size = 1,
   và kiểm chứng autograd PyTorch (khi đã cài `torch`).

Cách chạy:
    python -m unittest training/test_losses_and_metrics.py -v
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

# Đảm bảo import được package `training` dù chạy từ thư mục gốc hay từ thư mục `training/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.losses_and_metrics import (
    ASAP_SCORE_RANGES,
    TARGET_NAMES,
    TORCH_AVAILABLE,
    WeightedMaskedMultiTaskLoss,
    compute_mae,
    compute_multitask_loss_numpy,
    compute_pearson,
    compute_qwk,
    compute_rmse,
    compute_spearman,
    denormalize_asap_score,
    evaluate_predictions,
    evaluate_prompt_qwk,
    format_metrics_summary,
    load_asap_score_ranges,
    normalize_asap_score,
    to_scale_10,
)

SKLEARN_AVAILABLE = importlib.util.find_spec("sklearn") is not None
SCIPY_AVAILABLE = importlib.util.find_spec("scipy") is not None


class TestScoreScalingAndDenormalization(unittest.TestCase):
    """Kiểm thử chuẩn hóa [0, 1], quy đổi ngược điểm nguyên ASAP và thang 0–10."""

    def test_load_asap_score_ranges_matches_prompts_json(self) -> None:
        loaded = load_asap_score_ranges()
        self.assertEqual(loaded, ASAP_SCORE_RANGES)
        self.assertEqual(set(loaded.keys()), set(range(1, 9)))

    def test_scalar_normalize_and_denormalize_boundaries(self) -> None:
        for set_id, (r_min, r_max) in ASAP_SCORE_RANGES.items():
            self.assertAlmostEqual(normalize_asap_score(r_min, set_id), 0.0, places=12)
            self.assertAlmostEqual(normalize_asap_score(r_max, set_id), 1.0, places=12)
            self.assertEqual(denormalize_asap_score(0.0, set_id), r_min)
            self.assertEqual(denormalize_asap_score(1.0, set_id), r_max)

    def test_vectorized_lossless_roundtrip_all_integer_scores(self) -> None:
        raw_list: list[int] = []
        set_list: list[int] = []
        for set_id, (r_min, r_max) in ASAP_SCORE_RANGES.items():
            for score in range(r_min, r_max + 1):
                raw_list.append(score)
                set_list.append(set_id)

        raw_arr = np.array(raw_list, dtype=np.int64)
        set_arr = np.array(set_list, dtype=np.int64)
        norm_arr = normalize_asap_score(raw_arr, set_arr)
        restored = denormalize_asap_score(norm_arr, set_arr)

        self.assertTrue(np.all((norm_arr >= 0.0) & (norm_arr <= 1.0)))
        np.testing.assert_array_equal(restored, raw_arr)

    def test_out_of_bounds_clipping(self) -> None:
        self.assertEqual(denormalize_asap_score(-0.35, 1), 2)
        self.assertEqual(denormalize_asap_score(1.42, 1), 12)
        self.assertEqual(denormalize_asap_score(-10.0, 8), 0)
        self.assertEqual(denormalize_asap_score(2.5, 8), 60)

        vec = denormalize_asap_score(np.array([-0.5, 0.5, 1.8]), np.array([1, 2, 3]))
        np.testing.assert_array_equal(vec, np.array([2, 4, 3]))

    def test_to_scale_10(self) -> None:
        self.assertEqual(to_scale_10(0.0), 0.0)
        self.assertEqual(to_scale_10(1.0), 10.0)
        self.assertEqual(to_scale_10(0.736), 7.4)
        self.assertEqual(to_scale_10(-0.2), 0.0)
        self.assertEqual(to_scale_10(1.3), 10.0)
        arr = to_scale_10(np.array([-0.1, 0.255, 0.844, 1.2]))
        np.testing.assert_allclose(arr, np.array([0.0, 2.6, 8.4, 10.0]))

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_asap_score(5, 99)
        with self.assertRaises(ValueError):
            denormalize_asap_score(0.5, 0)
        with self.assertRaises(ValueError):
            denormalize_asap_score(np.array([0.1, 0.2]), np.array([1, 2, 3]))


class TestQWKMetric(unittest.TestCase):
    """Kiểm thử Quadratic Weighted Kappa (giải tích, tính chất toán học & đối chiếu sklearn)."""

    def test_qwk_analytical_hand_calculated(self) -> None:
        # y_true = [0, 1, 2, 2], y_pred = [0, 2, 2, 1], thang [0, 2]
        # sum(W * O) = 0.500, sum(W * E) = 1.375 -> kappa = 1 - 0.5/1.375 = 7/11
        qwk = compute_qwk([0, 1, 2, 2], [0, 2, 2, 1], min_rating=0, max_rating=2)
        self.assertAlmostEqual(qwk, 7.0 / 11.0, places=12)

    def test_qwk_perfect_agreement_is_one(self) -> None:
        for set_id, (lo, hi) in ASAP_SCORE_RANGES.items():
            scores = np.arange(lo, hi + 1)
            self.assertAlmostEqual(compute_qwk(scores, scores, min_rating=lo, max_rating=hi), 1.0, places=12)

    def test_qwk_symmetry_and_quadratic_penalty_order(self) -> None:
        y_true = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y_near = np.array([0, 1, 2, 3, 4, 6, 6, 7, 8, 9, 10])  # lệch 1 điểm
        y_far = np.array([0, 1, 2, 3, 4, 9, 6, 7, 8, 9, 10])   # lệch 4 điểm

        qwk_near = compute_qwk(y_true, y_near, min_rating=0, max_rating=10)
        qwk_far = compute_qwk(y_true, y_far, min_rating=0, max_rating=10)
        qwk_sym = compute_qwk(y_near, y_true, min_rating=0, max_rating=10)

        self.assertAlmostEqual(qwk_near, qwk_sym, places=12)
        self.assertGreater(qwk_near, qwk_far)

    def test_qwk_anti_agreement_is_negative(self) -> None:
        y_true = np.array([0, 0, 1, 2, 3, 3])
        y_inv = np.array([3, 3, 2, 1, 0, 0])
        qwk = compute_qwk(y_true, y_inv, min_rating=0, max_rating=3)
        self.assertLess(qwk, 0.0)

    def test_qwk_constant_edge_cases(self) -> None:
        # Cả hai hằng số khớp nhau -> 1.0
        self.assertEqual(compute_qwk([3, 3, 3, 3], [3, 3, 3, 3], min_rating=1, max_rating=6), 1.0)
        # Dự đoán hằng số trên nhãn biến thiên -> 0.0
        self.assertAlmostEqual(compute_qwk([1, 2, 3, 4], [2, 2, 2, 2], min_rating=1, max_rating=6), 0.0, places=12)

    @unittest.skipUnless(SKLEARN_AVAILABLE, "Bỏ qua đối chiếu chéo vì chưa cài scikit-learn")
    def test_qwk_matches_sklearn_cohen_kappa_across_all_8_prompts(self) -> None:
        from sklearn.metrics import cohen_kappa_score

        rng = np.random.default_rng(2026)
        for set_id, (lo, hi) in ASAP_SCORE_RANGES.items():
            for trial in range(5):
                n = 60 if trial < 4 else 12  # trial cuối ít mẫu để kiểm tra thiếu mức điểm trung gian
                yt = rng.integers(lo, hi + 1, size=n)
                yp = np.clip(yt + rng.integers(-2, 3, size=n), lo, hi)
                # Bỏ qua trường hợp ngẫu nhiên cực hiếm cả hai mảng cùng hằng số
                if np.unique(yt).size == 1 and np.unique(yp).size == 1:
                    continue
                qwk_ours = compute_qwk(yt, yp, min_rating=lo, max_rating=hi)
                qwk_sk = float(
                    cohen_kappa_score(yt, yp, labels=list(range(lo, hi + 1)), weights="quadratic")
                )
                self.assertAlmostEqual(
                    qwk_ours,
                    qwk_sk,
                    places=12,
                    msg=f"Lệch QWK vs sklearn tại Set {set_id}, trial {trial}",
                )

    def test_qwk_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_qwk([], [])
        with self.assertRaises(ValueError):
            compute_qwk([1, 2], [1, 2, 3])
        with self.assertRaises(ValueError):
            compute_qwk([1.0, np.nan], [1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_qwk([1, 2], [1, 2], min_rating=5, max_rating=2)


class TestRegressionAndCorrelationMetrics(unittest.TestCase):
    """Kiểm thử RMSE, MAE, Pearson r và Spearman rho (kể cả hòa và đối chiếu scipy)."""

    def test_rmse_and_mae_exact_scales(self) -> None:
        yt = np.array([0.2, 0.5, 0.8])
        yp = np.array([0.3, 0.5, 0.6])
        self.assertAlmostEqual(compute_rmse(yt, yp, scale=1.0), np.sqrt((0.01 + 0.0 + 0.04) / 3.0), places=12)
        self.assertAlmostEqual(compute_rmse(yt, yp, scale=10.0), np.sqrt((1.0 + 0.0 + 4.0) / 3.0), places=12)
        self.assertAlmostEqual(compute_mae(yt, yp, scale=1.0), 0.1, places=12)
        self.assertAlmostEqual(compute_mae(yt, yp, scale=10.0), 1.0, places=12)

    def test_pearson_and_spearman_properties(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        # Biến đổi phi tuyến đơn điệu tăng: Spearman = 1.0, Pearson < 1.0
        y_cubic = x ** 3
        self.assertAlmostEqual(compute_spearman(x, y_cubic), 1.0, places=12)
        self.assertLess(compute_pearson(x, y_cubic), 1.0)

        # Nghịch biến tuyệt đối
        self.assertAlmostEqual(compute_pearson(x, -2.0 * x + 7.0), -1.0, places=12)
        self.assertAlmostEqual(compute_spearman(x, -x), -1.0, places=12)

        # Ca biên hằng số / 1 phần tử -> 0.0 an toàn, không NaN
        self.assertEqual(compute_pearson([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]), 0.0)
        self.assertEqual(compute_spearman([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]), 0.0)
        self.assertEqual(compute_pearson([0.5], [0.5]), 0.0)
        self.assertEqual(compute_spearman([0.5], [0.5]), 0.0)

    @unittest.skipUnless(SCIPY_AVAILABLE, "Bỏ qua đối chiếu chéo vì chưa cài scipy")
    def test_pearson_and_spearman_match_scipy_with_ties(self) -> None:
        from scipy.stats import pearsonr, spearmanr

        rng = np.random.default_rng(123)
        for trial in range(25):
            if trial % 2 == 0:
                # Điểm liên tục
                yt = rng.uniform(0.0, 1.0, size=80)
                yp = 0.7 * yt + rng.normal(0.0, 0.15, size=80)
            else:
                # Điểm rời rạc nhiều giá trị hòa (giống ASAP++ thang 0–3)
                yt = rng.integers(0, 4, size=80).astype(np.float64)
                yp = np.clip(yt + rng.integers(-1, 2, size=80), 0, 3).astype(np.float64)

            self.assertAlmostEqual(compute_pearson(yt, yp), float(pearsonr(yt, yp).statistic), places=12)
            self.assertAlmostEqual(compute_spearman(yt, yp), float(spearmanr(yt, yp).statistic), places=12)


class TestEvaluatePredictionsAggregator(unittest.TestCase):
    """Kiểm thử hàm tổng hợp `evaluate_predictions()` và `evaluate_prompt_qwk()`."""

    def test_masked_sample_excluded_from_trait_metrics_only(self) -> None:
        # 6 mẫu thuộc Set 1 (3 mẫu) và Set 2 (3 mẫu); mẫu cuối có w_trait = 0 (thiếu nhãn trait)
        y_true = np.array([
            [0.2, 0.2, 0.2, 0.2],
            [0.5, 0.5, 0.5, 0.5],
            [0.8, 0.8, 0.8, 0.8],
            [0.2, 0.2, 0.2, 0.2],
            [0.6, 0.6, 0.6, 0.6],
            [0.8, 0.0, 0.0, 0.0],  # mẫu bị che trait (giống essay_id=4365)
        ])
        y_pred = y_true.copy()
        # Dự đoán sai lệch rất lớn tại ô bị che (w == 0) để xác nhận hàm loại bỏ hoàn toàn ô đó
        y_pred[5, 1:] = 0.99
        weights = np.ones_like(y_true)
        weights[5, 1:] = 0.0
        essay_sets = np.array([1, 1, 1, 2, 2, 2])

        res = evaluate_predictions(y_true, y_pred, essay_sets, weights=weights)
        self.assertAlmostEqual(res["mean_qwk"], 1.0, places=12)
        self.assertEqual(res["per_target"]["overall"]["n_valid"], 6)
        for trait in ("grammar", "vocabulary", "coherence"):
            self.assertEqual(res["per_target"][trait]["n_valid"], 5)
            self.assertAlmostEqual(res["per_target"][trait]["rmse_10"], 0.0, places=12)
            self.assertAlmostEqual(res["per_target"][trait]["pearson"], 1.0, places=12)
            self.assertAlmostEqual(res["per_target"][trait]["spearman"], 1.0, places=12)

        summary = format_metrics_summary(res, title="Unit Test Summary")
        self.assertIn("Mean QWK", summary)
        self.assertIn("S1=1.0000", summary)
        self.assertIn("S2=1.0000", summary)

    def test_mean_qwk_is_unweighted_across_prompts(self) -> None:
        # Set 3 (10 mẫu, QWK hoàn hảo = 1.0) và Set 4 (4 mẫu, QWK = 0.0) -> Mean QWK = 0.5 (không theo cỡ mẫu)
        s3_true = np.array([0, 1, 2, 3, 0, 1, 2, 3, 1, 2]) / 3.0
        s3_pred = s3_true.copy()
        s4_true = np.array([0, 1, 2, 3]) / 3.0
        s4_pred = np.array([1, 1, 1, 1]) / 3.0  # hằng số -> QWK = 0.0

        yt = np.concatenate([s3_true, s4_true])
        yp = np.concatenate([s3_pred, s4_pred])
        sets = np.array([3] * 10 + [4] * 4)

        mean_qwk, per_prompt = evaluate_prompt_qwk(yt, yp, sets)
        self.assertAlmostEqual(per_prompt[3], 1.0, places=12)
        self.assertAlmostEqual(per_prompt[4], 0.0, places=12)
        self.assertAlmostEqual(mean_qwk, 0.5, places=12)


class TestWeightedMaskedMultiTaskLoss(unittest.TestCase):
    """Kiểm thử hàm mất mát Weighted Masked Smooth L1 + Batch Pearson Loss (NumPy & PyTorch)."""

    def test_zero_loss_on_perfect_predictions(self) -> None:
        preds = np.array([
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.5, 0.6],
            [0.9, 0.8, 0.9, 0.8],
        ])
        weights = np.ones_like(preds)
        bd = compute_multitask_loss_numpy(preds, preds.copy(), weights, alpha=0.2, beta=0.1)
        self.assertAlmostEqual(bd.reg, 0.0, places=12)
        self.assertLess(bd.corr, 1e-6)
        self.assertLess(bd.total, 1e-6)

    def test_smooth_l1_exact_analytical_quadratic_and_linear_regions(self) -> None:
        # Kiểm chứng đồng thời cả hai miền |e| < beta (bậc 2) và |e| >= beta (bậc 1) với beta = 0.1
        # Hàng 0: sai số = 0.05 (< 0.1)  -> SmoothL1 = 0.5 * 0.05^2 / 0.1 = 0.0125, w = 1.0
        # Hàng 1: sai số = 0.30 (>= 0.1) -> SmoothL1 = 0.30 - 0.05 = 0.2500, w = 0.5
        # Hàng 2: sai số = 0.90 (bị che) -> w = 0.0 (đóng góp đúng 0)
        preds = np.array([[0.25], [0.80], [0.95]])
        targets = np.array([[0.20], [0.50], [0.05]])
        weights = np.array([[1.0], [0.5], [0.0]])

        bd = compute_multitask_loss_numpy(preds, targets, weights, alpha=0.0, beta=0.1, eps=0.0)
        expected_reg = (1.0 * 0.0125 + 0.5 * 0.25) / (1.0 + 0.5)
        self.assertAlmostEqual(bd.reg, expected_reg, places=12)
        self.assertAlmostEqual(bd.total, expected_reg, places=12)

    def test_batch_pearson_correlation_loss_values(self) -> None:
        y = np.array([[0.1], [0.4], [0.7], [0.9]])
        w = np.ones_like(y)

        # Tương quan thuận tuyệt đối (r = +1 -> L_corr = 0)
        bd_pos = compute_multitask_loss_numpy(y, y, w, alpha=0.2, beta=0.1)
        self.assertAlmostEqual(bd_pos.corr, 0.0, places=6)

        # Tương quan nghịch tuyệt đối (r = -1 -> L_corr = 2.0)
        bd_neg = compute_multitask_loss_numpy(1.0 - y, y, w, alpha=0.2, beta=0.1)
        self.assertAlmostEqual(bd_neg.corr, 2.0, places=6)
        self.assertAlmostEqual(bd_neg.total, bd_neg.reg + 0.2 * bd_neg.corr, places=12)

    def test_mask_zero_invariance_and_nan_safety(self) -> None:
        rng = np.random.default_rng(7)
        preds = rng.uniform(0.1, 0.9, size=(8, 4))
        targets = rng.uniform(0.1, 0.9, size=(8, 4))
        weights = np.array([
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.5, 0.5, 0.7],
            [1.0, 0.0, 0.0, 0.0],  # giống essay_id=4365
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.5, 0.5, 0.7],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.5, 0.5, 0.7],
            [1.0, 1.0, 1.0, 1.0],
        ])

        t_zero = targets.copy()
        t_zero[2, 1:] = 0.0
        t_nan = targets.copy()
        t_nan[2, 1:] = np.nan
        t_huge = targets.copy()
        t_huge[2, 1:] = 9999.0

        b_zero = compute_multitask_loss_numpy(preds, t_zero, weights, alpha=0.2, beta=0.1)
        b_nan = compute_multitask_loss_numpy(preds, t_nan, weights, alpha=0.2, beta=0.1)
        b_huge = compute_multitask_loss_numpy(preds, t_huge, weights, alpha=0.2, beta=0.1)

        self.assertTrue(np.isfinite(b_nan.total))
        self.assertAlmostEqual(b_zero.total, b_nan.total, places=12)
        self.assertAlmostEqual(b_zero.total, b_huge.total, places=12)
        self.assertAlmostEqual(b_zero.reg, b_nan.reg, places=12)
        self.assertAlmostEqual(b_zero.corr, b_nan.corr, places=12)

    def test_batch_size_one_and_constant_targets_are_safe(self) -> None:
        # Batch 1 mẫu -> không thể tính Pearson, L_corr = 0.0 và L_reg bình thường
        bd_one = compute_multitask_loss_numpy(
            np.array([[0.3, 0.4, 0.5, 0.6]]),
            np.array([[0.4, 0.4, 0.5, 0.8]]),
            np.ones((1, 4)),
        )
        self.assertEqual(bd_one.corr, 0.0)
        self.assertGreater(bd_one.reg, 0.0)
        self.assertAlmostEqual(bd_one.total, bd_one.reg, places=12)

        # Batch có nhãn mục tiêu hằng số -> L_corr = 0.0, không NaN
        bd_const = compute_multitask_loss_numpy(
            np.array([[0.2, 0.3], [0.7, 0.8], [0.5, 0.4]]),
            np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]),
            np.ones((3, 2)),
        )
        self.assertEqual(bd_const.corr, 0.0)
        self.assertTrue(np.isfinite(bd_const.total))

    def test_numerical_gradient_zero_on_masked_entries(self) -> None:
        # Xác nhận đạo hàm số dL/d(pred[i, t]) == 0 tuyệt đối tại ô có w[i, t] == 0
        preds = np.array([
            [0.30, 0.40, 0.50, 0.60],
            [0.60, 0.50, 0.40, 0.30],
            [0.80, 0.70, 0.60, 0.50],
        ])
        targets = np.array([
            [0.20, 0.30, 0.40, 0.70],
            [0.50, 0.90, 0.90, 0.90],
            [0.90, 0.80, 0.70, 0.60],
        ])
        weights = np.array([
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],  # che 3 cột trait ở dòng 1
            [1.0, 0.5, 0.5, 0.7],
        ])

        delta = 1e-6
        for col in (1, 2, 3):
            p_plus = preds.copy()
            p_minus = preds.copy()
            p_plus[1, col] += delta
            p_minus[1, col] -= delta
            l_plus = compute_multitask_loss_numpy(p_plus, targets, weights).total
            l_minus = compute_multitask_loss_numpy(p_minus, targets, weights).total
            num_grad = (l_plus - l_minus) / (2.0 * delta)
            self.assertAlmostEqual(num_grad, 0.0, places=10, msg=f"Đạo hàm khác 0 tại ô bị che (1, {col})")

        # Còn tại ô không bị che (0, 0) có pred=0.30 > target=0.20 (và tương quan đã thuận) -> đạo hàm != 0
        p_plus = preds.copy()
        p_minus = preds.copy()
        p_plus[0, 0] += delta
        p_minus[0, 0] -= delta
        g_active = (
            compute_multitask_loss_numpy(p_plus, targets, weights).total
            - compute_multitask_loss_numpy(p_minus, targets, weights).total
        ) / (2.0 * delta)
        self.assertGreater(abs(g_active), 1e-4)

    @unittest.skipUnless(TORCH_AVAILABLE, "Bỏ qua kiểm thử autograd PyTorch vì chưa cài torch")
    def test_pytorch_loss_matches_numpy_and_autograd_masking(self) -> None:
        import torch

        rng = np.random.default_rng(99)
        preds_np = rng.uniform(0.1, 0.9, size=(12, 4))
        targets_np = rng.uniform(0.1, 0.9, size=(12, 4))
        weights_np = np.ones((12, 4), dtype=np.float64)
        weights_np[3, 1:] = 0.0
        weights_np[4:8, 1:3] = 0.5
        weights_np[4:8, 3] = 0.7
        targets_np[3, 1:] = np.nan

        np_bd = compute_multitask_loss_numpy(preds_np, targets_np, weights_np, alpha=0.2, beta=0.1)

        criterion = WeightedMaskedMultiTaskLoss(alpha=0.2, beta=0.1)
        preds_t = torch.tensor(preds_np, dtype=torch.float64, requires_grad=True)
        targets_t = torch.tensor(targets_np, dtype=torch.float64)
        weights_t = torch.tensor(weights_np, dtype=torch.float64)

        loss_t, comps = criterion(preds_t, targets_t, weights_t, return_components=True)
        self.assertAlmostEqual(comps["loss_total"], np_bd.total, places=10)
        self.assertAlmostEqual(comps["loss_reg"], np_bd.reg, places=10)
        self.assertAlmostEqual(comps["loss_corr"], np_bd.corr, places=10)

        loss_t.backward()
        assert preds_t.grad is not None
        self.assertTrue(torch.isfinite(preds_t.grad).all().item())
        # Gradient tại các ô w == 0 phải bằng đúng 0.0
        self.assertTrue((preds_t.grad[3, 1:] == 0.0).all().item())
        # Gradient tại các ô hoạt động phải khác 0
        self.assertGreater(float(preds_t.grad[0, 0].abs().item()), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
