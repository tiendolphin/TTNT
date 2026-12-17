"""
training/02_train_baselines.py — Huấn luyện & đánh giá 2 mô hình cơ sở (Baselines) trên 5-Fold CV.

- Baseline 1 (T2.3): TF-IDF (word 1–2 gram + char 3–5 gram, không xóa stopwords/không sửa chính tả)
                     + 16 đặc trưng ngôn ngữ thủ công + đặc trưng tương đối theo đề bài (fit nội bộ từng fold)
                     -> Ridge Regression & LightGBM (4 regressor dùng trọng số mặt nạ w_*).
- Baseline 2 (T2.4): bert-base-uncased Multi-Task Regression Head (max_length = 512) — chạy trên Colab/Kaggle GPU.

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 3.3 & 3.6) | docs/agents.md (Mục 2.5)
Taskboard: T2.3, T2.4, T2.5

Cách chạy Baseline 1 cục bộ trên CPU:
    python training/02_train_baselines.py --model baseline1
    python training/02_train_baselines.py --model ridge
    python training/02_train_baselines.py --model lightgbm

Cách chạy Baseline 2 (BERT-base Multi-Task) trên GPU (RTX 3050 cục bộ hoặc Colab/Kaggle):
    python training/02_train_baselines.py --model bert --epochs 4 --batch-size 4 --grad-accum 4 --grad-checkpointing
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Đảm bảo import được package `training` dù chạy từ thư mục gốc hay thư mục `training/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.losses_and_metrics import (
    TARGET_NAMES,
    evaluate_predictions,
    format_metrics_summary,
    load_asap_score_ranges,
)

# Cột dữ liệu chuẩn trong dataset/processed/asap_prepared.csv
TARGET_COLS = [f"y_{name}" for name in TARGET_NAMES]
WEIGHT_COLS = [f"w_{name}" for name in TARGET_NAMES]

WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENT_SPLIT_RE = re.compile(r"[.!?]+")
PUNCT_RE = re.compile(r"[,.;:!?\"'()\-]")

LINGUISTIC_FEATURE_NAMES: tuple[str, ...] = (
    "word_count",
    "log_word_count",
    "char_count",
    "log_char_count",
    "avg_word_len",
    "sentence_count",
    "avg_sentence_len",
    "std_sentence_len",
    "ttr",
    "root_ttr",
    "long_word_ratio",
    "very_long_word_ratio",
    "comma_per_100w",
    "period_per_100w",
    "punct_ratio",
    "upper_word_ratio",
)

PROMPT_RELATIVE_BASE_INDICES: tuple[tuple[int, str], ...] = (
    (0, "word_count_prompt_z"),
    (2, "char_count_prompt_z"),
    (5, "sentence_count_prompt_z"),
    (8, "ttr_prompt_z"),
)


def extract_linguistic_features(texts: list[str] | pd.Series) -> np.ndarray:
    """
    Trích xuất 16 đặc trưng ngôn ngữ thủ công cho từng bài luận.
    Tuân thủ nghiêm ngặt: KHÔNG xóa stopwords, KHÔNG stemming/lemmatization, KHÔNG sửa chính tả.
    """
    rows = np.zeros((len(texts), len(LINGUISTIC_FEATURE_NAMES)), dtype=np.float32)

    for idx, text in enumerate(texts):
        s = text if isinstance(text, str) else ""
        char_count = len(s)
        words = WORD_RE.findall(s)
        wc = len(words)

        if wc == 0:
            continue

        word_lens = [len(w) for w in words]
        avg_word_len = sum(word_lens) / wc
        unique_lower = len({w.lower() for w in words})
        ttr = unique_lower / wc
        root_ttr = unique_lower / np.sqrt(wc)
        long_word_ratio = sum(1 for ln in word_lens if ln >= 6) / wc
        very_long_word_ratio = sum(1 for ln in word_lens if ln >= 8) / wc
        upper_word_ratio = sum(1 for w in words if w[0].isupper()) / wc

        # Thống kê câu
        raw_sents = [seg.strip() for seg in SENT_SPLIT_RE.split(s) if seg.strip()]
        sent_word_counts = [len(WORD_RE.findall(seg)) for seg in raw_sents]
        sent_word_counts = [c for c in sent_word_counts if c > 0]
        if not sent_word_counts:
            sent_word_counts = [wc]
        sent_count = len(sent_word_counts)
        avg_sent_len = float(np.mean(sent_word_counts))
        std_sent_len = float(np.std(sent_word_counts)) if sent_count > 1 else 0.0

        # Thống kê dấu câu (phản ánh trực tiếp Conventions / Grammar)
        comma_per_100w = (s.count(",") / wc) * 100.0
        period_per_100w = (s.count(".") / wc) * 100.0
        punct_ratio = len(PUNCT_RE.findall(s)) / max(1, char_count)

        rows[idx] = (
            float(wc),
            float(np.log1p(wc)),
            float(char_count),
            float(np.log1p(char_count)),
            float(avg_word_len),
            float(sent_count),
            avg_sent_len,
            std_sent_len,
            float(ttr),
            float(root_ttr),
            float(long_word_ratio),
            float(very_long_word_ratio),
            float(comma_per_100w),
            float(period_per_100w),
            float(punct_ratio),
            float(upper_word_ratio),
        )

    return rows


def compute_prompt_relative_zscores(
    ling_train: np.ndarray,
    sets_train: np.ndarray,
    ling_val: np.ndarray,
    sets_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tính z-score độ dài/TTR tương đối trong từng bộ đề ASAP (fit CHỈ trên train_fold -> zero leakage).
    Giúp mô hình phân biệt bài 'dài đối với Set 3 (~150 từ)' với bài 'ngắn đối với Set 8 (~600 từ)'.
    """
    n_rel = len(PROMPT_RELATIVE_BASE_INDICES)
    z_tr = np.zeros((len(ling_train), n_rel), dtype=np.float32)
    z_va = np.zeros((len(ling_val), n_rel), dtype=np.float32)

    for out_j, (feat_idx, _) in enumerate(PROMPT_RELATIVE_BASE_INDICES):
        global_mean = float(np.mean(ling_train[:, feat_idx]))
        global_std = float(np.std(ling_train[:, feat_idx])) + 1e-6

        stats_by_set: dict[int, tuple[float, float]] = {}
        for sid in np.unique(sets_train):
            m_tr = sets_train == sid
            mu = float(np.mean(ling_train[m_tr, feat_idx]))
            sd = float(np.std(ling_train[m_tr, feat_idx])) + 1e-6
            stats_by_set[int(sid)] = (mu, sd)
            z_tr[m_tr, out_j] = (ling_train[m_tr, feat_idx] - mu) / sd

        for sid in np.unique(sets_val):
            m_va = sets_val == sid
            mu, sd = stats_by_set.get(int(sid), (global_mean, global_std))
            z_va[m_va, out_j] = (ling_val[m_va, feat_idx] - mu) / sd

    return z_tr, z_va


def build_fold_features(
    texts_train: list[str],
    texts_val: list[str],
    ling_train: np.ndarray,
    ling_val: np.ndarray,
    sets_train: np.ndarray,
    sets_val: np.ndarray,
    need_svd: bool,
    word_max_features: int = 20000,
    char_max_features: int = 25000,
    word_svd_dim: int = 100,
    char_svd_dim: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Xây dựng bộ đặc trưng sạch (zero leakage: toàn bộ TF-IDF, Scaler, OneHot, SVD đều fit trên train_fold):
      - `X_sparse_train` / `X_sparse_val`: ma trận thưa cho Ridge Regression (~45.000 chiều)
      - `X_dense_train` / `X_dense_val`: ma trận đặc cho LightGBM (192 chiều) nếu `need_svd=True`
    """
    # 1. TF-IDF word 1–2 gram (KHÔNG xóa stopwords để giữ tín hiệu ngữ pháp)
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=word_max_features,
        sublinear_tf=True,
        min_df=3,
        stop_words=None,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )
    Xw_tr = word_vec.fit_transform(texts_train)
    Xw_va = word_vec.transform(texts_val)

    # 2. TF-IDF char_wb 3–5 gram (bắt lỗi chính tả, hình vị & dấu câu)
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=char_max_features,
        sublinear_tf=True,
        min_df=5,
        lowercase=True,
        dtype=np.float32,
    )
    Xc_tr = char_vec.fit_transform(texts_train)
    Xc_va = char_vec.transform(texts_val)

    # 3. Đặc trưng ngôn ngữ + z-score tương đối theo prompt + prompt one-hot
    z_tr, z_va = compute_prompt_relative_zscores(ling_train, sets_train, ling_val, sets_val)
    num_tr = np.hstack([ling_train, z_tr])
    num_va = np.hstack([ling_val, z_va])

    scaler = StandardScaler()
    num_tr_scaled = scaler.fit_transform(num_tr).astype(np.float32)
    num_va_scaled = scaler.transform(num_va).astype(np.float32)

    ohe = OneHotEncoder(categories=[list(range(1, 9))], sparse_output=False, dtype=np.float32)
    prompt_tr = ohe.fit_transform(sets_train.reshape(-1, 1))
    prompt_va = ohe.transform(sets_val.reshape(-1, 1))

    # Ma trận thưa cho Ridge Regression
    X_sparse_tr = sparse.hstack(
        [Xw_tr, Xc_tr, sparse.csr_matrix(num_tr_scaled), sparse.csr_matrix(prompt_tr)],
        format="csr",
        dtype=np.float32,
    )
    X_sparse_va = sparse.hstack(
        [Xw_va, Xc_va, sparse.csr_matrix(num_va_scaled), sparse.csr_matrix(prompt_va)],
        format="csr",
        dtype=np.float32,
    )

    result: dict[str, Any] = {
        "X_sparse_train": X_sparse_tr,
        "X_sparse_val": X_sparse_va,
        "sparse_dim": int(X_sparse_tr.shape[1]),
    }

    # Ma trận đặc gọn cho LightGBM (Linguistic + Prompt-Z + Prompt One-Hot + SVD word/char)
    if need_svd:
        svd_w = TruncatedSVD(n_components=min(word_svd_dim, Xw_tr.shape[1] - 1), random_state=seed)
        sw_tr = svd_w.fit_transform(Xw_tr).astype(np.float32)
        sw_va = svd_w.transform(Xw_va).astype(np.float32)

        svd_c = TruncatedSVD(n_components=min(char_svd_dim, Xc_tr.shape[1] - 1), random_state=seed)
        sc_tr = svd_c.fit_transform(Xc_tr).astype(np.float32)
        sc_va = svd_c.transform(Xc_va).astype(np.float32)

        X_dense_tr = np.hstack([num_tr, prompt_tr, sw_tr, sc_tr]).astype(np.float32)
        X_dense_va = np.hstack([num_va, prompt_va, sw_va, sc_va]).astype(np.float32)

        dense_names = (
            list(LINGUISTIC_FEATURE_NAMES)
            + [name for _, name in PROMPT_RELATIVE_BASE_INDICES]
            + [f"prompt_set_{s}" for s in range(1, 9)]
            + [f"word_svd_{i}" for i in range(sw_tr.shape[1])]
            + [f"char_svd_{i}" for i in range(sc_tr.shape[1])]
        )
        result["X_dense_train"] = X_dense_tr
        result["X_dense_val"] = X_dense_va
        result["dense_feature_names"] = dense_names
        result["dense_dim"] = int(X_dense_tr.shape[1])

    return result


def fit_predict_ridge_fold(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: sparse.csr_matrix,
    alpha: float = 3.0,
    seed: int = 42,
) -> np.ndarray:
    """Huấn luyện 4 mô hình Ridge Regression riêng biệt có trọng số mặt nạ w_*."""
    preds = np.zeros((X_val.shape[0], len(TARGET_NAMES)), dtype=np.float64)
    for t_idx in range(len(TARGET_NAMES)):
        active = w_train[:, t_idx] > 0.0
        model = Ridge(alpha=alpha, solver="lsqr", tol=1e-4, random_state=seed + t_idx)
        model.fit(X_train[active], y_train[active, t_idx], sample_weight=w_train[active, t_idx])
        preds[:, t_idx] = np.clip(model.predict(X_val), 0.0, 1.0)
    return preds


def fit_predict_lightgbm_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    seed: int = 42,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Huấn luyện 4 mô hình LightGBM Regressor có trọng số mặt nạ w_* và Early Stopping nội bộ
    (tách 10% inner-val từ train_fold -> tuyệt đối không nhìn vào val_fold).
    Trả về: (preds shape (N_val, 4), overall_feature_importances shape (D,)).
    """
    preds = np.zeros((X_val.shape[0], len(TARGET_NAMES)), dtype=np.float64)
    overall_importance = np.zeros(X_train.shape[1], dtype=np.float64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(X_train.shape[0])
    n_inner_val = max(1, int(round(0.10 * X_train.shape[0])))
    inner_val_mask = np.zeros(X_train.shape[0], dtype=bool)
    inner_val_mask[perm[:n_inner_val]] = True
    inner_tr_mask = ~inner_val_mask

    for t_idx in range(len(TARGET_NAMES)):
        tr_ok = inner_tr_mask & (w_train[:, t_idx] > 0.0)
        va_ok = inner_val_mask & (w_train[:, t_idx] > 0.0)

        model = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=1200,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed + t_idx,
            n_jobs=n_jobs,
            verbosity=-1,
        )
        fit_params = inspect.signature(model.fit).parameters
        if "eval_X" in fit_params:
            model.fit(
                X_train[tr_ok],
                y_train[tr_ok, t_idx],
                sample_weight=w_train[tr_ok, t_idx],
                eval_X=X_train[va_ok],
                eval_y=y_train[va_ok, t_idx],
                eval_sample_weight=[w_train[va_ok, t_idx]],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
        else:
            model.fit(
                X_train[tr_ok],
                y_train[tr_ok, t_idx],
                sample_weight=w_train[tr_ok, t_idx],
                eval_set=[(X_train[va_ok], y_train[va_ok, t_idx])],
                eval_sample_weight=[w_train[va_ok, t_idx]],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
        preds[:, t_idx] = np.clip(model.predict(X_val), 0.0, 1.0)
        if t_idx == 0:
            overall_importance = model.feature_importances_.astype(np.float64)

    return preds, overall_importance


def run_baseline1_cv(
    df: pd.DataFrame,
    run_models: list[str],
    folds: list[int],
    output_dir: Path,
    ridge_alpha: float = 3.0,
    seed: int = 42,
    n_jobs: int = -1,
) -> dict[str, dict[str, Any]]:
    """Chạy 5-Fold Stratified CV cố định cho Ridge và/hoặc LightGBM trên asap_prepared.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    score_ranges = load_asap_score_ranges()

    print(f"[Baseline 1] Trích xuất {len(LINGUISTIC_FEATURE_NAMES)} đặc trưng ngôn ngữ cho {len(df):,} bài luận...")
    t0 = time.perf_counter()
    texts_all = df["essay_clean"].astype(str).tolist()
    ling_all = extract_linguistic_features(texts_all)
    y_all = df[TARGET_COLS].to_numpy(dtype=np.float64)
    w_all = df[WEIGHT_COLS].to_numpy(dtype=np.float64)
    sets_all = df["essay_set"].to_numpy(dtype=np.int64)
    raw_overall_all = df["domain1_score"].to_numpy(dtype=np.int64)
    cv_folds_all = df["cv_fold"].to_numpy(dtype=np.int64)
    print(f"  -> Xong trích xuất đặc trưng ngôn ngữ trong {time.perf_counter() - t0:.2f}s")

    need_ridge = "ridge" in run_models
    need_lgb = "lightgbm" in run_models

    oof_preds: dict[str, np.ndarray] = {}
    fold_metrics_log: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, float] = {}
    for m in run_models:
        oof_preds[m] = np.full((len(df), len(TARGET_NAMES)), np.nan, dtype=np.float64)
        fold_metrics_log[m] = []
        timings[m] = 0.0

    lgb_importances_acc: np.ndarray | None = None
    dense_feature_names: list[str] = []

    for fold in folds:
        fold_start = time.perf_counter()
        val_mask = cv_folds_all == fold
        tr_mask = ~val_mask
        tr_idx = np.where(tr_mask)[0]
        va_idx = np.where(val_mask)[0]

        print(f"\n--- Fold {fold}/{len(folds) - 1} | Train={len(tr_idx):,} | Val={len(va_idx):,} ---")
        feats = build_fold_features(
            texts_train=[texts_all[i] for i in tr_idx],
            texts_val=[texts_all[i] for i in va_idx],
            ling_train=ling_all[tr_idx],
            ling_val=ling_all[va_idx],
            sets_train=sets_all[tr_idx],
            sets_val=sets_all[va_idx],
            need_svd=need_lgb,
            seed=seed + fold,
        )
        feat_sec = time.perf_counter() - fold_start
        print(
            f"  Đặc trưng fold {fold}: sparse={feats['sparse_dim']:,} chiều"
            + (f", dense(SVD)={feats['dense_dim']} chiều" if need_lgb else "")
            + f" ({feat_sec:.1f}s)"
        )

        if need_ridge:
            t_r = time.perf_counter()
            preds_r = fit_predict_ridge_fold(
                feats["X_sparse_train"],
                y_all[tr_idx],
                w_all[tr_idx],
                feats["X_sparse_val"],
                alpha=ridge_alpha,
                seed=seed + fold,
            )
            dt_r = time.perf_counter() - t_r
            timings["ridge"] += dt_r
            oof_preds["ridge"][va_idx] = preds_r
            m_r = evaluate_predictions(
                y_all[va_idx],
                preds_r,
                sets_all[va_idx],
                weights=w_all[va_idx],
                score_ranges=score_ranges,
                y_true_raw_overall=raw_overall_all[va_idx],
            )
            fold_metrics_log["ridge"].append({"fold": fold, **m_r})
            print(
                f"  [Ridge]    Mean QWK={m_r['mean_qwk']:.4f} | RMSE10={m_r['overall_rmse_10']:.4f} | "
                f"MAE10={m_r['overall_mae_10']:.4f} | 3-Trait r={m_r['mean_trait_pearson']:.4f} ({dt_r:.1f}s)"
            )

        if need_lgb:
            t_l = time.perf_counter()
            preds_l, imp_l = fit_predict_lightgbm_fold(
                feats["X_dense_train"],
                y_all[tr_idx],
                w_all[tr_idx],
                feats["X_dense_val"],
                seed=seed + fold,
                n_jobs=n_jobs,
            )
            dt_l = time.perf_counter() - t_l
            timings["lightgbm"] += dt_l
            oof_preds["lightgbm"][va_idx] = preds_l
            dense_feature_names = feats["dense_feature_names"]
            lgb_importances_acc = imp_l if lgb_importances_acc is None else (lgb_importances_acc + imp_l)
            m_l = evaluate_predictions(
                y_all[va_idx],
                preds_l,
                sets_all[va_idx],
                weights=w_all[va_idx],
                score_ranges=score_ranges,
                y_true_raw_overall=raw_overall_all[va_idx],
            )
            fold_metrics_log["lightgbm"].append({"fold": fold, **m_l})
            print(
                f"  [LightGBM] Mean QWK={m_l['mean_qwk']:.4f} | RMSE10={m_l['overall_rmse_10']:.4f} | "
                f"MAE10={m_l['overall_mae_10']:.4f} | 3-Trait r={m_l['mean_trait_pearson']:.4f} ({dt_l:.1f}s)"
            )

    # Tổng hợp kết quả OOF & từng Fold, lưu tệp JSON/CSV cho báo cáo TTNT
    evaluated_mask = np.isin(cv_folds_all, folds)
    results_all: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    prompt_qwk_rows: list[dict[str, Any]] = []

    for model_name in run_models:
        oof = oof_preds[model_name][evaluated_mask]
        oof_metrics = evaluate_predictions(
            y_all[evaluated_mask],
            oof,
            sets_all[evaluated_mask],
            weights=w_all[evaluated_mask],
            score_ranges=score_ranges,
            y_true_raw_overall=raw_overall_all[evaluated_mask],
        )

        fold_qwks = [fm["mean_qwk"] for fm in fold_metrics_log[model_name]]
        fold_rmses = [fm["overall_rmse_10"] for fm in fold_metrics_log[model_name]]
        fold_maes = [fm["overall_mae_10"] for fm in fold_metrics_log[model_name]]

        payload = {
            "model": f"baseline1_{model_name}",
            "folds": folds,
            "train_fit_seconds": round(timings[model_name], 2),
            "cv_mean_qwk_across_folds": float(np.mean(fold_qwks)),
            "cv_std_qwk_across_folds": float(np.std(fold_qwks)),
            "cv_mean_rmse10_across_folds": float(np.mean(fold_rmses)),
            "cv_std_rmse10_across_folds": float(np.std(fold_rmses)),
            "cv_mean_mae10_across_folds": float(np.mean(fold_maes)),
            "oof_metrics": oof_metrics,
            "per_fold_metrics": [
                {
                    "fold": fm["fold"],
                    "mean_qwk": fm["mean_qwk"],
                    "overall_rmse_10": fm["overall_rmse_10"],
                    "overall_mae_10": fm["overall_mae_10"],
                    "overall_pearson": fm["overall_pearson"],
                    "mean_trait_pearson": fm["mean_trait_pearson"],
                }
                for fm in fold_metrics_log[model_name]
            ],
        }
        results_all[model_name] = payload

        # Lưu JSON metrics
        json_path = output_dir / f"baseline1_{model_name}_metrics.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        # Lưu OOF predictions CSV (phục vụ đối chiếu & phân tích lỗi sau này)
        df_oof = df.loc[
            evaluated_mask,
            ["essay_id", "essay_set", "cv_fold", "domain1_score", *TARGET_COLS, *WEIGHT_COLS],
        ].copy()
        for t_idx, t_name in enumerate(TARGET_NAMES):
            df_oof[f"pred_{t_name}"] = np.round(oof[:, t_idx], 6)
        oof_csv_path = output_dir / f"baseline1_{model_name}_oof.csv"
        df_oof.to_csv(oof_csv_path, index=False, encoding="utf-8-sig")

        pt = oof_metrics["per_target"]
        summary_rows.append({
            "Model": f"Baseline 1: TF-IDF + Linguistic + {'Ridge' if model_name == 'ridge' else 'LightGBM'}",
            "Eval": f"{len(folds)}-Fold CV (OOF)",
            "Mean_QWK": round(oof_metrics["mean_qwk"], 4),
            "QWK_Fold_Mean_SD": f"{np.mean(fold_qwks):.4f} ± {np.std(fold_qwks):.4f}",
            "RMSE_0_10": round(oof_metrics["overall_rmse_10"], 4),
            "MAE_0_10": round(oof_metrics["overall_mae_10"], 4),
            "Overall_Pearson_r": round(oof_metrics["overall_pearson"], 4),
            "Overall_Spearman_rho": round(oof_metrics["overall_spearman"], 4),
            "Grammar_Pearson_r": round(pt["grammar"]["pearson"], 4),
            "Vocab_Pearson_r": round(pt["vocabulary"]["pearson"], 4),
            "Coherence_Pearson_r": round(pt["coherence"]["pearson"], 4),
            "Mean_3Trait_Pearson_r": round(oof_metrics["mean_trait_pearson"], 4),
            "Fit_Time_s": round(timings[model_name], 1),
        })

        prompt_row = {"Model": model_name}
        for sid in range(1, 9):
            prompt_row[f"Set_{sid}"] = round(oof_metrics["per_prompt_qwk"].get(sid, 0.0), 4)
        prompt_row["Mean_QWK"] = round(oof_metrics["mean_qwk"], 4)
        prompt_qwk_rows.append(prompt_row)

        print("\n" + format_metrics_summary(oof_metrics, title=f"OOF 5-Fold CV — Baseline 1 ({model_name.upper()})"))
        print(f"  5-Fold Mean QWK ± SD : {np.mean(fold_qwks):.4f} ± {np.std(fold_qwks):.4f}")
        print(f"  Đã lưu metrics JSON  : {json_path}")
        print(f"  Đã lưu OOF CSV       : {oof_csv_path}")

    # Lưu bảng tổng hợp so sánh & bảng QWK từng Set
    df_summary = pd.DataFrame(summary_rows)
    summary_csv = output_dir / "baseline1_summary.csv"
    df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    df_prompt_qwk = pd.DataFrame(prompt_qwk_rows)
    prompt_qwk_csv = output_dir / "baseline1_per_prompt_qwk.csv"
    df_prompt_qwk.to_csv(prompt_qwk_csv, index=False, encoding="utf-8-sig")

    # Lưu Top 25 độ quan trọng đặc trưng của LightGBM (hỗ trợ phân tích học thuật báo cáo TTNT)
    if lgb_importances_acc is not None and dense_feature_names:
        avg_imp = lgb_importances_acc / float(len(folds))
        df_imp = (
            pd.DataFrame({"feature": dense_feature_names, "avg_split_importance": avg_imp})
            .sort_values("avg_split_importance", ascending=False)
            .reset_index(drop=True)
        )
        imp_csv = output_dir / "baseline1_lightgbm_feature_importance.csv"
        df_imp.to_csv(imp_csv, index=False, encoding="utf-8-sig")
        print(f"\n  Đã lưu độ quan trọng đặc trưng LightGBM: {imp_csv}")
        print("  Top 10 đặc trưng quan trọng nhất (Overall):")
        for _, row in df_imp.head(10).iterrows():
            print(f"    - {row['feature']:<26}: {row['avg_split_importance']:.1f}")

    print(f"\n✅ Đã lưu bảng tổng hợp Baseline 1 tại: {summary_csv}")
    return results_all


# =============================================================================
# BASELINE 2 (T2.4): BERT-BASE-UNCASED MULTI-TASK REGRESSOR (max_length = 512)
# =============================================================================

def _seed_everything(seed: int) -> None:
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_baseline2_bert_cv(
    df: pd.DataFrame,
    folds: list[int],
    output_dir: Path,
    model_name: str = "bert-base-uncased",
    max_length: int = 512,
    epochs: int = 4,
    batch_size: int = 4,
    eval_batch_size: int = 16,
    grad_accum: int = 4,
    backbone_lr: float = 2e-5,
    head_lr: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    alpha_corr: float = 0.2,
    smooth_l1_beta: float = 0.1,
    grad_checkpointing: bool = True,
    use_fp16: bool = True,
    patience: int = 2,
    max_samples_per_fold: int | None = None,
    resume: bool = True,
    save_checkpoints: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Huấn luyện & đánh giá Baseline 2 (`bert-base-uncased` Multi-Task, max_length = 512)
    trên cùng bộ chia 5-Fold Stratified CV cố định từ `dataset/processed/asap_prepared.csv`.

    Tối ưu chạy mượt trên cả GPU 4GB VRAM (RTX 3050 Laptop) lẫn Colab/Kaggle T4-P100:
    - Mixed Precision FP16 (`torch.amp.autocast` + `GradScaler`)
    - Gradient Checkpointing + Gradient Accumulation (effective batch size = batch_size * grad_accum)
    - Dynamic Padding theo từng batch (bội số của 8 tối ưu Tensor Cores)
    - Lưu kết quả ngay sau mỗi fold và hỗ trợ `--resume` nếu bị ngắt phiên.
    """
    import gc
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset, Sampler
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    from training.losses_and_metrics import WeightedMaskedMultiTaskLoss

    output_dir.mkdir(parents=True, exist_ok=True)
    score_ranges = load_asap_score_ranges()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_fp16 and device.type == "cuda")

    print(f"[Baseline 2] Thiết bị: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(
        f"[Baseline 2] Backbone={model_name} | max_len={max_length} | epochs={epochs} | "
        f"bs={batch_size}×accum={grad_accum} (eff={batch_size * grad_accum}) | "
        f"fp16={amp_enabled} | grad_ckpt={grad_checkpointing}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class EssayMultiTaskDataset(Dataset):
        def __init__(
            self,
            prompts: list[str],
            essays: list[str],
            targets: np.ndarray,
            weights: np.ndarray,
        ) -> None:
            # Tokenize trước 1 lần (nhanh, tránh lặp CPU bottleneck qua từng epoch)
            encoded = tokenizer(
                [f"Prompt: {p}" for p in prompts],
                [f"Essay: {e}" for e in essays],
                truncation="only_second",
                max_length=max_length,
                padding=False,
                return_attention_mask=True,
                return_token_type_ids=True,
            )
            self.input_ids = encoded["input_ids"]
            self.attention_mask = encoded["attention_mask"]
            self.token_type_ids = encoded.get("token_type_ids")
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
        """Gom nhóm bài có độ dài tương đương vào cùng micro-batch (kèm nhiễu ngẫu nhiên) rồi xáo trộn thứ tự batch mỗi epoch."""

        def __init__(self, lengths: list[int], bsz: int, base_seed: int) -> None:
            self.lengths = np.asarray(lengths, dtype=np.float64)
            self.bsz = int(bsz)
            self.base_seed = int(base_seed)
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)

        def __iter__(self):
            rng = np.random.default_rng(self.base_seed + self.epoch * 997)
            # Thêm nhiễu ±15% độ dài để thành phần mẫu trong batch thay đổi tự nhiên qua mỗi epoch
            noisy_len = self.lengths + rng.uniform(-32.0, 32.0, size=len(self.lengths))
            order = np.argsort(noisy_len)
            batches = [order[i:i + self.bsz].tolist() for i in range(0, len(order), self.bsz)]
            rng.shuffle(batches)
            yield from batches

        def __len__(self) -> int:
            return (len(self.lengths) + self.bsz - 1) // self.bsz

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def dynamic_pad_collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Làm tròn lên bội số 8 để tối ưu Tensor Cores (giới hạn <= max_length)
        pad_to = min(max_length, ((max_len + 7) // 8) * 8)
        bsz = len(batch)

        input_ids = torch.full((bsz, pad_to), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, pad_to), dtype=torch.long)
        has_tti = "token_type_ids" in batch[0]
        token_type_ids = torch.zeros((bsz, pad_to), dtype=torch.long) if has_tti else None

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(item["attention_mask"], dtype=torch.long)
            if token_type_ids is not None:
                token_type_ids[i, :seq_len] = torch.tensor(item["token_type_ids"], dtype=torch.long)

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "targets": torch.tensor(np.stack([x["targets"] for x in batch]), dtype=torch.float32),
            "weights": torch.tensor(np.stack([x["weights"] for x in batch]), dtype=torch.float32),
        }
        if token_type_ids is not None:
            out["token_type_ids"] = token_type_ids
        return out

    class BertMultiTaskRegressor(nn.Module):
        """Kiến trúc chuẩn Mục 3.2: Backbone + Attention-Masked Mean Pooling + Multi-Task Head (4 Sigmoid)."""

        def __init__(self, pretrained_name: str, enable_ckpt: bool = True) -> None:
            super().__init__()
            load_kwargs: dict[str, Any] = {}
            if "use_kernels" in inspect.signature(AutoModel.from_pretrained).parameters:
                load_kwargs["use_kernels"] = False
            self.encoder = AutoModel.from_pretrained(pretrained_name, **load_kwargs)
            if hasattr(self.encoder, "set_use_kernels"):
                try:
                    self.encoder.set_use_kernels(False)
                except Exception:
                    pass
            if enable_ckpt:
                if hasattr(self.encoder.config, "use_cache"):
                    self.encoder.config.use_cache = False
                if hasattr(self.encoder, "activation_checkpointing_enable"):
                    self.encoder.activation_checkpointing_enable()
                elif hasattr(self.encoder, "gradient_checkpointing_enable"):
                    self.encoder.gradient_checkpointing_enable()
            hidden_size = int(self.encoder.config.hidden_size)
            self.head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(hidden_size, 256),
                nn.GELU(),
                nn.LayerNorm(256),
                nn.Linear(256, len(TARGET_NAMES)),
                nn.Sigmoid(),
            )

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            outputs = self.encoder(**kwargs)
            last_hidden = outputs.last_hidden_state  # (B, L, H)
            mask_f = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
            pooled = (last_hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
            return self.head(pooled)

    def predict_loader(model: nn.Module, loader: DataLoader) -> np.ndarray:
        model.eval()
        preds_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                tti = batch.get("token_type_ids")
                if tti is not None:
                    tti = tti.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tti)
                preds_chunks.append(out.float().cpu().numpy())
        return np.clip(np.vstack(preds_chunks), 0.0, 1.0)

    prompts_all = df["prompt_text"].astype(str).tolist()
    essays_all = df["essay_clean"].astype(str).tolist()
    y_all = df[TARGET_COLS].to_numpy(dtype=np.float64)
    w_all = df[WEIGHT_COLS].to_numpy(dtype=np.float64)
    sets_all = df["essay_set"].to_numpy(dtype=np.int64)
    raw_overall_all = df["domain1_score"].to_numpy(dtype=np.int64)
    cv_folds_all = df["cv_fold"].to_numpy(dtype=np.int64)

    oof_preds = np.full((len(df), len(TARGET_NAMES)), np.nan, dtype=np.float64)
    per_fold_summaries: list[dict[str, Any]] = []
    total_train_seconds = 0.0

    for fold in folds:
        fold_oof_path = output_dir / f"baseline2_bert_fold{fold}_oof.csv"
        fold_json_path = output_dir / f"baseline2_bert_fold{fold}_metrics.json"

        val_mask = cv_folds_all == fold
        tr_mask = ~val_mask
        tr_idx = np.where(tr_mask)[0]
        va_idx = np.where(val_mask)[0]

        if max_samples_per_fold is not None:
            tr_idx = tr_idx[:max_samples_per_fold]
            va_idx = va_idx[: min(len(va_idx), max(32, max_samples_per_fold // 2))]

        # Phục hồi tự động nếu fold đã chạy xong trước đó
        if resume and max_samples_per_fold is None and fold_oof_path.exists() and fold_json_path.exists():
            df_f_oof = pd.read_csv(fold_oof_path)
            if len(df_f_oof) == len(va_idx):
                with open(fold_json_path, "r", encoding="utf-8") as f:
                    f_meta = json.load(f)
                oof_preds[va_idx] = df_f_oof[[f"pred_{t}" for t in TARGET_NAMES]].to_numpy(dtype=np.float64)
                per_fold_summaries.append(f_meta)
                total_train_seconds += float(f_meta.get("train_seconds", 0.0))
                print(
                    f"\n--- Fold {fold}: Đã nạp kết quả lưu sẵn (resume) | "
                    f"Mean QWK={f_meta['mean_qwk']:.4f} | RMSE10={f_meta['overall_rmse_10']:.4f} ---"
                )
                continue

        _seed_everything(seed + fold)
        fold_start = time.perf_counter()
        print(f"\n=== [Baseline 2: BERT-base] Fold {fold}/{len(folds) - 1} | Train={len(tr_idx):,} | Val={len(va_idx):,} ===", flush=True)

        train_ds = EssayMultiTaskDataset(
            [prompts_all[i] for i in tr_idx],
            [essays_all[i] for i in tr_idx],
            y_all[tr_idx],
            w_all[tr_idx],
        )
        # Sắp xếp tập val theo độ dài để dynamic padding siêu nhanh rồi khôi phục đúng thứ tự gốc
        va_lengths = [len(essays_all[i]) for i in va_idx]
        va_order = np.argsort(va_lengths)
        va_inv_order = np.argsort(va_order)
        va_idx_sorted = va_idx[va_order]

        val_ds = EssayMultiTaskDataset(
            [prompts_all[i] for i in va_idx_sorted],
            [essays_all[i] for i in va_idx_sorted],
            y_all[va_idx_sorted],
            w_all[va_idx_sorted],
        )

        train_lengths = [len(ids) for ids in train_ds.input_ids]
        train_batch_sampler = LengthGroupedBatchSampler(train_lengths, bsz=batch_size, base_seed=seed + fold)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_batch_sampler,
            collate_fn=dynamic_pad_collate,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=dynamic_pad_collate,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        model = BertMultiTaskRegressor(model_name, enable_ckpt=grad_checkpointing).to(device)
        criterion = WeightedMaskedMultiTaskLoss(alpha=alpha_corr, beta=smooth_l1_beta)

        # Differential LR: backbone 2e-5, head 1e-4; không áp weight decay lên bias & LayerNorm
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
        param_groups = [
            {
                "params": [p for n, p in model.encoder.named_parameters() if not any(nd in n for nd in no_decay)],
                "lr": backbone_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in model.encoder.named_parameters() if any(nd in n for nd in no_decay)],
                "lr": backbone_lr,
                "weight_decay": 0.0,
            },
            {
                "params": [p for n, p in model.head.named_parameters() if not any(nd in n for nd in no_decay)],
                "lr": head_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in model.head.named_parameters() if any(nd in n for nd in no_decay)],
                "lr": head_lr,
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(param_groups)
        steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
        total_steps = steps_per_epoch * epochs
        warmup_steps = int(round(total_steps * warmup_ratio))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        best_qwk = -1e9
        best_val_preds: np.ndarray | None = None
        best_metrics: dict[str, Any] | None = None
        best_epoch = 0
        no_improve = 0
        history: list[dict[str, Any]] = []
        start_epoch = 1
        prior_fold_seconds = 0.0
        resume_ckpt_path = output_dir / f"_resume_bert_fold{fold}.pt"

        # Khôi phục tự động giữa chừng nếu fold bị ngắt sau một epoch trước đó
        if resume and max_samples_per_fold is None and resume_ckpt_path.exists():
            ckpt = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            if amp_enabled and "scaler_state" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state"])
            best_qwk = float(ckpt["best_qwk"])
            best_val_preds = ckpt["best_val_preds"]
            best_metrics = ckpt["best_metrics"]
            best_epoch = int(ckpt["best_epoch"])
            no_improve = int(ckpt["no_improve"])
            history = list(ckpt["history"])
            start_epoch = int(ckpt["epoch"]) + 1
            prior_fold_seconds = float(ckpt.get("elapsed_seconds", 0.0))
            print(
                f"  -> Đã khôi phục checkpoint tạm giữa fold từ Epoch {start_epoch - 1}/{epochs} "
                f"(best QWK={best_qwk:.4f} tại Epoch {best_epoch})",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(start_epoch, epochs + 1):
            train_batch_sampler.set_epoch(epoch)
            ep_start = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)

            running_loss = 0.0
            running_reg = 0.0
            running_corr = 0.0
            n_batches = len(train_loader)

            for step, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                tti = batch.get("token_type_ids")
                if tti is not None:
                    tti = tti.to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                weights = batch["weights"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
                    preds = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tti)
                    loss, comps = criterion(preds, targets, weights, return_components=True)
                    loss_scaled = loss / float(grad_accum)

                scaler.scale(loss_scaled).backward()
                running_loss += comps["loss_total"]
                running_reg += comps["loss_reg"]
                running_corr += comps["loss_corr"]

                if step % grad_accum == 0 or step == n_batches:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if (not amp_enabled) or (scaler.get_scale() >= old_scale):
                        scheduler.step()

            val_preds_sorted = predict_loader(model, val_loader)
            val_preds = val_preds_sorted[va_inv_order]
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

            peak_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"  Epoch {epoch}/{epochs} ({ep_sec:.1f}s, VRAM peak={peak_mb:.0f}MB) | "
                f"loss={ep_info['train_loss']:.4f} (reg={ep_info['train_reg']:.4f}, corr={ep_info['train_corr']:.4f}) | "
                f"Val QWK={val_metrics['mean_qwk']:.4f} | RMSE10={val_metrics['overall_rmse_10']:.4f} | "
                f"3-Trait r={val_metrics['mean_trait_pearson']:.4f}",
                flush=True,
            )

            if val_metrics["mean_qwk"] > best_qwk:
                best_qwk = val_metrics["mean_qwk"]
                best_val_preds = val_preds.copy()
                best_metrics = val_metrics
                best_epoch = epoch
                no_improve = 0
                if save_checkpoints and max_samples_per_fold is None:
                    ckpt_dir = output_dir / "checkpoints" / f"bert_fold{fold}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), ckpt_dir / "model.pt")
            else:
                no_improve += 1

            # Lưu checkpoint tạm sau mỗi epoch để an toàn khôi phục nếu server restart giữa chừng
            if resume and max_samples_per_fold is None and epoch < epochs and no_improve < patience:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "scaler_state": scaler.state_dict(),
                        "best_qwk": best_qwk,
                        "best_val_preds": best_val_preds,
                        "best_metrics": best_metrics,
                        "best_epoch": best_epoch,
                        "no_improve": no_improve,
                        "history": history,
                        "elapsed_seconds": prior_fold_seconds + (time.perf_counter() - fold_start),
                    },
                    resume_ckpt_path,
                )

            if no_improve >= patience:
                print(f"  -> Early stopping tại epoch {epoch} (tốt nhất ở epoch {best_epoch}: QWK={best_qwk:.4f})", flush=True)
                break

        fold_sec = prior_fold_seconds + (time.perf_counter() - fold_start)
        total_train_seconds += fold_sec
        assert best_val_preds is not None and best_metrics is not None
        oof_preds[va_idx] = best_val_preds

        fold_summary = {
            "fold": fold,
            "best_epoch": best_epoch,
            "train_seconds": round(fold_sec, 1),
            "mean_qwk": best_metrics["mean_qwk"],
            "overall_rmse_10": best_metrics["overall_rmse_10"],
            "overall_mae_10": best_metrics["overall_mae_10"],
            "overall_pearson": best_metrics["overall_pearson"],
            "overall_spearman": best_metrics["overall_spearman"],
            "mean_trait_pearson": best_metrics["mean_trait_pearson"],
            "per_prompt_qwk": best_metrics["per_prompt_qwk"],
            "history": history,
        }
        per_fold_summaries.append(fold_summary)

        if max_samples_per_fold is None:
            df_f_oof = df.iloc[va_idx][
                ["essay_id", "essay_set", "cv_fold", "domain1_score", *TARGET_COLS, *WEIGHT_COLS]
            ].copy()
            for t_idx, t_name in enumerate(TARGET_NAMES):
                df_f_oof[f"pred_{t_name}"] = np.round(best_val_preds[:, t_idx], 6)
            df_f_oof.to_csv(fold_oof_path, index=False, encoding="utf-8-sig")
            with open(fold_json_path, "w", encoding="utf-8") as f:
                json.dump(fold_summary, f, ensure_ascii=False, indent=2)
            # Xóa checkpoint tạm giữa fold sau khi đã lưu hoàn chỉnh OOF & metrics
            if resume_ckpt_path.exists():
                resume_ckpt_path.unlink()

        # Giải phóng VRAM sạch giữa các fold
        del model, optimizer, scheduler, scaler, train_ds, val_ds, train_loader, val_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Tổng hợp toàn bộ các fold đã đánh giá
    valid_oof_mask = np.isfinite(oof_preds[:, 0])
    oof_metrics = evaluate_predictions(
        y_all[valid_oof_mask],
        oof_preds[valid_oof_mask],
        sets_all[valid_oof_mask],
        weights=w_all[valid_oof_mask],
        score_ranges=score_ranges,
        y_true_raw_overall=raw_overall_all[valid_oof_mask],
    )
    fold_qwks = [fm["mean_qwk"] for fm in per_fold_summaries]
    fold_rmses = [fm["overall_rmse_10"] for fm in per_fold_summaries]
    fold_maes = [fm["overall_mae_10"] for fm in per_fold_summaries]

    payload = {
        "model": "baseline2_bert_base_uncased",
        "backbone": model_name,
        "max_length": max_length,
        "epochs": epochs,
        "effective_batch_size": batch_size * grad_accum,
        "folds": folds,
        "train_seconds_total": round(total_train_seconds, 1),
        "cv_mean_qwk_across_folds": float(np.mean(fold_qwks)),
        "cv_std_qwk_across_folds": float(np.std(fold_qwks)),
        "cv_mean_rmse10_across_folds": float(np.mean(fold_rmses)),
        "cv_std_rmse10_across_folds": float(np.std(fold_rmses)),
        "cv_mean_mae10_across_folds": float(np.mean(fold_maes)),
        "oof_metrics": oof_metrics,
        "per_fold_metrics": per_fold_summaries,
    }

    if max_samples_per_fold is None:
        json_path = output_dir / "baseline2_bert_metrics.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        df_oof = df.loc[
            valid_oof_mask,
            ["essay_id", "essay_set", "cv_fold", "domain1_score", *TARGET_COLS, *WEIGHT_COLS],
        ].copy()
        for t_idx, t_name in enumerate(TARGET_NAMES):
            df_oof[f"pred_{t_name}"] = np.round(oof_preds[valid_oof_mask, t_idx], 6)
        oof_csv_path = output_dir / "baseline2_bert_oof.csv"
        df_oof.to_csv(oof_csv_path, index=False, encoding="utf-8-sig")
        print(f"\n  Đã lưu metrics JSON : {json_path}")
        print(f"  Đã lưu OOF CSV      : {oof_csv_path}")

    print("\n" + format_metrics_summary(oof_metrics, title=f"OOF {len(folds)}-Fold CV — Baseline 2 ({model_name})"))
    print(f"  {len(folds)}-Fold Mean QWK ± SD : {np.mean(fold_qwks):.4f} ± {np.std(fold_qwks):.4f}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện & đánh giá Baseline 1 (TF-IDF + Linguistic + Ridge/LightGBM) và Baseline 2 (BERT-base)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="baseline1",
        choices=["baseline1", "ridge", "lightgbm", "bert"],
        help="Chọn mô hình chạy: baseline1 (cả Ridge & LightGBM), ridge, lightgbm, hoặc bert (T2.4).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed" / "asap_prepared.csv",
        help="Đường dẫn tới tệp dataset/processed/asap_prepared.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "training" / "results" / "baselines",
        help="Thư mục lưu metrics JSON, bảng tổng hợp và dự đoán OOF.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Danh sách fold đánh giá (mặc định 0 1 2 3 4).",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=3.0,
        help="Hệ số chính quy hóa L2 của Ridge Regression (mặc định 3.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Khóa ngẫu nhiên cố định để tái lập kết quả (mặc định 42).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Số luồng CPU cho LightGBM (mặc định -1 = dùng tất cả nhân).",
    )
    # Tham số riêng cho Baseline 2 (bert-base-uncased Multi-Task)
    parser.add_argument("--bert-name", type=str, default="bert-base-uncased", help="Tên checkpoint HuggingFace.")
    parser.add_argument("--max-length", type=int, default=512, help="Độ dài tối đa token của BERT (mặc định 512).")
    parser.add_argument("--epochs", type=int, default=4, help="Số epoch tối đa mỗi fold (mặc định 4).")
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size trên GPU (mặc định 8 cho 4GB VRAM với grad checkpointing).")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Batch size khi đánh giá validation.")
    parser.add_argument("--grad-accum", type=int, default=2, help="Số bước tích lũy gradient (effective bs = bs * accum).")
    parser.add_argument("--backbone-lr", type=float, default=2e-5, help="Learning rate cho encoder BERT.")
    parser.add_argument("--head-lr", type=float, default=1e-4, help="Learning rate cho Multi-Task Regression Head.")
    parser.add_argument("--patience", type=int, default=2, help="Số epoch Early Stopping theo Val Mean QWK.")
    parser.add_argument("--no-grad-checkpointing", action="store_true", help="Tắt gradient checkpointing (nếu GPU >= 12GB).")
    parser.add_argument("--no-fp16", action="store_true", help="Tắt mixed precision FP16.")
    parser.add_argument("--no-resume", action="store_true", help="Huấn luyện lại từ đầu không dùng fold đã lưu.")
    parser.add_argument("--save-checkpoints", action="store_true", help="Lưu tệp trọng số tốt nhất từng fold.")
    parser.add_argument("--max-samples-per-fold", type=int, default=None, help="Giới hạn mẫu để chạy smoke test nhanh.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu chuẩn hóa: {args.data}. Vui lòng chạy xong pipeline M1 (T1.7) trước."
        )

    df = pd.read_csv(args.data)
    print(f"Đã nạp dữ liệu: {args.data} ({len(df):,} bài luận × {df.shape[1]} cột)")

    if args.model == "bert":
        run_baseline2_bert_cv(
            df=df,
            folds=args.folds,
            output_dir=args.output_dir,
            model_name=args.bert_name,
            max_length=args.max_length,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            grad_accum=args.grad_accum,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            grad_checkpointing=not args.no_grad_checkpointing,
            use_fp16=not args.no_fp16,
            patience=args.patience,
            max_samples_per_fold=args.max_samples_per_fold,
            resume=not args.no_resume,
            save_checkpoints=args.save_checkpoints,
            seed=args.seed,
        )
        return

    models_to_run = ["ridge", "lightgbm"] if args.model == "baseline1" else [args.model]
    run_baseline1_cv(
        df=df,
        run_models=models_to_run,
        folds=args.folds,
        output_dir=args.output_dir,
        ridge_alpha=args.ridge_alpha,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
