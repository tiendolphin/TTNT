"""
training/summarize_baselines.py — Tổng hợp kết quả thực nghiệm Baseline 1 & Baseline 2 (T2.5).

Đọc các tệp metrics JSON đã chạy trên cùng bộ chia 5-Fold Stratified CV tại
`training/results/baselines/`, xuất bảng tổng hợp CSV + biểu đồ so sánh 300 DPI vào
`docs/figures/baselines/` phục vụ báo cáo đồ án TTNT và cập nhật Mục 4 của `docs/taskboard.md`.

Taskboard: T2.5 [P0]
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "training" / "results" / "baselines"
FIG_DIR = PROJECT_ROOT / "docs" / "figures" / "baselines"

MODEL_SPECS = [
    ("baseline1_ridge_metrics.json", "Baseline 1: TF-IDF + Linguistic + Ridge", "Ridge", "#64748B"),
    ("baseline1_lightgbm_metrics.json", "Baseline 1: TF-IDF + Linguistic + LightGBM", "LightGBM", "#0EA5E9"),
    ("baseline2_bert_metrics.json", "Baseline 2: bert-base-uncased Multi-Task", "BERT-base", "#2563EB"),
]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    loaded: list[tuple[str, str, str, dict]] = []
    for fname, full_label, short_label, color in MODEL_SPECS:
        fpath = RESULTS_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Thiếu tệp kết quả: {fpath}")
        with open(fpath, "r", encoding="utf-8") as f:
            loaded.append((full_label, short_label, color, json.load(f)))

    summary_rows = []
    prompt_rows = []
    for full_label, short_label, _, data in loaded:
        m = data["oof_metrics"]
        pt = m["per_target"]
        cv_mean = data["cv_mean_qwk_across_folds"]
        cv_std = data["cv_std_qwk_across_folds"]
        summary_rows.append({
            "Model": full_label,
            "Short": short_label,
            "Mean_QWK_OOF": round(m["mean_qwk"], 4),
            "Mean_QWK_5Fold_SD": f"{cv_mean:.4f} ± {cv_std:.4f}",
            "RMSE_0_10": round(m["overall_rmse_10"], 4),
            "MAE_0_10": round(m["overall_mae_10"], 4),
            "Overall_Pearson_r": round(m["overall_pearson"], 4),
            "Overall_Spearman_rho": round(m["overall_spearman"], 4),
            "Grammar_Pearson_r": round(pt["grammar"]["pearson"], 4),
            "Vocab_Pearson_r": round(pt["vocabulary"]["pearson"], 4),
            "Coherence_Pearson_r": round(pt["coherence"]["pearson"], 4),
            "Mean_3Trait_Pearson_r": round(m["mean_trait_pearson"], 4),
        })
        p_row = {"Model": short_label}
        for sid in range(1, 9):
            q = m["per_prompt_qwk"].get(str(sid), m["per_prompt_qwk"].get(sid, 0.0))
            p_row[f"Set_{sid}"] = round(float(q), 4)
        p_row["Mean_QWK"] = round(m["mean_qwk"], 4)
        prompt_rows.append(p_row)

    df_summary = pd.DataFrame(summary_rows)
    df_prompts = pd.DataFrame(prompt_rows)

    summary_csv = RESULTS_DIR / "m2_baselines_comparison.csv"
    prompts_csv = RESULTS_DIR / "m2_baselines_per_prompt_qwk.csv"
    df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    df_prompts.to_csv(prompts_csv, index=False, encoding="utf-8-sig")

    # Biểu đồ 1: So sánh tổng quan Baseline 1 (Ridge & LightGBM) vs Baseline 2 (BERT-base)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Trái: QWK từng bộ đề Set 1..8 + Mean QWK
    x = np.arange(9)
    width = 0.25
    labels_x = [f"Set {s}" for s in range(1, 9)] + ["Mean"]
    for idx, (_, short_label, color, data) in enumerate(loaded):
        m = data["oof_metrics"]
        vals = [
            float(m["per_prompt_qwk"].get(str(s), m["per_prompt_qwk"].get(s, 0.0)))
            for s in range(1, 9)
        ] + [float(m["mean_qwk"])]
        bars = ax1.bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            color=color,
            edgecolor="#1E293B",
            linewidth=0.4,
            label=f"{short_label} (Mean={m['mean_qwk']:.4f})",
        )
        # Gắn nhãn giá trị cho cột Mean (xoay dọc gọn tránh chạm nhau)
        h_mean = bars[-1].get_height()
        ax1.text(
            bars[-1].get_x() + bars[-1].get_width() / 2,
            h_mean + 0.010,
            f"{h_mean:.3f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=8.0,
            fontweight="bold",
            color="#0F172A",
        )

    ax1.axvline(7.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_x)
    ax1.set_ylim(0.50, 0.96)
    ax1.set_title("So sánh QWK trên 8 Bộ đề ASAP (5-Fold Stratified CV)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Quadratic Weighted Kappa (QWK)", fontsize=10.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.8, frameon=True)
    ax1.grid(axis="x", visible=False)
    sns.despine(ax=ax1)

    # Phải: So sánh Pearson r cho Overall & 3 tiêu chí thành phần
    metrics_x = np.arange(4)
    metric_labels = ["Overall", "Grammar", "Vocabulary", "Coherence"]
    metric_keys = ["Overall_Pearson_r", "Grammar_Pearson_r", "Vocab_Pearson_r", "Coherence_Pearson_r"]
    for idx, (_, short_label, color, _) in enumerate(loaded):
        row = df_summary.iloc[idx]
        vals = [float(row[k]) for k in metric_keys]
        bars = ax2.bar(
            metrics_x + (idx - 1) * width,
            vals,
            width=width,
            color=color,
            edgecolor="#1E293B",
            linewidth=0.4,
            label=short_label,
        )
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )

    ax2.set_xticks(metrics_x)
    ax2.set_xticklabels(metric_labels)
    ax2.set_ylim(0.65, 0.95)
    ax2.set_title("Tương quan Pearson r theo 4 Mục tiêu (5-Fold OOF)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylabel("Hệ số tương quan Pearson r", fontsize=10.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.8, frameon=True)
    ax2.grid(axis="x", visible=False)
    sns.despine(ax=ax2)

    fig.suptitle("Tổng hợp Thực nghiệm M2 — Baseline 1 (Ridge / LightGBM) vs Baseline 2 (BERT-base Multi-Task)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig_path = FIG_DIR / "fig08_m2_baselines_comparison.png"
    fig.savefig(fig_path)
    plt.close(fig)

    print("=== Bảng tổng hợp M2 Baselines ===")
    print(df_summary.to_string(index=False))
    print("\n=== QWK từng bộ đề ===")
    print(df_prompts.to_string(index=False))
    print(f"\nĐã lưu CSV : {summary_csv}")
    print(f"Đã lưu CSV : {prompts_csv}")
    print(f"Đã lưu ảnh : {fig_path}")


if __name__ == "__main__":
    main()
