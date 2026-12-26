"""
training/summarize_m3.py — Tổng hợp kết quả thực nghiệm M3 (DeBERTa-v3-base CV, LOPO, ONNX INT8 & Error Analysis).

Đọc các tệp metrics JSON từ M2 (`training/results/baselines/`) và M3 (`training/results/deberta_v3/`),
cùng bảng phân tích lỗi T3.4 (`docs/reports/t3_4_error_analysis.csv`), xuất:
- `training/results/deberta_v3/m3_all_models_comparison.csv`
- `training/results/deberta_v3/m3_per_prompt_qwk_comparison.csv`
- `docs/figures/deberta/fig09_m3_all_models_comparison.png` (300 DPI)
- `docs/figures/deberta/fig10_m3_lopo_and_error_analysis.png` (300 DPI)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINES_DIR = PROJECT_ROOT / "training" / "results" / "baselines"
DEBERTA_DIR = PROJECT_ROOT / "training" / "results" / "deberta_v3"
ERROR_CSV = PROJECT_ROOT / "docs" / "reports" / "t3_4_error_analysis.csv"
FIG_DIR = PROJECT_ROOT / "docs" / "figures" / "deberta"

CV_MODEL_SPECS = [
    (BASELINES_DIR / "baseline1_ridge_metrics.json", "Baseline 1: Ridge", "Ridge", "#94A3B8"),
    (BASELINES_DIR / "baseline1_lightgbm_metrics.json", "Baseline 1: LightGBM", "LightGBM", "#38BDF8"),
    (BASELINES_DIR / "baseline2_bert_metrics.json", "Baseline 2: BERT-base", "BERT-base", "#2563EB"),
    (DEBERTA_DIR / "deberta_cv_metrics.json", "Chính: DeBERTa-v3-base (768+SW)", "DeBERTa-v3", "#059669"),
]

ROOT_CAUSE_LABELS = {
    "Nhieu_nhan_du_lieu": "Nhiễu nhãn dữ liệu gốc\n(ASAP label noise)",
    "Thang_diem_roi_rac_va_cham_gat": "Thang rời rạc 0–3 &\ngiám khảo chấm gắt",
    "Bai_ngan_dung_y_thieu_do_dai": "Bài ngắn (<55 từ) đúng ý\nnhưng bị phạt độ dài",
    "Lac_huong_noi_dung_nguon": "Lạc hướng bài đọc nguồn\n(thiếu toàn văn ngữ cảnh)",
    "Thien_lech_do_dai_va_trich_dan": "Thiên lệch độ dài &\ntrích dẫn văn bản nguồn",
}


def _get_prompt_qwk(per_prompt_dict: dict, set_id: int) -> float:
    return float(per_prompt_dict.get(str(set_id), per_prompt_dict.get(set_id, np.nan)))


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Thiếu tệp kết quả: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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

    loaded_cv: list[tuple[str, str, str, dict]] = []
    for path, full_label, short_label, color in CV_MODEL_SPECS:
        loaded_cv.append((full_label, short_label, color, _load_json(path)))

    lopo_data = _load_json(DEBERTA_DIR / "deberta_lopo_metrics.json")
    onnx_data = _load_json(DEBERTA_DIR / "onnx_export_report.json")
    df_err = pd.read_csv(ERROR_CSV)

    # 1. Tổng hợp CSV so sánh toàn diện
    summary_rows = []
    prompt_rows = []

    for full_label, short_label, _, data in loaded_cv:
        m = data["oof_metrics"]
        pt = m["per_target"]
        cv_mean = float(data["cv_mean_qwk_across_folds"])
        cv_std = float(data["cv_std_qwk_across_folds"])
        summary_rows.append({
            "Model": full_label,
            "Short": short_label,
            "Protocol": "5-Fold CV (OOF 12,978)",
            "Mean_QWK": round(float(m["mean_qwk"]), 4),
            "Mean_QWK_SD": f"{cv_mean:.4f} ± {cv_std:.4f}",
            "RMSE_0_10": round(float(m["overall_rmse_10"]), 4),
            "MAE_0_10": round(float(m["overall_mae_10"]), 4),
            "Overall_Pearson_r": round(float(m["overall_pearson"]), 4),
            "Overall_Spearman_rho": round(float(m["overall_spearman"]), 4),
            "Grammar_Pearson_r": round(float(pt["grammar"]["pearson"]), 4),
            "Vocab_Pearson_r": round(float(pt["vocabulary"]["pearson"]), 4),
            "Coherence_Pearson_r": round(float(pt["coherence"]["pearson"]), 4),
            "Mean_3Trait_Pearson_r": round(float(m["mean_trait_pearson"]), 4),
        })
        p_row = {"Model": short_label, "Protocol": "5-Fold CV"}
        for sid in range(1, 9):
            p_row[f"Set_{sid}"] = round(_get_prompt_qwk(m["per_prompt_qwk"], sid), 4)
        p_row["Mean_QWK"] = round(float(m["mean_qwk"]), 4)
        prompt_rows.append(p_row)

    # Thêm dòng LOPO (Cross-Prompt 8 bộ đề)
    lm = lopo_data["oof_metrics"]
    lpt = lm["per_target"]
    summary_rows.append({
        "Model": "DeBERTa-v3-base (Cross-Prompt LOPO)",
        "Short": "DeBERTa-v3 LOPO",
        "Protocol": "8-Prompt LOPO (12,978)",
        "Mean_QWK": round(float(lm["mean_qwk"]), 4),
        "Mean_QWK_SD": f"{lopo_data['lopo_mean_qwk']:.4f} ± {lopo_data['lopo_std_qwk']:.4f}",
        "RMSE_0_10": round(float(lm["overall_rmse_10"]), 4),
        "MAE_0_10": round(float(lm["overall_mae_10"]), 4),
        "Overall_Pearson_r": round(float(lm["overall_pearson"]), 4),
        "Overall_Spearman_rho": round(float(lm["overall_spearman"]), 4),
        "Grammar_Pearson_r": round(float(lpt["grammar"]["pearson"]), 4),
        "Vocab_Pearson_r": round(float(lpt["vocabulary"]["pearson"]), 4),
        "Coherence_Pearson_r": round(float(lpt["coherence"]["pearson"]), 4),
        "Mean_3Trait_Pearson_r": round(float(lm["mean_trait_pearson"]), 4),
    })
    lopo_p_row = {"Model": "DeBERTa-v3 LOPO", "Protocol": "8-Prompt LOPO"}
    for sid in range(1, 9):
        lopo_p_row[f"Set_{sid}"] = round(_get_prompt_qwk(lm["per_prompt_qwk"], sid), 4)
    lopo_p_row["Mean_QWK"] = round(float(lm["mean_qwk"]), 4)
    prompt_rows.append(lopo_p_row)

    # Thêm dòng ONNX INT8 (Fold 4 = 2,595 bài)
    om = onnx_data["verification"]["onnx_int8_metrics"]
    opt = om["per_target"]
    summary_rows.append({
        "Model": "DeBERTa-v3-base ONNX INT8 (Best Fold 4)",
        "Short": "DeBERTa ONNX INT8",
        "Protocol": f"Fold {onnx_data['verification']['verify_fold']} ({onnx_data['verification']['n_samples']})",
        "Mean_QWK": round(float(om["mean_qwk"]), 4),
        "Mean_QWK_SD": f"ΔQWK={onnx_data['verification']['qwk_drop']:+.4f}",
        "RMSE_0_10": round(float(om["overall_rmse_10"]), 4),
        "MAE_0_10": round(float(om["overall_mae_10"]), 4),
        "Overall_Pearson_r": round(float(om["overall_pearson"]), 4),
        "Overall_Spearman_rho": round(float(om["overall_spearman"]), 4),
        "Grammar_Pearson_r": round(float(opt["grammar"]["pearson"]), 4),
        "Vocab_Pearson_r": round(float(opt["vocabulary"]["pearson"]), 4),
        "Coherence_Pearson_r": round(float(opt["coherence"]["pearson"]), 4),
        "Mean_3Trait_Pearson_r": round(float(om["mean_trait_pearson"]), 4),
    })
    onnx_p_row = {"Model": "DeBERTa ONNX INT8", "Protocol": "Fold 4"}
    for sid in range(1, 9):
        onnx_p_row[f"Set_{sid}"] = round(_get_prompt_qwk(om["per_prompt_qwk"], sid), 4)
    onnx_p_row["Mean_QWK"] = round(float(om["mean_qwk"]), 4)
    prompt_rows.append(onnx_p_row)

    df_summary = pd.DataFrame(summary_rows)
    df_prompts = pd.DataFrame(prompt_rows)

    summary_csv = DEBERTA_DIR / "m3_all_models_comparison.csv"
    prompts_csv = DEBERTA_DIR / "m3_per_prompt_qwk_comparison.csv"
    df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    df_prompts.to_csv(prompts_csv, index=False, encoding="utf-8-sig")

    # =========================================================================
    # BIỂU ĐỒ 9: So sánh 4 mô hình trên 5-Fold Stratified CV (OOF 12,978 bài)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    x = np.arange(9)
    width = 0.20
    labels_x = [f"Set {s}" for s in range(1, 9)] + ["Mean"]
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for idx, (_, short_label, color, data) in enumerate(loaded_cv):
        m = data["oof_metrics"]
        vals = [_get_prompt_qwk(m["per_prompt_qwk"], s) for s in range(1, 9)] + [float(m["mean_qwk"])]
        bars = ax1.bar(
            x + offsets[idx],
            vals,
            width=width,
            color=color,
            edgecolor="#0F172A",
            linewidth=0.45,
            label=f"{short_label} (Mean={m['mean_qwk']:.4f})",
        )
        # Gắn nhãn giá trị cho DeBERTa-v3 trên tất cả cột và cho 4 cột tại Mean (xoay dọc đồng nhất)
        if idx == 3:
            for b_i, b in enumerate(bars):
                h = b.get_height()
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    h + 0.008,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5 if b_i < 8 else 7.8,
                    fontweight="bold",
                    color="#065F46",
                    rotation=90,
                )
        else:
            h_mean = bars[-1].get_height()
            ax1.text(
                bars[-1].get_x() + bars[-1].get_width() / 2,
                h_mean + 0.008,
                f"{h_mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#334155",
                rotation=90,
            )

    ax1.axvline(7.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_x, fontsize=9.5)
    ax1.set_ylim(0.55, 0.96)
    ax1.set_title(
        "So sánh QWK trên 8 Bộ đề ASAP — DeBERTa-v3 vượt 8/8 đề (5-Fold CV)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Quadratic Weighted Kappa (QWK)", fontsize=10.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.8, frameon=True)
    ax1.grid(axis="x", visible=False)
    sns.despine(ax=ax1)

    # Panel phải: So sánh Pearson r cho Overall & 3 tiêu chí thành phần
    mx = np.arange(4)
    m_labels = ["Overall", "Grammar", "Vocabulary", "Coherence"]
    m_keys = ["Overall_Pearson_r", "Grammar_Pearson_r", "Vocab_Pearson_r", "Coherence_Pearson_r"]
    for idx, (_, short_label, color, _) in enumerate(loaded_cv):
        row = df_summary.iloc[idx]
        vals = [float(row[k]) for k in m_keys]
        bars = ax2.bar(
            mx + offsets[idx],
            vals,
            width=width,
            color=color,
            edgecolor="#0F172A",
            linewidth=0.45,
            label=f"{short_label} (RMSE10={row['RMSE_0_10']:.2f})",
        )
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.006,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if idx == 3 else "normal",
                color="#065F46" if idx == 3 else "#334155",
                rotation=90,
            )

    ax2.set_xticks(mx)
    ax2.set_xticklabels(m_labels, fontsize=9.5)
    ax2.set_ylim(0.68, 0.94)
    ax2.set_title(
        "Tương quan Pearson r theo 4 Mục tiêu & Sai số RMSE thang 0–10",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylabel("Hệ số tương quan Pearson r", fontsize=10.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5, frameon=True)
    ax2.grid(axis="x", visible=False)
    sns.despine(ax=ax2)

    fig.suptitle(
        "Tổng hợp Thực nghiệm M2 & M3 — Ridge, LightGBM, BERT-base vs DeBERTa-v3-base Multi-Task (5-Fold CV)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig09_path = FIG_DIR / "fig09_m3_all_models_comparison.png"
    fig.savefig(fig09_path)
    plt.close(fig)

    # =========================================================================
    # BIỂU ĐỒ 10: Cross-Prompt LOPO (T3.3) vs 5-Fold CV & Phân tích lỗi (T3.4)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    cv_m = loaded_cv[3][3]["oof_metrics"]
    cv_vals = [_get_prompt_qwk(cv_m["per_prompt_qwk"], s) for s in range(1, 9)] + [float(cv_m["mean_qwk"])]
    lopo_vals = [_get_prompt_qwk(lm["per_prompt_qwk"], s) for s in range(1, 9)] + [float(lm["mean_qwk"])]

    mean_within_r = float(np.mean([r["overall_pearson"] for r in lopo_data["per_prompt_results"]]))
    x_lopo = np.arange(9)
    w_lopo = 0.35
    b_cv = ax1.bar(
        x_lopo - 0.19,
        cv_vals,
        width=w_lopo,
        color="#059669",
        edgecolor="#0F172A",
        linewidth=0.5,
        label=f"In-Prompt 5-Fold CV (Mean QWK={cv_m['mean_qwk']:.4f}, RMSE10={cv_m['overall_rmse_10']:.2f})",
    )
    b_lopo = ax1.bar(
        x_lopo + 0.19,
        lopo_vals,
        width=w_lopo,
        color="#F59E0B",
        edgecolor="#0F172A",
        linewidth=0.5,
        label=f"Cross-Prompt LOPO (Mean QWK={lm['mean_qwk']:.4f}, Within-Prompt r={mean_within_r:.4f}, RMSE10={lm['overall_rmse_10']:.2f})",
    )

    for i in range(9):
        hc = b_cv[i].get_height()
        hl = b_lopo[i].get_height()
        ax1.text(
            b_cv[i].get_x() + b_cv[i].get_width() / 2,
            hc + 0.012,
            f"{hc:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#065F46",
            rotation=90,
        )
        ax1.text(
            b_lopo[i].get_x() + b_lopo[i].get_width() / 2,
            hl + 0.012,
            f"{hl:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#B45309",
            rotation=90,
        )

    ax1.axvline(7.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x_lopo)
    ax1.set_xticklabels(labels_x, fontsize=9.5)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_title(
        "Tổng quát hóa Đề bài mới — In-Prompt 5-Fold CV vs Cross-Prompt LOPO (T3.3)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Quadratic Weighted Kappa (QWK)", fontsize=10.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=8.8, frameon=True)
    ax1.grid(axis="x", visible=False)
    sns.despine(ax=ax1)

    # Panel phải: Phân bố nguyên nhân gốc rễ Top-20 sai số lớn nhất (T3.4)
    counts = df_err["root_cause_category"].value_counts()
    cats = list(counts.index)[::-1]
    vals_err = [int(counts[c]) for c in cats]
    total_err = int(len(df_err))
    labels_err = [ROOT_CAUSE_LABELS.get(c, c) for c in cats]
    palette_err = ["#64748B", "#8B5CF6", "#0EA5E9", "#F59E0B", "#EF4444"][-len(cats):]

    y_pos = np.arange(len(cats))
    bars_err = ax2.barh(
        y_pos,
        vals_err,
        height=0.58,
        color=palette_err,
        edgecolor="#0F172A",
        linewidth=0.5,
    )
    for b, cnt in zip(bars_err, vals_err):
        pct = 100.0 * cnt / max(1, total_err)
        ax2.text(
            b.get_width() + 0.22,
            b.get_y() + b.get_height() / 2,
            f"{cnt} bài ({pct:.0f}%)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_err, fontsize=9.0)
    ax2.set_xlim(0, max(vals_err) + 2.8)
    ax2.set_xlabel("Số bài luận trong Top-20 sai số lớn nhất (100% thuộc Set 3 & Set 4)", fontsize=9.8)
    ax2.set_title(
        "Phân tích Nguyên nhân Sai số Top-20 OOF DeBERTa-v3 (T3.4)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", visible=False)
    sns.despine(ax=ax2)

    fig.suptitle(
        "Đánh giá Chuyên sâu DeBERTa-v3-base — Cross-Prompt LOPO (T3.3) & Phân tích Lỗi (T3.4)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig10_path = FIG_DIR / "fig10_m3_lopo_and_error_analysis.png"
    fig.savefig(fig10_path)
    plt.close(fig)

    print("=== Bảng tổng hợp M2 & M3 ===")
    print(df_summary.to_string(index=False))
    print("\n=== QWK từng bộ đề (Set 1–8) ===")
    print(df_prompts.to_string(index=False))
    print(f"\nĐã lưu CSV   : {summary_csv}")
    print(f"Đã lưu CSV   : {prompts_csv}")
    print(f"Đã lưu hình 9: {fig09_path}")
    print(f"Đã lưu hình 10: {fig10_path}")


if __name__ == "__main__":
    main()
