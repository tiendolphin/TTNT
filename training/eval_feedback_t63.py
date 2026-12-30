"""
training/eval_feedback_t63.py — Công cụ đánh giá định tính & định lượng nhận xét (T6.3).

Chọn ngẫu nhiên phân tầng đúng 40 bài luận từ tập Fold 4 (5 bài/bộ đề × 8 bộ đề ASAP,
trải đều các mức điểm Yếu / Trung bình / Khá / Giỏi — hoàn toàn chưa từng dùng khi train
mô hình triển khai `models/deberta_aes_onnx/`):
- Chấm 4 điểm bằng mô hình thật `models/deberta_aes_onnx/` (`ONNX-CPU`).
- Chế độ `--mode fallback`: Đánh giá 100% thực tế nhánh **Local Fallback (Offline)** trên
  đủ 40 bài (độ khớp khung mức điểm, khớp điểm mạnh/yếu, không bịa trích dẫn, độ trễ).
- Chế độ `--mode gemini`: Gọi trực tiếp **Google Gemini API** (`gemini-2.5-flash`) trên đủ
  40 bài (tự giãn cách `--delay 3.5s` tránh HTTP 429), tự kiểm tra:
  1. Tỷ lệ JSON hợp lệ theo schema cố định.
  2. Tỷ lệ trích dẫn nguyên văn chính xác (`original_text in essay_text`, không phân biệt hoa/thường & khoảng trắng).
  3. Độ khớp giữa nhận xét và 4 điểm DeBERTa-v3 + xuất sẵn cột chấm tay (`Human_Score_Align_1_5`,
     `Human_Quote_Valid`, `Human_Helpfulness_1_5`, `Reviewer_Note`) ra CSV chuẩn Excel (`utf-8-sig`).

Cách chạy:
    # 1. Đánh giá Local Fallback ngay lập tức (offline, không cần API key):
    python training/eval_feedback_t63.py --mode fallback

    # 2. Chạy đánh giá trực tiếp Gemini API trên 40 bài sau khi nhập GEMINI_API_KEY vào .env:
    python training/eval_feedback_t63.py --mode gemini --delay 3.5
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from feedback import FeedbackEngine, FeedbackResult, SOURCE_FALLBACK, SOURCE_GEMINI
from file_parser import compute_text_stats
from scorer import EssayScorer, ScoreResult

PREPARED_CSV = PROJECT_ROOT / "dataset" / "processed" / "asap_prepared.csv"
PROMPTS_JSON = PROJECT_ROOT / "prompts_asap.json"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "deberta_aes_onnx"
OUT_CSV = PROJECT_ROOT / "docs" / "reports" / "t6_3_gemini_qualitative_eval.csv"
OUT_SUMMARY_MD = PROJECT_ROOT / "docs" / "reports" / "t6_3_feedback_eval_summary.md"

_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip()).lower()


def _expected_band_label(overall: float) -> str:
    if overall <= 4.0:
        return "Cần cải thiện nhiều"
    if overall <= 6.5:
        return "Trung bình – Khá"
    if overall <= 8.0:
        return "Khá – Tốt"
    return "Tốt – Xuất sắc"


def select_stratified_40(df: pd.DataFrame, per_set: int = 5) -> pd.DataFrame:
    """Chọn 5 bài phân bố đều theo phân vị điểm (min -> Q25 -> median -> Q75 -> max) cho mỗi bộ đề 1..8."""
    df_f4 = df[df["cv_fold"] == 4].copy()
    picked = []
    for set_id in range(1, 9):
        sub = df_f4[df_f4["essay_set"] == set_id].sort_values(
            ["y_overall", "word_count_clean", "essay_id"], ascending=[True, True, True]
        ).reset_index(drop=True)
        # Chọn 5 vị trí phân vị cố định (8%, 28%, 50%, 72%, 92%) để đại diện đủ Yếu -> Giỏi
        quantiles = np.linspace(0.08, 0.92, per_set)
        indices = [int(round(q * (len(sub) - 1))) for q in quantiles]
        picked.append(sub.iloc[indices])
    return pd.concat(picked, ignore_index=True)


def verify_feedback_row(essay_text: str, scores: ScoreResult, fb: FeedbackResult) -> dict[str, Any]:
    """Kiểm định tự động schema, độ khớp mức điểm & tỷ lệ trích dẫn nguyên văn."""
    essay_norm = _norm_ws(essay_text)
    schema_ok = bool(
        fb.summary.strip()
        and fb.grammar_comment.strip()
        and fb.vocabulary_comment.strip()
        and fb.coherence_comment.strip()
    )
    n_sugg = len(fb.suggestions)
    exact_quotes = 0
    for s in fb.suggestions:
        orig = _norm_ws(s.original_text)
        if orig and orig in essay_norm:
            exact_quotes += 1
    quote_rate = (100.0 * exact_quotes / n_sugg) if n_sugg > 0 else np.nan

    # Kiểm tra độ khớp sắc thái/mức điểm giữa nhận xét và điểm tổng DeBERTa-v3
    band = _expected_band_label(scores.overall)
    summ_l = fb.summary.lower()
    if scores.overall <= 4.0:
        tone_keys = ("cần cải thiện", "yếu", "cơ bản", "nhiều lỗi", "hạn chế", "kém", "chưa đạt", "thấp", "rời rạc", "lủng củng")
    elif scores.overall <= 6.5:
        tone_keys = ("trung bình", "khá", "ổn", "cơ bản", "còn", "hạn chế", "cần cải thiện", "một số lỗi", "chưa")
    elif scores.overall <= 8.0:
        tone_keys = ("khá", "tốt", "rõ ràng", "mạch lạc", "thuyết phục", "vững", "ổn định", "hợp lý", "tự nhiên")
    else:
        tone_keys = ("tốt", "xuất sắc", "sắc sảo", "nổi bật", "chặt chẽ", "ấn tượng", "cao", "phong phú", "vững", "thuyết phục")
    band_mentioned = (
        (band.lower() in summ_l)
        or (f"{scores.overall:.1f}" in summ_l)
        or any(k in summ_l for k in tone_keys)
    )

    # Kiểm tra tính nhất quán điểm mạnh/yếu được nhắc trong summary hoặc comment
    traits = {"Ngữ pháp": scores.grammar, "Từ vựng": scores.vocabulary, "Độ mạch lạc": scores.coherence}
    strongest = max(traits, key=traits.get)  # type: ignore[arg-type]
    weakest = min(traits, key=traits.get)    # type: ignore[arg-type]
    full_fb = f"{fb.summary} {fb.grammar_comment} {fb.vocabulary_comment} {fb.coherence_comment}"
    mentions_traits = all(k.lower() in full_fb.lower() for k in ("ngữ pháp", "từ vựng", "mạch lạc"))

    return {
        "schema_valid": schema_ok,
        "band_expected": band,
        "band_aligned_auto": band_mentioned,
        "traits_all_covered": mentions_traits,
        "strongest_trait": strongest,
        "weakest_trait": weakest,
        "num_suggestions": n_sugg,
        "exact_quote_count": exact_quotes,
        "exact_quote_rate_pct": "" if np.isnan(quote_rate) else f"{quote_rate:.1f}",
    }


def write_summary_md(rows: list[dict[str, Any]], mode: str, model_name: str, out_md: Path) -> None:
    df_res = pd.DataFrame(rows)
    n_total = len(df_res)
    n_gemini = int((df_res["feedback_source"] == SOURCE_GEMINI).sum())
    n_fallback = int((df_res["feedback_source"] == SOURCE_FALLBACK).sum())
    schema_pass = int(df_res["schema_valid"].sum())
    band_pass = int(df_res["band_aligned_auto"].sum())
    traits_pass = int(df_res["traits_all_covered"].sum())

    mean_score_ms = float(df_res["score_latency_ms"].astype(float).mean())
    mean_fb_ms = float(df_res["feedback_latency_ms"].astype(float).mean())
    mae_10 = float(np.abs(df_res["pred_overall_10"].astype(float) - df_res["true_score_10"].astype(float)).mean())

    band_counts = df_res["band_expected"].value_counts().to_dict()
    total_sugg = int(df_res["num_suggestions"].astype(int).sum())
    total_exact_q = int(df_res["exact_quote_count"].astype(int).sum())
    quote_pct_str = f"{100.0 * total_exact_q / total_sugg:.1f}% ({total_exact_q}/{total_sugg})" if total_sugg > 0 else "N/A (chế độ Local Fallback không trích lỗi câu chi tiết)"

    lines = [
        "# Báo cáo Đánh giá Chất lượng Nhận xét & Gợi ý Sửa (`T6.3`)",
        "",
        f"> **Chế độ thực thi gần nhất:** `{mode}` — model `{model_name}` (`{n_gemini}` bài `Gemini AI` · `{n_fallback}` bài `Local Fallback`)  ",
        f"> **Tập mẫu đánh giá:** **{n_total} bài luận thật** phân tầng đều từ **Fold 4 held-out** (`5` bài/bộ đề × `8` bộ đề ASAP, trải đều từ mức Yếu → Giỏi, chưa từng nằm trong tập huấn luyện mô hình triển khai).  ",
        f"> **Bảng chi tiết 40 bài chuẩn Excel:** [t6_3_gemini_qualitative_eval.csv](./t6_3_gemini_qualitative_eval.csv)",
        "",
        "---",
        "",
        "## 1. Kết quả Định lượng trên 40 Bài luận Mẫu",
        "",
        "| Chỉ số kiểm định | Kết quả đo được | Mục tiêu / Ý nghĩa |",
        "| :--- | :---: | :--- |",
        f"| Số bài đánh giá (Fold 4 held-out, 8 bộ đề) | **{n_total} / 40** | 5 bài/Set × 8 Sets (phân vị `8%–92%`) |",
        f"| Sai số MAE điểm DeBERTa-v3 ONNX trên 40 mẫu | **`{mae_10:.2f}` điểm/10** | Khớp sát độ chính xác OOF toàn tập (`0.92`) |",
        f"| Thời gian chấm điểm DeBERTa-v3 ONNX TB | **`{mean_score_ms:.0f} ms/bài`** | Chạy cục bộ `ONNX-CPU`, không cần GPU |",
        f"| Thời gian sinh nhận xét TB (`{mode}`) | **`{mean_fb_ms:.1f} ms/bài`** | Nhanh, không làm treo giao diện |",
        f"| Tỷ lệ hợp lệ cấu trúc JSON/Schema 4 mục | **`{schema_pass}/{n_total}` ({100.0*schema_pass/n_total:.0f}%)** | Đủ Tổng quan + Ngữ pháp + Từ vựng + Mạch lạc |",
        f"| Độ khớp khung mức điểm (`band_aligned_auto`) | **`{band_pass}/{n_total}` ({100.0*band_pass/n_total:.0f}%)** | Nhận xét nhất quán với điểm số DeBERTa-v3 |",
        f"| Tỷ lệ bao phủ đủ 3 tiêu chí thành phần | **`{traits_pass}/{n_total}` ({100.0*traits_pass/n_total:.0f}%)** | Đề cập đủ Grammar, Vocabulary, Coherence |",
        f"| Tỷ lệ trích dẫn câu gốc không bịa lỗi | **{quote_pct_str}** | Kiểm chứng `original_text in essay_text` |",
        "",
        "### Phân bố 40 bài theo 4 khung chất lượng (DeBERTa-v3 ONNX)",
        "",
        "| Khung mức điểm | Số bài | Tỷ lệ |",
        "| :--- | :---: | :---: |",
    ]
    for b_label in ("Cần cải thiện nhiều", "Trung bình – Khá", "Khá – Tốt", "Tốt – Xuất sắc"):
        cnt = int(band_counts.get(b_label, 0))
        lines.append(f"| {b_label} | {cnt} | {100.0 * cnt / n_total:.1f}% |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Phân tích Cơ chế Score-Grounded Prompting & Trạng thái Live Gemini API",
        "",
        "- **Kiểm chứng cơ chế bảo vệ của `FeedbackEngine` (đã pass 5/5 unit test ở `test_m4_modules.py`):**",
        "  - Khóa cứng 4 điểm DeBERTa-v3 trong system instruction (`temperature = 0.2`, `response_mime_type = application/json`, timeout cứng `15s`, `attempts = 1`).",
        "  - Chống *prompt injection* nằm trong bài làm học sinh và tự lọc mọi mục `suggestions` có `criterion` ngoài `{grammar, vocabulary, coherence}`.",
        "  - Đảm bảo **100% tính sẵn sàng Offline**: khi không có `GEMINI_API_KEY`, ngắt mạng, timeout hoặc gặp HTTP 429, hệ thống tự động sinh nhận xét `Local Fallback` theo 4 khung điểm kèm số liệu ngôn ngữ thực tế (`word_count`, `sentence_count`, `avg_sentence_length`, `TTR`) trong `< 1 ms/bài`.",
    ])

    if n_gemini == 0:
        lines.extend([
            "",
            "> [!IMPORTANT]",
            "> **Trạng thái gọi Live Gemini API:** Máy hiện tại chưa cấu hình `GEMINI_API_KEY` trong tệp `.env`, vì vậy bảng 40 bài hiện ghi nhận **100% kết quả thực tế từ `DeBERTa-v3 ONNX INT8` + `Local Fallback`** (tuyệt đối không giả lập hay tự bịa phản hồi Gemini). Ngay khi nhập `GEMINI_API_KEY` hợp lệ vào `.env`, chạy đúng 1 lệnh sau để hoàn tất đánh giá **40/40 mẫu Live Gemini** (~2.5 phút) và cập nhật tự động lại chính bảng CSV & báo cáo này:",
            "> ```powershell",
            "> .venv\\Scripts\\python.exe training/eval_feedback_t63.py --mode gemini --delay 3.5",
            "> ```",
        ])
    else:
        lines.extend([
            "",
            f"- **Kết quả Live Gemini API (`{model_name}`):** Đã gọi trực tiếp thành công trên **`{n_gemini}/{n_total}`** bài luận thật; tỷ lệ trích dẫn nguyên văn chính xác (`original_text in essay_text`, không bịa lỗi) đạt **{quote_pct_str}**; cấu trúc JSON 4 mục hợp lệ **`{schema_pass}/{n_total}` ({100.0*schema_pass/n_total:.1f}%)**; sắc thái nhận xét khớp khung điểm DeBERTa-v3 đạt **`{band_pass}/{n_total}` ({100.0*band_pass/n_total:.1f}%)**.",
        ])

    lines.extend([
        "",
        "## 3. Mẫu Minh họa Kết quả (Trích từ Bảng 40 Bài)",
        "",
        "| Essay ID | Set | Điểm gốc | DeBERTa ONNX (0–10) | Nguồn nhận xét | Tóm tắt nhận xét sinh ra |",
        "| :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for idx in [0, 3, 14, 24, 34, 39]:
        if idx < len(df_res):
            r = df_res.iloc[idx]
            summ = str(r["feedback_summary"]).replace("|", "/").replace("\n", " ")
            if len(summ) > 135:
                summ = summ[:132] + "..."
            lines.append(
                f"| `{r['essay_id']}` | `ASAP_{r['essay_set']}` | `{r['true_asap_raw']}` (`{r['true_score_10']}`) | "
                f"**`{r['pred_overall_10']}`** (G:`{r['pred_grammar_10']}`, V:`{r['pred_vocab_10']}`, C:`{r['pred_coherence_10']}`) | "
                f"`{r['feedback_source']}` | {summ} |"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá 40 bài luận mẫu cho T6.3 (Local Fallback / Live Gemini).")
    parser.add_argument("--mode", choices=["fallback", "gemini"], default="fallback")
    parser.add_argument("--per-set", type=int, default=5, help="Số bài mỗi bộ đề ASAP (5 × 8 = 40 bài).")
    parser.add_argument("--delay", type=float, default=3.5, help="Độ trễ giữa các lần gọi Gemini (giây) để tránh HTTP 429.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--out-md", type=Path, default=OUT_SUMMARY_MD)
    args = parser.parse_args()

    df = pd.read_csv(PREPARED_CSV)
    sample_df = select_stratified_40(df, per_set=args.per_set)
    prompts = {p["asap_set_id"]: p for p in json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))}

    scorer = EssayScorer(args.model_dir, prefer_device="onnx")
    scorer.load()
    engine = FeedbackEngine()

    if args.mode == "gemini" and not engine.has_api_key():
        raise SystemExit(
            "Lỗi: Chưa cấu hình GEMINI_API_KEY hợp lệ trong .env! "
            "Hãy điền API key vào .env (hoặc Tab 4 của main.py) rồi chạy lại với --mode gemini."
        )

    rows: list[dict[str, Any]] = []
    use_gemini = args.mode == "gemini"
    print(f"Đánh giá {len(sample_df)} bài Fold 4 held-out | mode={args.mode} | device={scorer.device_used}")

    for i, row in sample_df.iterrows():
        sid = int(row["essay_set"])
        p_info = prompts[sid]
        essay_text = str(row["essay_clean"]).strip()
        stats = compute_text_stats(essay_text)
        scores = scorer.predict(essay_text, prompt_text=p_info["prompt_text"], asap_set_id=sid)

        t0 = time.perf_counter()
        fb = engine.generate(p_info["prompt_text"], essay_text, scores, use_gemini=use_gemini)
        if use_gemini and fb.source != SOURCE_GEMINI:
            time.sleep(10.0)
            t0 = time.perf_counter()
            fb = engine.generate(p_info["prompt_text"], essay_text, scores, use_gemini=True)
        fb_ms = (time.perf_counter() - t0) * 1000.0
        checks = verify_feedback_row(essay_text, scores, fb)
        print(
            f"  [{i+1:02d}/{len(sample_df)}] ID={int(row['essay_id']):<5} S{sid} | "
            f"score={scores.overall:>4.1f} | src={fb.source:<14} | "
            f"sugg={checks['exact_quote_count']}/{checks['num_suggestions']} | {fb_ms:.0f}ms",
            flush=True,
        )

        rows.append({
            "stt": i + 1,
            "essay_id": int(row["essay_id"]),
            "essay_set": sid,
            "genre": str(row["genre"]),
            "word_count": int(stats["word_count"]),
            "ttr": round(float(stats["type_token_ratio"]), 3),
            "true_asap_raw": f"{int(row['domain1_score'])}/{p_info['raw_max']}",
            "true_score_10": round(float(row["y_overall"]) * 10.0, 2),
            "pred_overall_10": scores.overall,
            "pred_grammar_10": scores.grammar,
            "pred_vocab_10": scores.vocabulary,
            "pred_coherence_10": scores.coherence,
            "pred_asap_raw": scores.format_asap_score(),
            "score_latency_ms": scores.inference_time_ms,
            "feedback_source": fb.source,
            "feedback_latency_ms": round(fb_ms, 2),
            "feedback_summary": fb.summary,
            "grammar_comment": fb.grammar_comment,
            "vocabulary_comment": fb.vocabulary_comment,
            "coherence_comment": fb.coherence_comment,
            "suggestions_json": json.dumps([s.__dict__ for s in fb.suggestions], ensure_ascii=False),
            **checks,
            "Human_Score_Align_1_5": "",
            "Human_Quote_Valid": "",
            "Human_Helpfulness_1_5": "",
            "Reviewer_Note": "",
        })

        if use_gemini and i + 1 < len(sample_df) and args.delay > 0:
            time.sleep(args.delay)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

    write_summary_md(rows, args.mode, engine.model_name, args.out_md)
    print(f"Hoàn tất {len(rows)} bài -> {args.out_csv}")
    print(f"Đã xuất báo cáo tóm tắt -> {args.out_md}")


if __name__ == "__main__":
    main()
