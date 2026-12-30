"""
test_pipeline.py — Script kiểm thử nhanh CLI toàn chuỗi M4:
    file_parser -> scorer -> feedback -> db
ở cả 2 chế độ **Offline (Local Fallback)** và **Online (Gemini AI)**.

Tham chiếu: docs/taskboard.md (T4.7 [P1])

Cách chạy:
    # Kiểm thử mặc định (tự dùng models/deberta_aes_onnx/ nếu đã có; nếu chưa có và truyền
    # --tiny-model sẽ tự tạo mô hình DeBERTa-v3 ONNX mini tạm trong thư mục temp để test luồng)
    python test_pipeline.py
    python test_pipeline.py --tiny-model
    python test_pipeline.py --tiny-model --mock-online

    # Kiểm thử với 1 tệp bài luận thật (.txt / .docx / .pdf) và đề ASAP cụ thể
    python test_pipeline.py --file demo_samples/sample_01.docx --asap-set 1 --mode both

    # Chỉ chạy chế độ Offline hoặc chỉ Online
    python test_pipeline.py --mode offline
    python test_pipeline.py --mode online
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from db import (
    EXPORT_CLEAN_COLUMNS,
    build_record,
    create_database,
    export_clean_csv,
    load_all_results,
    save_result,
    update_feedback,
)
from feedback import FeedbackEngine, FeedbackResult, SOURCE_GEMINI
from file_parser import compute_text_stats, extract_text_from_file
from scorer import DEFAULT_MODEL_DIR, EssayScorer, FALLBACK_PYTORCH_DIR

PROJECT_ROOT = Path(__file__).resolve().parent

# Bài luận mẫu tiếng Anh (cố ý giữ vài lỗi ngữ pháp tự nhiên để kiểm chứng Gemini & giữ nguyên lỗi)
SAMPLE_ESSAY_TEXT = (
    "Dear Editor,\n\n"
    "In today's modern world, computers has become an essential part of our daily lives. "
    "Students use them every day to research information, finish homework, and communicate "
    "with teachers and friends across the globe. Because of this, learning becomes faster "
    "and more convenient than before.\n\n"
    "However, spending too many time in front of a screen also create some problems. "
    "Many teenagers prefers playing online games instead of exercising outside or talking "
    "with their family. In conclusion, computers bring huge benefits to society, but people "
    "must balance screen time with real-life activities."
)


def _load_py_module(name: str, rel_path: str):
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Không thể nạp module kiểm thử: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_tiny_onnx_model(target_root: Path, keep_fp32: bool = False) -> Path:
    """
    Tạo một mô hình DeBERTa-v3 ONNX INT8 thu nhỏ (hidden=64, 2 tầng, trọng số ngẫu nhiên cố định)
    trong thư mục tạm để kiểm chứng pipeline khi chưa có trọng số thật từ `T3.2`/`T3.5`.
    """
    import torch
    from transformers import AutoTokenizer, DebertaV2Config, DebertaV2Model

    local_tok_dir = PROJECT_ROOT / "models" / "hf_pretrained" / "bert-base-uncased"
    if not local_tok_dir.is_dir():
        raise FileNotFoundError(
            "Không tìm thấy tokenizer cục bộ tại 'models/hf_pretrained/bert-base-uncased' "
            "để dựng mô hình ONNX mini tạm."
        )

    train_mod = _load_py_module("_tmp_train_deberta_v3", "training/03_train_deberta_v3.py")
    export_mod = _load_py_module("_tmp_export_onnx", "training/export_onnx.py")

    tok = AutoTokenizer.from_pretrained(str(local_tok_dir), local_files_only=True)
    cfg = DebertaV2Config(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=512,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
        position_buckets=64,
        type_vocab_size=0,
    )
    torch.manual_seed(42)
    encoder = DebertaV2Model(cfg)
    model = train_mod.DebertaV3MultiTaskRegressor(encoder=encoder, head_hidden_dim=32, dropout=0.1)

    pt_dir = target_root / "tiny_pt"
    onnx_dir = target_root / "tiny_onnx"
    train_mod.save_model_bundle(model, tok, pt_dir, metadata={"max_length": 256, "source": "cli_tiny_smoke"})
    export_mod.export_and_quantize(pt_dir, onnx_dir, opset=17, keep_fp32=keep_fp32)
    return onnx_dir


def _load_prompt_info(asap_set_id: int | None, custom_prompt: str | None) -> tuple[str, str, int | None]:
    if custom_prompt:
        return "Tu_Do", custom_prompt.strip(), None
    if asap_set_id is None:
        return "Tu_Do", "General English Essay", None

    prompts_path = PROJECT_ROOT / "prompts_asap.json"
    if prompts_path.is_file():
        with open(prompts_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            if int(item["asap_set_id"]) == int(asap_set_id):
                return str(item["code"]), str(item["prompt_text"]), int(asap_set_id)

    return f"ASAP_{asap_set_id}", f"ASAP Essay Prompt {asap_set_id}", int(asap_set_id)


def _has_real_model(model_dir: str) -> bool:
    candidates = [Path(model_dir), PROJECT_ROOT / model_dir]
    if model_dir.replace("\\", "/").rstrip("/") == DEFAULT_MODEL_DIR:
        candidates.extend([Path(FALLBACK_PYTORCH_DIR), PROJECT_ROOT / FALLBACK_PYTORCH_DIR])
    for cand in candidates:
        if cand.is_dir() and any(
            (cand / name).is_file()
            for name in ("model_quantized.onnx", "model.onnx", "model.safetensors", "pytorch_model.bin")
        ):
            return True
    return False


def _mock_gemini_payload() -> str:
    payload = {
        "summary": "Bài luận trình bày rõ hai mặt của máy tính (mô phỏng phản hồi Gemini để kiểm thử pipeline).",
        "grammar_comment": "Còn một số lỗi hòa hợp chủ-vị ở thì hiện tại đơn và danh từ không đếm được.",
        "vocabulary_comment": "Từ vựng rõ nghĩa, quen thuộc với chủ đề công nghệ và đời sống học đường.",
        "coherence_comment": "Bố cục 2 đoạn đối lập lợi ích và hạn chế khá mạch lạc, có câu kết luận.",
        "suggestions": [
            {
                "criterion": "grammar",
                "original_text": "computers has become",
                "suggested_text": "computers have become",
                "explanation": "Chủ ngữ số nhiều 'computers' cần đi với trợ động từ 'have'.",
            },
            {
                "criterion": "grammar",
                "original_text": "too many time",
                "suggested_text": "too much time",
                "explanation": "'time' (thời gian) là danh từ không đếm được nên dùng 'much'.",
            },
            {
                "criterion": "grammar",
                "original_text": "Many teenagers prefers",
                "suggested_text": "Many teenagers prefer",
                "explanation": "Chủ ngữ số nhiều 'Many teenagers' đi với động từ nguyên mẫu 'prefer'.",
            },
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def _print_feedback(title: str, fb: FeedbackResult) -> None:
    print(f"\n--- {title} ---")
    print(f"  Nguồn      : {fb.source}")
    if fb.warning:
        print(f"  Cảnh báo   : {fb.warning}")
    print(f"  Tổng quan  : {fb.summary}")
    print(f"  Ngữ pháp   : {fb.grammar_comment}")
    print(f"  Từ vựng    : {fb.vocabulary_comment}")
    print(f"  Mạch lạc   : {fb.coherence_comment}")
    print(f"  Gợi ý sửa  : {len(fb.suggestions)} mục")
    for idx, sug in enumerate(fb.suggestions[:5], start=1):
        print(f"    {idx}. [{sug.criterion}] '{sug.original_text}' -> '{sug.suggested_text}' ({sug.explanation})")


def run_pipeline(args: argparse.Namespace) -> int:
    # Bảo đảm stdout Windows in được tiếng Việt có dấu ngay cả trên console cp1252
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 72)
    print("KIỂM THỬ PIPELINE M4: file_parser -> scorer -> feedback -> db")
    print("=" * 72)

    with tempfile.TemporaryDirectory(prefix="ttnt_m4_cli_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. Chuẩn bị tệp bài luận đầu vào
        if args.file:
            essay_path = Path(args.file)
        else:
            essay_path = tmp_dir / "sample_student_essay.txt"
            essay_path.write_text(SAMPLE_ESSAY_TEXT, encoding="utf-8")

        parsed = extract_text_from_file(essay_path)
        stats = compute_text_stats(parsed.text)
        print(
            f"[1/5] file_parser : OK | tệp={parsed.filename} ({parsed.source_format}) | "
            f"{stats['word_count']} từ, {stats['sentence_count']} câu, "
            f"TB={stats['avg_sentence_length']} từ/câu, TTR={stats['type_token_ratio']}"
        )

        # 2. Xác định thư mục trọng số mô hình (thật hoặc ONNX mini tạm)
        using_tiny = False
        if args.tiny_model or not _has_real_model(args.model_dir):
            if not args.tiny_model:
                print(
                    f"[Cảnh báo] Chưa thấy trọng số thật tại '{args.model_dir}'. "
                    "Tự động dựng mô hình DeBERTa-v3 ONNX mini tạm để kiểm chứng luồng "
                    "(điểm số chỉ mang tính thử nghiệm, không phải độ chính xác thật)."
                )
            model_dir = str(build_tiny_onnx_model(tmp_dir))
            using_tiny = True
        else:
            model_dir = args.model_dir

        de_bai_code, prompt_text, asap_set_id = _load_prompt_info(args.asap_set, args.prompt)

        # 3. Nạp mô hình & chấm điểm
        scorer = EssayScorer(model_dir=model_dir, prefer_device=args.device)
        try:
            scorer.load()
            scores = scorer.predict(parsed.text, prompt_text=prompt_text, asap_set_id=asap_set_id)
            tag = " [TINY SMOKE MODEL]" if using_tiny else ""
            print(
                f"[2/5] scorer      : OK{tag} | thiết bị={scores.device_used} | "
                f"cửa sổ={scorer.last_num_windows} | thời gian={scores.inference_time_ms} ms"
            )
            print(
                f"                    Overall={scores.overall:.1f}/10 | "
                f"Grammar={scores.grammar:.1f} | Vocab={scores.vocabulary:.1f} | "
                f"Coherence={scores.coherence:.1f} | ASAP ({de_bai_code})={scores.format_asap_score()}"
            )
        finally:
            scorer.unload()

        # 4. Sinh nhận xét Offline & Online
        engine = FeedbackEngine(model_name=args.gemini_model, timeout_seconds=args.timeout)
        fb_offline: FeedbackResult | None = None
        fb_online: FeedbackResult | None = None

        if args.mode in ("both", "offline"):
            fb_offline = engine.generate(prompt_text, parsed.text, scores, use_gemini=False)
            print(f"[3/5] feedback    : Offline OK -> nguồn='{fb_offline.source}'")
            _print_feedback("KẾT QUẢ OFFLINE (LOCAL FALLBACK)", fb_offline)

        if args.mode in ("both", "online"):
            if args.mock_online:
                fake_client = SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=lambda **_: SimpleNamespace(text=_mock_gemini_payload())
                    )
                )
                with patch.object(engine, "_resolve_api_key", return_value="mock-api-key-123456"), patch.object(
                    engine, "_get_client", return_value=fake_client
                ):
                    fb_online = engine.generate(prompt_text, parsed.text, scores, use_gemini=True)
                print(
                    f"[4/5] feedback    : Online (MOCK) OK -> nguồn='{fb_online.source}', "
                    f"gợi ý={len(fb_online.suggestions)}"
                )
            else:
                fb_online = engine.generate(prompt_text, parsed.text, scores, use_gemini=True)
                status = "THÀNH CÔNG (Gemini thật)" if fb_online.source == SOURCE_GEMINI else "ĐÃ FALLBACK"
                print(f"[4/5] feedback    : Online {status} -> nguồn='{fb_online.source}'")
            _print_feedback("KẾT QUẢ ONLINE (GEMINI AI / FALLBACK)", fb_online)

        # 5. Lưu CSV, cập nhật feedback (nếu có cả 2) & xuất báo cáo 14 cột
        csv_path = Path(args.csv_path) if args.csv_path else (tmp_dir / "ketqua_chamdiem_test.csv")
        export_path = tmp_dir / "baocao_14cot_test.csv"
        create_database(csv_path)

        initial_fb = fb_offline or fb_online
        assert initial_fb is not None
        record = build_record(
            ten_bai_hoac_file=parsed.filename,
            dinh_dang=parsed.source_format,
            de_bai=de_bai_code,
            so_tu=parsed.word_count,
            scores=scores,
            feedback=initial_fb,
            noi_dung_bai_luan=parsed.text,
            ma_lo="CLI_Test",
        )
        ma_bai = save_result(record, csv_path=csv_path)

        if fb_offline is not None and fb_online is not None:
            update_feedback(ma_bai, fb_online, csv_path=csv_path)

        df = load_all_results(csv_path=csv_path)
        row = df.loc[df["Ma_Bai"] == ma_bai].iloc[0]
        restored = FeedbackResult.from_detail_json(
            str(row["Chi_Tiet_JSON"]),
            source=str(row["Nguon_Nhan_Xet"]),
            summary=str(row["Nhan_Xet_Tong_Quan"]),
        )
        assert restored.source == str(row["Nguon_Nhan_Xet"])

        export_clean_csv(df, export_path)
        raw_bytes = export_path.read_bytes()
        assert raw_bytes.startswith(b"\xef\xbb\xbf"), "File xuất CSV thiếu UTF-8 BOM!"
        header_line = raw_bytes.decode("utf-8-sig").splitlines()[0]
        exported_cols = [c.strip('"') for c in header_line.split(",")]
        assert exported_cols == EXPORT_CLEAN_COLUMNS, f"Sai cột xuất CSV: {exported_cols}"

        print(
            f"\n[5/5] db          : OK | Ma_Bai={ma_bai} | tổng dòng={len(df)} | "
            f"xuất báo cáo {len(exported_cols)} cột UTF-8-SIG + QUOTE_ALL"
        )
        print("=" * 72)
        print("HOÀN TẤT: Toàn bộ chuỗi pipeline M4 hoạt động ổn định!")
        return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm thử nhanh CLI chuỗi file_parser -> scorer -> feedback -> db (T4.7)."
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Thư mục trọng số mô hình.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "onnx", "cpu"),
        help="Thiết bị suy luận ưu tiên (mặc định: auto).",
    )
    parser.add_argument("--file", default=None, help="Đường dẫn tệp .txt/.docx/.pdf cần test.")
    parser.add_argument("--asap-set", type=int, default=1, help="Mã bộ đề ASAP (1–8, mặc định: 1).")
    parser.add_argument("--prompt", default=None, help="Đề bài tự do (ghi đè --asap-set).")
    parser.add_argument(
        "--mode",
        default="both",
        choices=("both", "offline", "online"),
        help="Chế độ sinh nhận xét cần kiểm thử.",
    )
    parser.add_argument("--gemini-model", default=None, help="Tên mô hình Gemini (mặc định: gemini-3.5-flash-lite).")
    parser.add_argument("--timeout", type=float, default=15.0, help="Timeout gọi Gemini tính bằng giây.")
    parser.add_argument(
        "--tiny-model",
        action="store_true",
        help="Chủ động dựng mô hình DeBERTa-v3 ONNX mini tạm để kiểm thử luồng.",
    )
    parser.add_argument(
        "--mock-online",
        action="store_true",
        help="Mô phỏng phản hồi JSON từ Gemini khi máy chưa có GEMINI_API_KEY / offline.",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Đường dẫn CSV lưu thử (mặc định dùng tệp tạm, không đụng ketqua_chamdiem.csv).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_pipeline(parse_args()))
