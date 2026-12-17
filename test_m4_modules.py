"""
test_m4_modules.py — Bộ kiểm thử đơn vị & tích hợp cho toàn bộ Milestone M4 (T4.1 – T4.7).

Bao phủ:
1. `TestFileParser` (`T4.1`–`T4.2`):
   - Đọc `.txt` (UTF-8, UTF-8-BOM, UTF-16, cp1252), `.docx` (đoạn văn + bảng + ô gộp), `.pdf` (nhiều trang).
   - Xác nhận GIỮ NGUYÊN lỗi chính tả, stopwords, chữ hoa/thường và dấu câu gốc.
   - `compute_text_stats()` (viết tắt, số thập phân, URL, contraction, chuỗi rỗng) & `check_essay_warnings()`.
   - Toàn bộ ca ngoại lệ `FileParseError`: thiếu file, thư mục, sai đuôi, 0 byte, chỉ khoảng trắng/dấu câu,
     `.txt` nhị phân, vượt giới hạn dung lượng, `.docx`/`.pdf` hỏng, PDF ảnh quét (< 20 ký tự), PDF mật khẩu.
2. `TestEssayScorer` (`T4.3`):
   - `ModelNotLoadedError` trước `load()`, `FileNotFoundError` khi thiếu trọng số, `ValueError` đầu vào sai.
   - Nạp & đối chiếu `ONNX-CPU` (INT8 & FP32) vs `PyTorch-CPU` vs `CUDA` (nếu có GPU).
   - Thứ tự ưu tiên `auto`: `CUDA` -> `ONNX-CPU` -> `PyTorch-CPU`.
   - **Sliding Window + Mean Pooling** cho bài > `max_length` (khớp `predict_single_sliding_window` của M3
     và bất biến theo `chunk_batch_size`).
   - **Zero-PyTorch subprocess check**: xác nhận `ONNX-CPU` chạy không import `torch` vào `sys.modules`.
   - Quy đổi thang điểm gốc ASAP cho đủ 8 bộ đề (`1..8`) và đề tự do (`None`).
3. `TestFeedbackEngine` (`T4.4`–`T4.5`):
   - Local Fallback cho đủ 4 khung điểm (`0–4.0`, `4.1–6.5`, `6.6–8.0`, `8.1–10.0`) kèm thống kê văn bản.
   - Đọc `GEMINI_API_KEY` từ `.env`, từ chối khóa mẫu, `reload_config()`.
   - Mock Gemini thành công (kiểm tra `timeout=15000` ms, `temperature=0.2`, `response_schema`,
     Score-grounded prompt chứa đủ 4 điểm, làm sạch fenced JSON, lọc `criterion` sai).
   - Mock Gemini lỗi (`TimeoutError`, HTTP 429, HTTP 401/403, `ConnectionError`, JSON rỗng/hỏng/thiếu trường)
     -> tự động chuyển về `Local Fallback` với cảnh báo tiếng Việt rõ ràng.
   - Round-trip `to_detail_json()` / `from_detail_json()`.
4. `TestDatabase` (`T4.6`):
   - `create_database()`, `save_result()`, `load_all_results()`, `update_feedback()`, `delete_result()`,
     `export_clean_csv()` (14 cột UTF-8-SIG + `QUOTE_ALL`).
   - Bảo toàn dấu phẩy, ngoặc kép, tiếng Việt có dấu, xuống dòng `\n\n` trong bài luận & JSON.
   - Bắt `PermissionError` thân thiện (không để sót tệp `.tmp`).
   - Ghi đồng thời từ 8 luồng (thread-safety, không trùng `Ma_Bai`).
5. `TestCliPipeline` (`T4.7`):
   - Chạy `test_pipeline.py --tiny-model --mock-online` kết thúc với mã thoát 0.

Cách chạy:
    python -m unittest test_m4_modules.py -v
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from db import (
    CSV_COLUMNS,
    EXPORT_CLEAN_COLUMNS,
    build_record,
    create_database,
    delete_result,
    export_clean_csv,
    load_all_results,
    save_result,
    update_feedback,
)
from feedback import (
    FeedbackEngine,
    FeedbackResult,
    SOURCE_FALLBACK,
    SOURCE_GEMINI,
    SuggestionItem,
)
from file_parser import (
    FileParseError,
    check_essay_warnings,
    compute_text_stats,
    extract_text_from_file,
)
from scorer import ASAP_SCORE_RANGES, EssayScorer, ModelNotLoadedError, ScoreResult

PROJECT_ROOT = Path(__file__).resolve().parent


def _load_py_module(name: str, rel_path: str):
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_score(
    overall: float = 7.4,
    grammar: float = 6.8,
    vocabulary: float = 7.2,
    coherence: float = 8.1,
    asap_raw: int | None = 9,
    asap_scale: str | None = "2 - 12",
) -> ScoreResult:
    return ScoreResult(
        overall=overall,
        grammar=grammar,
        vocabulary=vocabulary,
        coherence=coherence,
        asap_raw_score=asap_raw,
        asap_scale=asap_scale,
        inference_time_ms=42,
        device_used="ONNX-CPU",
    )


class TestFileParser(unittest.TestCase):
    """Kiểm thử T4.1 & T4.2 — Trích xuất văn bản đa định dạng & bắt ngoại lệ."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_txt_encodings_and_preserve_errors(self) -> None:
        sample = "He go to skool yesterday, and I don't think it's THE best idea!\n\nShe say hello."
        for fname, enc in (
            ("utf8.txt", "utf-8"),
            ("utf8_bom.txt", "utf-8-sig"),
            ("utf16.txt", "utf-16"),
        ):
            p = self.tmp / fname
            p.write_text(sample, encoding=enc)
            parsed = extract_text_from_file(p)
            self.assertEqual(parsed.filename, fname)
            self.assertEqual(parsed.source_format, "txt")
            # Giữ nguyên lỗi chính tả, stopwords và chữ hoa
            self.assertIn("skool", parsed.text)
            self.assertIn("THE", parsed.text)
            self.assertIn("don't", parsed.text)
            self.assertEqual(parsed.word_count, 16)
            self.assertEqual(parsed.sentence_count, 2)

        # Kiểm tra mã hóa cp1252 (dấu nháy cong Windows)
        cp_path = self.tmp / "cp1252.txt"
        cp_path.write_bytes("Students\x92 essays improve with practice.".encode("latin-1"))
        parsed_cp = extract_text_from_file(cp_path)
        self.assertIn("Students\u2019", parsed_cp.text)

    def test_docx_paragraphs_and_merged_table_cells(self) -> None:
        from docx import Document

        doc_path = self.tmp / "essay.docx"
        doc = Document()
        doc.add_paragraph("First paragraph discusses computers in education.")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Merged header note."
        table.cell(0, 0).merge(table.cell(0, 1))
        table.cell(1, 0).text = "Point A."
        table.cell(1, 1).text = "Point B."
        doc.add_paragraph("Final paragraph concludes clearly.")
        doc.save(str(doc_path))

        parsed = extract_text_from_file(doc_path)
        self.assertEqual(parsed.source_format, "docx")
        self.assertIn("First paragraph", parsed.text)
        self.assertEqual(parsed.text.count("Merged header note."), 1)
        self.assertIn("Point A. Point B.", parsed.text)
        self.assertIn("Final paragraph", parsed.text)

    def test_pdf_multipage_extraction(self) -> None:
        import pymupdf

        pdf_path = self.tmp / "essay.pdf"
        doc = pymupdf.open()
        page1 = doc.new_page()
        page1.insert_text((72, 72), "Technology helps students learn faster and explore new knowledge.")
        page2 = doc.new_page()
        page2.insert_text((72, 72), "However, teachers must guide learners to think critically.")
        doc.save(str(pdf_path))
        doc.close()

        parsed = extract_text_from_file(pdf_path)
        self.assertEqual(parsed.source_format, "pdf")
        self.assertIn("Technology helps students", parsed.text)
        self.assertIn("think critically", parsed.text)
        self.assertGreaterEqual(parsed.word_count, 16)
        self.assertEqual(parsed.sentence_count, 2)

    def test_compute_text_stats_and_warnings(self) -> None:
        empty = compute_text_stats("   \n\t  ")
        self.assertEqual(empty["word_count"], 0)
        self.assertEqual(empty["sentence_count"], 0)
        self.assertEqual(empty["type_token_ratio"], 0.0)

        text = "Mr. Smith spent 3.5 hours at https://example.com reading essays. I can't agree more!"
        stats = compute_text_stats(text)
        self.assertEqual(stats["sentence_count"], 2)
        self.assertGreater(stats["word_count"], 10)
        self.assertTrue(0.0 < float(stats["type_token_ratio"]) <= 1.0)

        short_warns = check_essay_warnings("This essay is very short.")
        self.assertTrue(any("< 30 từ" in w for w in short_warns))

        vi_text = (
            "Đây là một đoạn văn bản hoàn toàn bằng tiếng Việt có dấu rất đầy đủ "
            "để kiểm tra cảnh báo ngôn ngữ của hệ thống chấm điểm bài luận tiếng Anh "
            "khi học sinh nộp nhầm tệp bài làm môn ngữ văn thay vì tiếng Anh."
        )
        vi_warns = check_essay_warnings(vi_text)
        self.assertTrue(any("không phải tiếng Anh" in w for w in vi_warns))

        en_text = (
            "Computers play a transformative role in modern classrooms by giving students "
            "instant access to digital libraries, interactive simulations, and global peers. "
            "Writing a strong résumé at a quiet café without naïve shortcuts fosters stronger skills."
        )
        self.assertEqual(check_essay_warnings(en_text), [])

    def test_error_cases(self) -> None:
        import pymupdf

        # Không tồn tại & là thư mục
        with self.assertRaises(FileParseError):
            extract_text_from_file(self.tmp / "missing.txt")
        with self.assertRaises(FileParseError):
            extract_text_from_file(self.tmp)

        # Sai định dạng
        bad_ext = self.tmp / "essay.jpg"
        bad_ext.write_bytes(b"fake image")
        with self.assertRaises(FileParseError):
            extract_text_from_file(bad_ext)

        # Tệp rỗng 0 byte, chỉ khoảng trắng, chỉ dấu câu, nhị phân
        zero = self.tmp / "empty.txt"
        zero.write_bytes(b"")
        with self.assertRaises(FileParseError):
            extract_text_from_file(zero)

        ws = self.tmp / "spaces.txt"
        ws.write_text("   \n\n  \t ", encoding="utf-8")
        with self.assertRaises(FileParseError):
            extract_text_from_file(ws)

        punct = self.tmp / "punct.txt"
        punct.write_text("... !!! ---", encoding="utf-8")
        with self.assertRaises(FileParseError):
            extract_text_from_file(punct)

        binary = self.tmp / "bin.txt"
        binary.write_bytes(b"abc\x00\x01\x02def")
        with self.assertRaises(FileParseError):
            extract_text_from_file(binary)

        # Vượt dung lượng (dùng max_size_mb nhỏ để test nhanh)
        big = self.tmp / "big.txt"
        big.write_text("word " * 500, encoding="utf-8")  # ~2500 bytes
        with self.assertRaises(FileParseError) as ctx:
            extract_text_from_file(big, max_size_mb=0.001)  # ~1048 bytes
        self.assertIn("quá lớn", str(ctx.exception))

        # .docx và .pdf hỏng
        bad_docx = self.tmp / "corrupt.docx"
        bad_docx.write_bytes(b"not a valid zip archive")
        with self.assertRaises(FileParseError):
            extract_text_from_file(bad_docx)

        bad_pdf = self.tmp / "corrupt.pdf"
        bad_pdf.write_bytes(b"%PDF-1.7 broken content")
        with self.assertRaises(FileParseError):
            extract_text_from_file(bad_pdf)

        # PDF ảnh quét (trang trống / < 20 ký tự)
        scan_pdf = self.tmp / "scanned.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hi")  # 2 ký tự < 20
        doc.save(str(scan_pdf))
        doc.close()
        with self.assertRaises(FileParseError) as ctx_scan:
            extract_text_from_file(scan_pdf)
        self.assertIn("ảnh quét", str(ctx_scan.exception))

        # PDF đặt mật khẩu
        enc_pdf = self.tmp / "locked.pdf"
        doc = pymupdf.open()
        p = doc.new_page()
        p.insert_text((72, 72), "Secret essay text with more than twenty characters.")
        doc.save(str(enc_pdf), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="1234", owner_pw="5678")
        doc.close()
        with self.assertRaises(FileParseError) as ctx_enc:
            extract_text_from_file(enc_pdf)
        self.assertIn("mật khẩu", str(ctx_enc.exception))


class TestEssayScorer(unittest.TestCase):
    """Kiểm thử T4.3 — EssayScorer (ONNX-CPU, PyTorch-CPU, CUDA, Sliding Window, Zero-PyTorch)."""

    @classmethod
    def setUpClass(cls) -> None:
        local_tok_dir = PROJECT_ROOT / "models" / "hf_pretrained" / "bert-base-uncased"
        if not local_tok_dir.is_dir():
            raise unittest.SkipTest("Thiếu tokenizer cục bộ tại models/hf_pretrained/bert-base-uncased")

        import torch
        from transformers import AutoTokenizer, DebertaV2Config, DebertaV2Model

        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmpdir.name)
        cls.train_mod = _load_py_module("_m4_train_deberta", "training/03_train_deberta_v3.py")
        cls.export_mod = _load_py_module("_m4_export_onnx", "training/export_onnx.py")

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
        torch.manual_seed(123)
        enc = DebertaV2Model(cfg)
        model = cls.train_mod.DebertaV3MultiTaskRegressor(encoder=enc, head_hidden_dim=32, dropout=0.1)

        cls.pt_dir = cls.tmp / "bundle_pt"
        cls.onnx_dir = cls.tmp / "bundle_onnx"
        cls.train_mod.save_model_bundle(model, tok, cls.pt_dir, metadata={"max_length": 128})
        cls.export_mod.export_and_quantize(cls.pt_dir, cls.onnx_dir, opset=17, keep_fp32=True)

        # Thư mục chỉ chứa ONNX FP32 + head_weights.npz để đối chiếu chính xác < 1e-4 với PyTorch
        cls.onnx_fp32_dir = cls.tmp / "bundle_onnx_fp32"
        shutil.copytree(cls.onnx_dir, cls.onnx_fp32_dir)
        (cls.onnx_fp32_dir / "model_quantized.onnx").unlink()
        cfg_fp32 = json.loads((cls.onnx_fp32_dir / "aes_head_config.json").read_text(encoding="utf-8"))
        cfg_fp32["onnx_model_file"] = "model.onnx"
        (cls.onnx_fp32_dir / "aes_head_config.json").write_text(json.dumps(cfg_fp32), encoding="utf-8")

        # Thư mục chứa cả PyTorch lẫn ONNX để kiểm tra thứ tự ưu tiên auto
        cls.hybrid_dir = cls.tmp / "bundle_hybrid"
        shutil.copytree(cls.pt_dir, cls.hybrid_dir)
        shutil.copy2(cls.onnx_dir / "model_quantized.onnx", cls.hybrid_dir / "model_quantized.onnx")
        shutil.copy2(cls.onnx_dir / "head_weights.npz", cls.hybrid_dir / "head_weights.npz")

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmpdir"):
            cls._tmpdir.cleanup()

    def test_guards_and_errors(self) -> None:
        scorer = EssayScorer(model_dir=self.onnx_dir)
        with self.assertRaises(ModelNotLoadedError):
            scorer.predict("Hello world essay.")

        with self.assertRaises(FileNotFoundError):
            EssayScorer(model_dir=self.tmp / "does_not_exist").load()

        empty_dir = self.tmp / "empty_model_dir"
        empty_dir.mkdir()
        with self.assertRaises(FileNotFoundError):
            EssayScorer(model_dir=empty_dir).load()

        with self.assertRaises(ValueError):
            EssayScorer(model_dir=self.onnx_dir, prefer_device="tpu")

        scorer.load()
        try:
            with self.assertRaises(ValueError):
                scorer.predict("   ")
            with self.assertRaises(ValueError):
                scorer.predict("Valid essay text.", asap_set_id=99)
        finally:
            scorer.unload()

    def test_backends_priority_and_numeric_parity(self) -> None:
        import torch

        prompt = "Explain how computers help students learn."
        essay = (
            "Computers allow students to discover information rapidly, write clearer drafts, "
            "and collaborate with classmates regardless of physical distance."
        )

        # 1. ONNX-only dir -> auto chọn ONNX-CPU
        sc_onnx = EssayScorer(model_dir=self.onnx_dir)
        sc_onnx.load()
        try:
            self.assertEqual(sc_onnx.device_used, "ONNX-CPU")
            r1 = sc_onnx.predict(essay, prompt_text=prompt, asap_set_id=1)
            r2 = sc_onnx.predict(essay, prompt_text=prompt, asap_set_id=1)
            self.assertEqual((r1.overall, r1.grammar, r1.vocabulary, r1.coherence),
                             (r2.overall, r2.grammar, r2.vocabulary, r2.coherence))
            for val in (r1.overall, r1.grammar, r1.vocabulary, r1.coherence):
                self.assertTrue(0.0 <= val <= 10.0)
            self.assertEqual(r1.asap_scale, "2 - 12")
            self.assertTrue(2 <= int(r1.asap_raw_score) <= 12)  # type: ignore[arg-type]
        finally:
            sc_onnx.unload()

        # 2. So khớp FP32 ONNX với PyTorch-CPU (< 1e-4)
        sc_fp32 = EssayScorer(model_dir=self.onnx_fp32_dir, prefer_device="onnx")
        sc_pt = EssayScorer(model_dir=self.pt_dir, prefer_device="cpu")
        sc_fp32.load()
        sc_pt.load()
        try:
            ids, mask, tti = sc_pt._encode_inputs(prompt, essay)
            raw_pt = sc_pt._infer_pytorch(ids, mask, tti)
            ids_o, mask_o, _ = sc_fp32._encode_inputs(prompt, essay)
            raw_ox = sc_fp32._infer_onnx(ids_o, mask_o)
            self.assertLess(float(np.max(np.abs(raw_pt - raw_ox))), 1e-4)

            if torch.cuda.is_available():
                sc_cuda = EssayScorer(model_dir=self.pt_dir, prefer_device="cuda")
                sc_cuda.load()
                try:
                    self.assertEqual(sc_cuda.device_used, "CUDA")
                    raw_cu = sc_cuda._infer_pytorch(ids, mask, tti)
                    self.assertLess(float(np.max(np.abs(raw_pt - raw_cu))), 1e-4)
                finally:
                    sc_cuda.unload()
        finally:
            sc_fp32.unload()
            sc_pt.unload()

        # 3. Ưu tiên auto trên thư mục hybrid (có cả PyTorch + ONNX)
        sc_hyb = EssayScorer(model_dir=self.hybrid_dir, prefer_device="auto")
        sc_hyb.load()
        try:
            expected = "CUDA" if torch.cuda.is_available() else "ONNX-CPU"
            self.assertEqual(sc_hyb.device_used, expected)
        finally:
            sc_hyb.unload()

        # Giả lập máy không có CUDA -> auto ưu tiên ONNX-CPU thay vì PyTorch-CPU
        with patch.object(EssayScorer, "_is_cuda_available", return_value=False):
            sc_hyb_nocuda = EssayScorer(model_dir=self.hybrid_dir, prefer_device="auto")
            sc_hyb_nocuda.load()
            try:
                self.assertEqual(sc_hyb_nocuda.device_used, "ONNX-CPU")
            finally:
                sc_hyb_nocuda.unload()

    def test_sliding_window_and_asap_scales(self) -> None:
        import torch

        prompt = "Discuss patience in daily life."
        long_essay = " ".join(
            f"Sentence {i} explains why practicing patience brings calmer decisions and better outcomes."
            for i in range(45)
        )  # >> 128 tokens

        sc_fp32 = EssayScorer(model_dir=self.onnx_fp32_dir, prefer_device="onnx", chunk_batch_size=2)
        sc_pt = EssayScorer(model_dir=self.pt_dir, prefer_device="cpu", chunk_batch_size=16)
        sc_fp32.load()
        sc_pt.load()
        try:
            res_fp32 = sc_fp32.predict(long_essay, prompt_text=prompt, asap_set_id=8)
            res_pt = sc_pt.predict(long_essay, prompt_text=prompt, asap_set_id=8)
            self.assertGreater(sc_fp32.last_num_windows, 2)
            self.assertEqual(sc_fp32.last_num_windows, sc_pt.last_num_windows)

            # Đối chiếu raw norm score với hàm `predict_single_sliding_window` của M3
            ids, mask, _ = sc_fp32._encode_inputs(prompt, long_essay)
            raw_ox = sc_fp32._infer_onnx(ids, mask)
            raw_pt = sc_pt._infer_pytorch(ids, mask, None)
            self.assertLess(float(np.max(np.abs(raw_ox - raw_pt))), 1e-4)

            ref_model, ref_tok, _ = self.train_mod.load_model_bundle(self.pt_dir, device="cpu")
            raw_m3 = self.train_mod.predict_single_sliding_window(
                ref_model, ref_tok, prompt, long_essay, torch.device("cpu"),
                max_length=sc_pt.max_length, window=sc_pt.window_size, stride=sc_pt.stride,
            )
            self.assertLess(float(np.max(np.abs(raw_pt - raw_m3))), 1e-4)

            self.assertEqual(res_fp32.asap_scale, "0 - 60")
            self.assertEqual(res_pt.asap_scale, "0 - 60")

            # Kiểm tra đủ 8 thang điểm ASAP và đề tự do
            for sid, (rmin, rmax) in ASAP_SCORE_RANGES.items():
                r = sc_fp32.predict("Short valid essay about technology.", asap_set_id=sid)
                self.assertEqual(r.asap_scale, f"{rmin} - {rmax}")
                self.assertTrue(rmin <= int(r.asap_raw_score) <= rmax)  # type: ignore[arg-type]
                self.assertTrue(r.format_asap_score().endswith(f"/{rmax}"))

            r_free = sc_fp32.predict("Short valid essay about technology.", prompt_text="   ", asap_set_id=None)
            self.assertIsNone(r_free.asap_raw_score)
            self.assertIsNone(r_free.asap_scale)
            self.assertEqual(r_free.format_asap_score(), "-")

            # Kiểm tra fallback khi thiếu head_weights.npz
            sc_fp32._head_weights = None
            raw_no_head = sc_fp32._infer_onnx(ids, mask)
            self.assertEqual(raw_no_head.shape, (4,))
        finally:
            sc_fp32.unload()
            sc_pt.unload()

    def test_onnx_mode_works_without_torch(self) -> None:
        # 1) Đảm bảo bản thân `import scorer` không kéo theo `torch`
        # 2) Giả lập máy không cài PyTorch (`sys.modules['torch'] = None`) -> ONNX-CPU + Sliding Window vẫn chạy 100%
        code = (
            "import sys; "
            "import scorer; "
            "assert 'torch' not in sys.modules, 'import scorer không được nạp torch!'; "
            "sys.modules['torch'] = None; "
            f"sc = scorer.EssayScorer(r'{self.onnx_dir}'); "
            "sc.load(); "
            "r_short = sc.predict('Computers help students learn effectively.', asap_set_id=1); "
            "r_long = sc.predict('Hello world ' * 180, asap_set_id=8); "
            "assert sc.device_used == 'ONNX-CPU'; "
            "assert sc.last_num_windows > 1; "
            "print('OK', r_short.device_used, sc.last_num_windows)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        self.assertIn("OK ONNX-CPU", proc.stdout)


class TestFeedbackEngine(unittest.TestCase):
    """Kiểm thử T4.4 & T4.5 — Gemini Score-grounded Feedback & Local Fallback."""

    def test_local_fallback_all_four_bands(self) -> None:
        engine = FeedbackEngine(api_key="")
        essay = (
            "Computers help students learn many useful subjects every single day in school. "
            "They make reading and searching very simple and save plenty of precious time. "
            "However, learners should also spend hours outside playing sports and meeting good friends."
        )
        bands = [
            (_make_score(3.2, 3.0, 3.5, 3.1), "Cần cải thiện nhiều"),
            (_make_score(5.8, 5.5, 6.0, 5.9), "Trung bình – Khá"),
            (_make_score(7.5, 7.0, 7.8, 7.6), "Khá – Tốt"),
            (_make_score(9.1, 9.0, 9.4, 8.9), "Tốt – Xuất sắc"),
        ]
        for sc, label in bands:
            fb = engine.generate("Topic", essay, sc, use_gemini=False)
            self.assertEqual(fb.source, SOURCE_FALLBACK)
            self.assertEqual(fb.suggestions, [])
            self.assertIn(label, fb.summary)
            self.assertIn("TTR", fb.summary)
            self.assertIsNone(fb.warning)

        # Kiểm tra ghi chú bổ sung: 1 đoạn dài + câu rất ngắn + lặp từ
        rep_essay = " ".join(["I like cats."] * 45)
        fb_rep = engine.generate_fallback(rep_essay, _make_score(5.0, 4.5, 4.2, 4.8))
        self.assertIn("TTR", fb_rep.vocabulary_comment)
        self.assertIn("1 đoạn duy nhất", fb_rep.coherence_comment)

    def test_env_loading_and_placeholder_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                engine = FeedbackEngine(env_path=env_file)
                self.assertFalse(engine.has_api_key())
                fb = engine.generate("Prompt", "Valid English essay " * 20, _make_score(), use_gemini=True)
                self.assertEqual(fb.source, SOURCE_FALLBACK)
                self.assertIn("GEMINI_API_KEY", fb.warning or "")

                env_file.write_text("GEMINI_API_KEY=AIzaSyTestFakeKey123456\n", encoding="utf-8")
                engine.reload_config()
                self.assertTrue(engine.has_api_key())

    def test_gemini_success_schema_timeout_and_sanitization(self) -> None:
        captured: dict = {}

        def _fake_generate_content(**kwargs):
            captured.update(kwargs)
            body = {
                "summary": "Bài viết khá tốt và bám sát đề.",
                "grammar_comment": "Còn 1 lỗi chia động từ.",
                "vocabulary_comment": "Từ vựng rõ ràng.",
                "coherence_comment": "Bố cục hợp lý.",
                "suggestions": [
                    {
                        "criterion": "grammar",
                        "original_text": "He go",
                        "suggested_text": "He goes",
                        "explanation": "Chia ngôi thứ ba số ít.",
                    },
                    {
                        "criterion": "invalid_cat",
                        "original_text": "foo",
                        "suggested_text": "bar",
                        "explanation": "Nên bị lọc bỏ.",
                    },
                ],
            }
            return SimpleNamespace(text=f"```json\n{json.dumps(body, ensure_ascii=False)}\n```")

        fake_client_kwargs: dict = {}

        def _fake_client(**kwargs):
            fake_client_kwargs.update(kwargs)
            return SimpleNamespace(models=SimpleNamespace(generate_content=_fake_generate_content))

        engine = FeedbackEngine(api_key="AIzaSyFakeKey987654321", timeout_seconds=15.0)
        sc = _make_score(7.4, 6.8, 7.2, 8.1)
        with patch("google.genai.Client", side_effect=_fake_client):
            fb = engine.generate("Write about school.", "He go to school every day.", sc, use_gemini=True)

        self.assertEqual(fb.source, SOURCE_GEMINI)
        self.assertEqual(len(fb.suggestions), 1)
        self.assertEqual(fb.suggestions[0].criterion, "grammar")
        # Bài < 30 từ vẫn có cảnh báo mềm
        self.assertIn("< 30 từ", fb.warning or "")
        # Kiểm tra cấu hình timeout = 15000 ms, temperature = 0.2, JSON schema & Score-grounded prompt
        self.assertEqual(fake_client_kwargs["http_options"].timeout, 15000)
        self.assertAlmostEqual(captured["config"].temperature, 0.2)
        self.assertEqual(captured["config"].response_mime_type, "application/json")
        self.assertIsNotNone(captured["config"].response_schema)
        self.assertIn("7.4/10", captured["contents"])
        self.assertIn("6.8/10", captured["contents"])
        self.assertIn("7.2/10", captured["contents"])
        self.assertIn("8.1/10", captured["contents"])

    def test_gemini_error_cases_fallback(self) -> None:
        engine = FeedbackEngine(api_key="AIzaSyFakeKey987654321")
        essay = "This is a solid English essay written with enough words to avoid short warning. " * 4

        class _ApiErr(Exception):
            def __init__(self, code: int, msg: str) -> None:
                super().__init__(msg)
                self.code = code

        cases: list[tuple[object, str]] = [
            (TimeoutError("Read timed out"), "15 giây"),
            (_ApiErr(429, "RESOURCE_EXHAUSTED"), "429"),
            (_ApiErr(403, "API_KEY_INVALID"), "không hợp lệ"),
            (ConnectionError("getaddrinfo failed"), "Internet"),
            (SimpleNamespace(text=""), "JSON"),
            (SimpleNamespace(text="{not valid json"), "JSON"),
            (SimpleNamespace(text='{"summary": "only summary"}'), "JSON"),
        ]
        for outcome, expected_token in cases:
            if isinstance(outcome, Exception):
                fn = lambda _exc=outcome, **_: (_ for _ in ()).throw(_exc)  # noqa: E731
            else:
                fn = lambda _res=outcome, **_: _res  # noqa: E731
            fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=fn))
            with patch.object(engine, "_get_client", return_value=fake_client):
                fb = engine.generate("Topic", essay, _make_score(), use_gemini=True)
            self.assertEqual(fb.source, SOURCE_FALLBACK)
            self.assertIn(expected_token, fb.warning or "", msg=f"Sai cảnh báo cho case {outcome!r}")

    def test_feedback_detail_json_roundtrip(self) -> None:
        fb = FeedbackResult(
            source=SOURCE_GEMINI,
            summary="Tổng quan có dấu, \"ngoặc kép\".",
            grammar_comment="Ngữ pháp tốt.",
            vocabulary_comment="Từ vựng ổn.",
            coherence_comment="Mạch lạc.\nDòng 2.",
            suggestions=[SuggestionItem("vocabulary", "very good", "excellent", "Tự nhiên hơn.")],
            warning="Lưu ý nhỏ.",
        )
        raw = fb.to_detail_json()
        restored = FeedbackResult.from_detail_json(raw, source=fb.source, summary=fb.summary)
        self.assertEqual(restored, fb)

        corrupt = FeedbackResult.from_detail_json("{broken", source=SOURCE_FALLBACK, summary="OK")
        self.assertEqual(corrupt.summary, "OK")
        self.assertIsNotNone(corrupt.warning)


class TestDatabase(unittest.TestCase):
    """Kiểm thử T4.6 — Lưu trữ CSV 16 cột, xuất báo cáo 14 cột, PermissionError & đa luồng."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.csv_path = self.tmp / "ketqua_chamdiem.csv"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_crud_special_chars_and_export_clean_csv(self) -> None:
        create_database(self.csv_path)
        self.assertTrue(self.csv_path.read_bytes().startswith(b"\xef\xbb\xbf"))
        create_database(self.csv_path)  # idempotent

        df_empty = load_all_results(self.csv_path)
        self.assertEqual(list(df_empty.columns), CSV_COLUMNS)
        self.assertEqual(len(df_empty), 0)

        fb1 = FeedbackResult(
            source=SOURCE_FALLBACK,
            summary='Tốt, có "nhấn mạnh", rõ ràng.',
            grammar_comment="Ổn định.",
            vocabulary_comment="Khá phong phú.",
            coherence_comment="Mạch lạc.",
            suggestions=[],
        )
        tricky_essay = 'Line 1 with comma, and "quotes".\n\nLine 2 with tiếng Việt: Nguyễn Văn A.'
        rec1 = build_record(
            ten_bai_hoac_file="Nguyễn Văn A.docx",
            dinh_dang="docx",
            de_bai="ASAP_1",
            so_tu=145,
            scores=_make_score(8.2, 8.0, 8.1, 8.5, asap_raw=10, asap_scale="2 - 12"),
            feedback=fb1,
            noi_dung_bai_luan=tricky_essay,
            thoi_gian="2026-12-17 10:00:00",
        )
        id1 = save_result(rec1, self.csv_path)
        self.assertRegex(id1, r"^AES_\d{8}_\d{6}_\d{3}$")

        rec2 = build_record(
            ten_bai_hoac_file="Trần Thị B.pdf",
            dinh_dang="pdf",
            de_bai="Tu_Do",
            so_tu=210,
            scores=_make_score(6.5, 6.2, 6.4, 6.9, asap_raw=None, asap_scale=None),
            feedback=fb1,
            noi_dung_bai_luan="Second essay body.",
            ma_lo="Lo_01",
            thoi_gian="2026-12-17 10:05:00",
        )
        id2 = save_result(rec2, self.csv_path)

        df = load_all_results(self.csv_path)
        self.assertEqual(len(df), 2)
        # Mới nhất lên trên
        self.assertEqual(list(df["Ma_Bai"]), [id2, id1])
        self.assertEqual(str(df.loc[df["Ma_Bai"] == id1, "Noi_Dung_Bai_Luan"].iloc[0]), tricky_essay)
        self.assertEqual(str(df.loc[df["Ma_Bai"] == id1, "Diem_ASAP_Goc"].iloc[0]), "10/12")
        self.assertEqual(str(df.loc[df["Ma_Bai"] == id2, "Diem_ASAP_Goc"].iloc[0]), "-")
        self.assertTrue(pd.api.types.is_integer_dtype(df["So_Tu"]))
        self.assertTrue(pd.api.types.is_float_dtype(df["Tong_Diem"]))

        # Cập nhật feedback cho id1 -> chuyển sang Gemini AI
        fb_new = FeedbackResult(
            source=SOURCE_GEMINI,
            summary="Đã cập nhật từ Gemini AI.",
            grammar_comment="Chi tiết ngữ pháp mới.",
            vocabulary_comment="Chi tiết từ vựng mới.",
            coherence_comment="Chi tiết mạch lạc mới.",
            suggestions=[SuggestionItem("grammar", "Line 1", "Sentence 1", "Thử nghiệm.")],
        )
        update_feedback(id1, fb_new, self.csv_path)
        df_after = load_all_results(self.csv_path)
        r1 = df_after.loc[df_after["Ma_Bai"] == id1].iloc[0]
        self.assertEqual(r1["Nguon_Nhan_Xet"], SOURCE_GEMINI)
        self.assertEqual(r1["Nhan_Xet_Tong_Quan"], "Đã cập nhật từ Gemini AI.")
        self.assertEqual(r1["Noi_Dung_Bai_Luan"], tricky_essay)
        restored = FeedbackResult.from_detail_json(r1["Chi_Tiet_JSON"], r1["Nguon_Nhan_Xet"], r1["Nhan_Xet_Tong_Quan"])
        self.assertEqual(len(restored.suggestions), 1)

        # Xuất báo cáo 14 cột sạch chuẩn UTF-8-SIG + QUOTE_ALL
        export_path = self.tmp / "report.csv"
        export_clean_csv(df_after, export_path)
        raw_bytes = export_path.read_bytes()
        self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
        lines = raw_bytes.decode("utf-8-sig").splitlines()
        self.assertTrue(lines[0].startswith('"Ma_Bai",'))
        with open(export_path, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, EXPORT_CLEAN_COLUMNS)
            exported_rows = list(reader)
        self.assertEqual(len(exported_rows), 2)
        self.assertNotIn("Chi_Tiet_JSON", exported_rows[0])
        self.assertNotIn("Noi_Dung_Bai_Luan", exported_rows[0])

        # Xóa id2 & kiểm tra KeyError khi mã không tồn tại
        delete_result(id2, self.csv_path)
        self.assertEqual(len(load_all_results(self.csv_path)), 1)
        with self.assertRaises(KeyError):
            delete_result("AES_KHONG_TON_TAI", self.csv_path)
        with self.assertRaises(KeyError):
            update_feedback("AES_KHONG_TON_TAI", fb_new, self.csv_path)

    def test_permission_error_and_no_temp_leak(self) -> None:
        create_database(self.csv_path)
        fb = FeedbackResult(SOURCE_FALLBACK, "OK", "G", "V", "C")
        ma = save_result(
            build_record("a.txt", "txt", "Tu_Do", 10, _make_score(), fb, "text"),
            self.csv_path,
        )

        # Giả lập Excel khóa file khi update / delete / export / save
        with patch("db.os.replace", side_effect=PermissionError("locked by Excel")):
            with self.assertRaises(PermissionError) as ctx_u:
                update_feedback(ma, fb, self.csv_path)
            self.assertIn("Excel", str(ctx_u.exception))

            with self.assertRaises(PermissionError) as ctx_d:
                delete_result(ma, self.csv_path)
            self.assertIn("Excel", str(ctx_d.exception))

            with self.assertRaises(PermissionError) as ctx_e:
                export_clean_csv(load_all_results(self.csv_path), self.tmp / "out.csv")
            self.assertIn("Excel", str(ctx_e.exception))

        # Không để sót file .tmp
        leftover_tmps = list(self.tmp.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

        real_open = open

        def _deny_append(file, mode="r", *args, **kwargs):
            if "a" in mode and Path(file) == self.csv_path:
                raise PermissionError("locked")
            return real_open(file, mode, *args, **kwargs)

        with patch("builtins.open", side_effect=_deny_append):
            with self.assertRaises(PermissionError) as ctx_s:
                save_result(build_record("b.txt", "txt", "Tu_Do", 10, _make_score(), fb, "t"), self.csv_path)
            self.assertIn("Excel", str(ctx_s.exception))

    def test_concurrent_saves_thread_safety(self) -> None:
        fb = FeedbackResult(SOURCE_FALLBACK, "OK", "G", "V", "C")
        ids: list[str] = []
        ids_lock = threading.Lock()
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                for k in range(3):
                    rec = build_record(f"student_{idx}_{k}.txt", "txt", "ASAP_2", 50, _make_score(), fb, f"Essay {idx}-{k}")
                    ma = save_result(rec, self.csv_path)
                    with ids_lock:
                        ids.append(ma)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(ids), 24)
        self.assertEqual(len(set(ids)), 24)
        df = load_all_results(self.csv_path)
        self.assertEqual(len(df), 24)


class TestCliPipeline(unittest.TestCase):
    """Kiểm thử T4.7 — Chạy thực tế script CLI `test_pipeline.py`."""

    def test_cli_offline_and_mock_online(self) -> None:
        proc = subprocess.run(
            [sys.executable, "test_pipeline.py", "--tiny-model", "--mock-online", "--mode", "both"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("HOÀN TẤT", proc.stdout)
        self.assertIn("Local Fallback", proc.stdout)
        self.assertIn("Gemini AI", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
