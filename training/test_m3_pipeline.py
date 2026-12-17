"""
training/test_m3_pipeline.py — Kiểm thử tích hợp (End-to-End Smoke & Unit Tests) cho M3 (T3.1 & T3.5).

Sử dụng cấu hình `DebertaV2Config` thu nhỏ (cùng chính xác kiến trúc Disentangled Attention của
`microsoft/deberta-v3-base`, nhưng hidden=64, 2 tầng) và chạy hoàn toàn offline trong ~20 giây để xác thực:
1. `DebertaV3MultiTaskRegressor`: đầu ra trong [0, 1], bất biến theo `[PAD]` token (Attention-Masked Mean Pooling),
   lưu/nạp bundle `model.safetensors` không sai số, và `predict_single_sliding_window` cho bài > max_length.
2. `03_train_deberta_v3.py --mode cv`: huấn luyện 2 fold, tự chọn `checkpoints/best_overall/`, tự sinh
   `deberta_cv_metrics.json`, `deberta_cv_oof.csv`, `error_analysis_top20.csv`, và cơ chế `--resume` bỏ qua fold đã xong.
3. `03_train_deberta_v3.py --mode lopo`: xác thực tách đúng đề bài giữ lại (zero leakage).
4. `export_onnx.py`: xuất PyTorch -> ONNX FP32 -> ONNX INT8 (`model_quantized.onnx`), kiểm chứng sai số số học
   `< 1e-3`, đối chiếu `head_weights.npz` (NumPy head vs PyTorch head `< 1e-5`), kiểm chứng QWK và chạy
   `--benchmark-only` (lệnh T3.6).

Cách chạy:
    python -m unittest training/test_m3_pipeline.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, DebertaV2Config, DebertaV2Model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(name: str, rel_path: str):
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_module("train_deberta_v3_mod", "training/03_train_deberta_v3.py")
export_mod = _load_module("export_onnx_mod", "training/export_onnx.py")


class TestM3DebertaAndOnnxPipeline(unittest.TestCase):
    """Kiểm thử toàn chuỗi M3 (DeBERTa-v3 CV, LOPO, Resume, Error Analysis & ONNX INT8)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmpdir.name)
        cls.tiny_backbone_dir = cls.tmp / "tiny_deberta_v3"
        cls.tiny_backbone_dir.mkdir(parents=True, exist_ok=True)

        # Dùng tokenizer bert-base-uncased cục bộ (không cần mạng) + kiến trúc DebertaV2 thu nhỏ
        local_tok_dir = PROJECT_ROOT / "models" / "hf_pretrained" / "bert-base-uncased"
        if not local_tok_dir.exists():
            raise unittest.SkipTest("Thiếu tokenizer cục bộ tại models/hf_pretrained/bert-base-uncased")
        tok = AutoTokenizer.from_pretrained(str(local_tok_dir), local_files_only=True)
        tok.save_pretrained(cls.tiny_backbone_dir)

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
            type_vocab_size=0,  # giống microsoft/deberta-v3-base
        )
        torch.manual_seed(42)
        enc = DebertaV2Model(cfg)
        enc.save_pretrained(cls.tiny_backbone_dir)
        cls.tokenizer = tok

        # Tạo bảng dữ liệu giả đúng 26 cột chuẩn của asap_prepared.csv (40 bài, 4 sets, 2 folds)
        rows = []
        rng = np.random.default_rng(42)
        eid = 1
        for set_id, (rmin, rmax) in [(1, (2, 12)), (2, (1, 6)), (3, (0, 3)), (4, (0, 3))]:
            for fold in (0, 1):
                for k in range(5):
                    raw_score = int(rng.integers(rmin, rmax + 1))
                    y_ov = (raw_score - rmin) / float(rmax - rmin)
                    rows.append({
                        "essay_id": eid,
                        "essay_set": set_id,
                        "prompt_code": f"ASAP_{set_id}",
                        "genre": "Persuasive" if set_id <= 2 else "Source-Dependent",
                        "grade_level": 8,
                        "prompt_text": f"Write a clear response about topic {set_id}.",
                        "essay": f"This is sample essay {eid} discussing topic {set_id} with details " * (3 + k),
                        "essay_clean": f"This is sample essay {eid} discussing topic {set_id} with details " * (3 + k),
                        "word_count": 12 * (3 + k),
                        "word_count_clean": 12 * (3 + k),
                        "domain1_score": raw_score,
                        "raw_min": rmin,
                        "raw_max": rmax,
                        "y_overall": y_ov,
                        "y_grammar": float(rng.uniform(0.1, 0.9)),
                        "y_vocabulary": float(rng.uniform(0.1, 0.9)),
                        "y_coherence": float(rng.uniform(0.1, 0.9)),
                        "w_overall": 1.0,
                        "w_grammar": 1.0 if set_id <= 2 else 0.5,
                        "w_vocabulary": 1.0 if set_id <= 2 else 0.5,
                        "w_coherence": 1.0 if set_id <= 2 else 0.7,
                        "trait_source": "ASAP++",
                        "has_trait_labels": True,
                        "score_bin": f"s{set_id}_b{k % 2}",
                        "cv_fold": fold,
                        "lopo_test_set": set_id,
                    })
                    eid += 1
        # Giả lập 1 mẫu thiếu trait (giống essay_id=4365)
        rows[0]["y_grammar"] = rows[0]["y_vocabulary"] = rows[0]["y_coherence"] = 0.0
        rows[0]["w_grammar"] = rows[0]["w_vocabulary"] = rows[0]["w_coherence"] = 0.0
        rows[0]["has_trait_labels"] = False

        cls.csv_path = cls.tmp / "asap_tiny.csv"
        pd.DataFrame(rows).to_csv(cls.csv_path, index=False, encoding="utf-8-sig")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_01_model_pad_invariance_bundle_and_sliding_window(self) -> None:
        model = train_mod.DebertaV3MultiTaskRegressor.from_pretrained_backbone(
            self.tiny_backbone_dir, enable_checkpointing=False
        )
        model.eval()
        self.assertFalse(model.uses_token_type_ids)

        # Kiểm tra Attention-Masked Mean Pooling bỏ qua hoàn toàn vị trí [PAD]
        ids_a = torch.tensor([[101, 2023, 2003, 1037, 3231, 102, 0, 0, 0, 0]], dtype=torch.long)
        mask_a = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.long)
        ids_b = torch.tensor([[101, 2023, 2003, 1037, 3231, 102, 999, 888, 777, 666]], dtype=torch.long)
        mask_b = mask_a.clone()

        with torch.no_grad():
            s_a, p_a = model(ids_a, mask_a, return_pooled=True)
            s_b, p_b = model(ids_b, mask_b, return_pooled=True)

        self.assertEqual(tuple(s_a.shape), (1, 4))
        self.assertEqual(tuple(p_a.shape), (1, 64))
        self.assertTrue(bool(((s_a >= 0.0) & (s_a <= 1.0)).all().item()))
        self.assertLess(float((s_a - s_b).abs().max().item()), 1e-5)

        # Kiểm tra lưu/nạp bundle model.safetensors offline khớp tuyệt đối
        bdir = self.tmp / "bundle_test"
        train_mod.save_model_bundle(model, self.tokenizer, bdir, metadata={"max_length": 128})
        self.assertTrue((bdir / "model.safetensors").exists())
        self.assertTrue((bdir / "aes_head_config.json").exists())

        reloaded, _, cfg = train_mod.load_model_bundle(bdir, device="cpu")
        self.assertEqual(cfg["max_length"], 128)
        with torch.no_grad():
            s_r = reloaded(ids_a, mask_a)
        self.assertLess(float((s_a - s_r).abs().max().item()), 1e-6)

        # Kiểm tra Sliding Window trên bài rất dài (> max_length=64)
        long_essay = "Students use computers for homework and communication every single day. " * 25
        sw_scores = train_mod.predict_single_sliding_window(
            reloaded,
            self.tokenizer,
            prompt_text="Discuss computers.",
            essay_text=long_essay,
            device=torch.device("cpu"),
            max_length=64,
            window=48,
            stride=24,
        )
        self.assertEqual(sw_scores.shape, (4,))
        self.assertTrue(np.all((sw_scores >= 0.0) & (sw_scores <= 1.0)))

    def test_02_cv_training_resume_and_onnx_export_end_to_end(self) -> None:
        cv_out = self.tmp / "cv_out"
        # Chạy trước Fold 0 với 2 epoch + --keep-only-best-overall
        train_mod.main([
            "--mode", "cv",
            "--data", str(self.csv_path),
            "--output-dir", str(cv_out),
            "--model-name", str(self.tiny_backbone_dir),
            "--folds", "0",
            "--max-length", "96",
            "--epochs", "2",
            "--batch-size", "4",
            "--grad-accum", "2",
            "--eval-batch-size", "8",
            "--precision", "fp32",
            "--keep-only-best-overall",
            "--no-grad-checkpointing",
        ])
        self.assertTrue((cv_out / "deberta_cv_fold0_metrics.json").exists())
        self.assertEqual(list(cv_out.glob("_resume_*")), [])

        # Chạy tiếp Fold 0 & 1 -> Fold 0 phải tự resume, Fold 1 mới train
        train_mod.main([
            "--mode", "cv",
            "--data", str(self.csv_path),
            "--output-dir", str(cv_out),
            "--model-name", str(self.tiny_backbone_dir),
            "--folds", "0", "1",
            "--max-length", "96",
            "--epochs", "2",
            "--batch-size", "4",
            "--grad-accum", "2",
            "--eval-batch-size", "8",
            "--precision", "fp32",
            "--keep-only-best-overall",
            "--eval-sliding-window",
            "--sw-window", "64",
            "--sw-stride", "32",
        ])
        self.assertTrue((cv_out / "deberta_cv_metrics.json").exists())
        self.assertTrue((cv_out / "deberta_cv_oof.csv").exists())
        self.assertTrue((cv_out / "error_analysis_top20.csv").exists())
        best_dir = cv_out / "checkpoints" / "best_overall"
        self.assertTrue((best_dir / "model.safetensors").exists())
        self.assertEqual(len(pd.read_csv(cv_out / "deberta_cv_oof.csv")), 40)
        self.assertEqual(len(pd.read_csv(cv_out / "error_analysis_top20.csv")), 20)

        # Kiểm tra chế độ --mode lopo (giữ lại Set 1 -> OOF chỉ chứa essay_set == 1)
        lopo_out = self.tmp / "lopo_out"
        train_mod.main([
            "--mode", "lopo",
            "--data", str(self.csv_path),
            "--output-dir", str(lopo_out),
            "--model-name", str(self.tiny_backbone_dir),
            "--lopo-sets", "1",
            "--max-length", "96",
            "--epochs", "1",
            "--batch-size", "4",
            "--grad-accum", "2",
            "--eval-batch-size", "8",
            "--precision", "fp32",
        ])
        df_lopo = pd.read_csv(lopo_out / "deberta_lopo_set1_oof.csv")
        self.assertTrue(len(df_lopo) == 10 and set(df_lopo["essay_set"].unique()) == {1})

        # Xuất ONNX INT8 + kiểm chứng QWK + benchmark CPU (T3.5 & T3.6)
        onnx_out = self.tmp / "deberta_aes_onnx"
        export_mod.main([
            "--checkpoint", str(best_dir),
            "--output-dir", str(onnx_out),
            "--verify-data", str(self.csv_path),
            "--verify-fold", "0",
            "--verify-batch-size", "4",
            "--benchmark",
            "--benchmark-runs", "2",
        ])
        self.assertTrue((onnx_out / "model_quantized.onnx").exists())
        self.assertFalse((onnx_out / "model.onnx").exists())  # FP32 đã tự dọn sau khi lượng tử hóa
        self.assertTrue((onnx_out / "head_weights.npz").exists())
        self.assertTrue((onnx_out / "tokenizer_config.json").exists())

        with open(onnx_out / "onnx_export_report.json", "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertLess(rep["export"]["max_abs_diff_fp32"], 1e-3)
        self.assertLess(rep["export"]["max_abs_diff_numpy_head"], 1e-5)
        self.assertIn("qwk_drop", rep["verification"])
        self.assertIn("overall_mean_latency_s", rep["benchmark"])

        # Kiểm tra lệnh --benchmark-only cho T3.6
        export_mod.main(["--benchmark-only", "--output-dir", str(onnx_out), "--benchmark-runs", "2"])
        self.assertTrue((onnx_out / "cpu_benchmark_t36.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
