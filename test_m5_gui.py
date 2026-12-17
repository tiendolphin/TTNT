"""
test_m5_gui.py — Bộ kiểm thử tự động giao diện Desktop `main.py` (Milestone M5: T5.1 – T5.7).

Chạy ẩn cửa sổ (`root.withdraw()`) và bơm vòng lặp sự kiện `root.update()` để kiểm chứng:
- T5.1 (QA-01): Khởi tạo 4 Tab, thanh trạng thái, tạo CSV, nạp mô hình nền (thành công & thiếu trọng số),
  và không import `torch` lúc khởi động.
- T5.2 & T5.3 (QA-02, QA-03, QA-08): Tab 1 chấm đơn lẻ (text, `.docx`, `.pdf`, PDF lỗi, đề ASAP & đề tự do,
  đếm từ live, biểu đồ `matplotlib` `FigureCanvasTkAgg`, Offline/Gemini, bắt `PermissionError` & nút lưu lại).
- T5.4 (QA-04): Tab 2 chấm hàng loạt (lô hỗn hợp 3 hợp lệ + 2 lỗi, chống trùng file, mặc định tắt Gemini,
  xuất CSV lô 14 cột, double-click dòng lỗi, nút Dừng).
- T5.5 (QA-06): Cửa sổ chi tiết `DetailWindow` (`Toplevel`) + nút *"✨ Tạo / Cập nhật giải thích Gemini"*
  cập nhật lại `ketqua_chamdiem.csv` và bảng lịch sử.
- T5.6 (QA-07): Tab 3 lịch sử (tìm kiếm, lọc theo đề bài, thống kê, xóa bản ghi, xuất CSV 14 cột UTF-8-SIG).
- T5.7: Tab 4 cài đặt (ẩn/hiện API key, lưu `.env`, đồng bộ trạng thái Gemini, kiểm tra kết nối trên luồng nền).

Cách chạy:
    python -m unittest test_m5_gui.py -v
"""

from __future__ import annotations

import ast
import csv
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import ttkbootstrap as tb

import db
from feedback import FeedbackEngine, FeedbackResult, SOURCE_FALLBACK, SOURCE_GEMINI, SuggestionItem
from main import AESApplication, FREE_PROMPT_LABEL
from scorer import ScoreResult

PROJECT_ROOT = Path(__file__).resolve().parent


def _pump_until(root: tb.Window, predicate, timeout: float = 10.0) -> None:
    """Chạy vòng lặp sự kiện Tkinter cho tới khi `predicate()` trả về True hoặc hết timeout."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        root.update()
        if predicate():
            root.update()
            return
        time.sleep(0.015)
    raise TimeoutError(f"Hết thời gian chờ ({timeout}s) cho điều kiện kiểm thử GUI.")


def _fake_score(essay_text: str, prompt_text: str = "General English Essay", asap_set_id: int | None = None) -> ScoreResult:
    asap_raw = 10 if asap_set_id == 1 else (5 if asap_set_id == 2 else None)
    asap_scale = "2 - 12" if asap_set_id == 1 else ("1 - 6" if asap_set_id == 2 else None)
    return ScoreResult(
        overall=8.0,
        grammar=7.4,
        vocabulary=7.8,
        coherence=8.6,
        asap_raw_score=asap_raw,
        asap_scale=asap_scale,
        inference_time_ms=25,
        device_used="ONNX-CPU",
    )


def _fake_gemini_fb(prompt_text: str, essay_text: str, scores: ScoreResult, use_gemini: bool = True) -> FeedbackResult:
    if not use_gemini:
        return FeedbackEngine(api_key="").generate_fallback(essay_text, scores)
    return FeedbackResult(
        source=SOURCE_GEMINI,
        summary="Bài viết mạch lạc, lập luận rõ ràng và bám sát đề bài.",
        grammar_comment="Ngữ pháp khá vững, còn 1 lỗi nhỏ về chia động từ.",
        vocabulary_comment="Từ vựng phong phú, đúng ngữ cảnh.",
        coherence_comment="Chuyển ý mượt mà giữa các đoạn văn.",
        suggestions=[
            SuggestionItem("grammar", "He go", "He goes", "Chia động từ ngôi thứ ba số ít."),
            SuggestionItem("vocabulary", "very good", "effective", "Dùng tính từ trang trọng hơn."),
        ],
    )


class TestM5DesktopGUI(unittest.TestCase):
    """Kiểm thử toàn diện 4 Tab và cửa sổ chi tiết của `AESApplication`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_env = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "GEMINI_MODEL", "MODEL_DIR", "ENABLE_LLM_DEFAULT")}
        for k in cls._orig_env:
            os.environ.pop(k, None)

    @classmethod
    def tearDownClass(cls) -> None:
        for k, v in cls._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def setUp(self) -> None:
        for k in ("GEMINI_API_KEY", "GEMINI_MODEL", "MODEL_DIR", "ENABLE_LLM_DEFAULT"):
            os.environ.pop(k, None)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="ttnt_m5_gui_")
        self.tmp = Path(self._tmpdir.name)
        self.csv_path = self.tmp / "ketqua_chamdiem.csv"
        self.env_path = self.tmp / ".env"
        self.root = tb.Window(themename="flatly")
        self.root.geometry("1150x720")
        self.root.withdraw()
        self.app: AESApplication | None = None

    def tearDown(self) -> None:
        if self.app is not None:
            self.app._on_close()
            self.app = None
        else:
            try:
                self.root.destroy()
            except Exception:
                pass
        self._tmpdir.cleanup()

    def _make_app(self, auto_load_model: bool = False, loaded_mock: bool = False, **kwargs) -> AESApplication:
        app = AESApplication(
            self.root,
            csv_path=self.csv_path,
            env_path=self.env_path,
            model_dir=str(self.tmp / "missing_model"),
            auto_load_model=auto_load_model,
            suppress_startup_dialog=True,
            batch_gemini_delay=0.0,
            **kwargs,
        )
        if loaded_mock:
            app.scorer.is_loaded = True
            app.scorer.device_used = "ONNX-CPU"
            app.scorer.predict = _fake_score  # type: ignore[method-assign]
            app._update_action_buttons()
        self.root.update()
        self.app = app
        return app

    def test_t51_init_4_tabs_and_missing_model_graceful(self) -> None:
        app = self._make_app(auto_load_model=True)
        self.assertEqual(app.notebook.index("end"), 4)
        self.assertTrue(self.csv_path.is_file())
        self.assertEqual(list(db.load_all_results(self.csv_path).columns), db.CSV_COLUMNS)

        _pump_until(self.root, lambda: not app._model_loading and "Chưa có trọng số" in app.lbl_status_model.cget("text"))
        self.assertFalse(app.scorer.is_loaded)
        self.assertIn("disabled", app.btn_single_score.state())

    def test_t51_background_model_load_success(self) -> None:
        app = self._make_app(auto_load_model=False)

        def _slow_load() -> None:
            time.sleep(0.05)
            app.scorer.is_loaded = True
            app.scorer.device_used = "ONNX-CPU"

        app.scorer.load = _slow_load  # type: ignore[method-assign]
        app.start_model_load()
        self.assertTrue(app._model_loading)
        _pump_until(self.root, lambda: not app._model_loading)
        self.assertIn("Sẵn sàng (ONNX-CPU)", app.lbl_status_model.cget("text"))
        self.assertNotIn("disabled", app.btn_single_score.state())

    def test_t52_t53_single_score_files_chart_and_permission_retry(self) -> None:
        from docx import Document
        import pymupdf

        app = self._make_app(loaded_mock=True)
        app.feedback_engine.generate = _fake_gemini_fb  # type: ignore[method-assign]

        # Mở file .docx
        docx_path = self.tmp / "student_a.docx"
        doc = Document()
        doc.add_paragraph(
            "He go to school every day and uses computers to study science, mathematics, "
            "and history. It is very good for learners who want quick feedback and practice."
        )
        doc.save(str(docx_path))

        with patch("main.filedialog.askopenfilename", return_value=str(docx_path)):
            app._single_open_file()
        self.assertEqual(app.var_single_title.get(), "student_a.docx")
        self.assertEqual(app._single_source_format, "docx")
        self.assertIn("27 từ", app.lbl_single_wordcount.cget("text"))

        # Mở file PDF ảnh quét -> báo lỗi thân thiện không crash
        scan_pdf = self.tmp / "scan.pdf"
        pdf = pymupdf.open()
        pdf.new_page()
        pdf.save(str(scan_pdf))
        pdf.close()
        with patch("main.filedialog.askopenfilename", return_value=str(scan_pdf)), patch("main.messagebox.showerror") as m_err:
            app._single_open_file()
            m_err.assert_called_once()
            self.assertIn("ảnh quét", m_err.call_args[0][1])

        # Chấm bài ASAP_1 chế độ Offline Fallback
        app.var_single_use_gemini.set(False)
        app._start_single_score()
        _pump_until(self.root, lambda: not app._single_running)
        self.assertEqual(app.lbl_s_overall.cget("text"), "8.0")
        self.assertEqual(app.lbl_s_traits["grammar"].cget("text"), "7.4")
        self.assertIn("10/12", app.lbl_s_meta.cget("text"))
        self.assertEqual(app.lbl_s_fb_badge.cget("text"), SOURCE_FALLBACK)
        # 3 thanh nền + 3 thanh điểm
        self.assertEqual(len(app.single_chart.ax.patches), 6)
        self.assertEqual(len(db.load_all_results(self.csv_path)), 1)

        # Chuyển sang Đề bài tự do + bật Gemini AI
        app.var_single_prompt_choice.set(FREE_PROMPT_LABEL)
        app._on_single_prompt_changed()
        self.assertEqual(app.ent_single_custom.winfo_manager(), "grid")
        app.var_single_custom_prompt.set("Discuss online learning.")
        app.var_single_use_gemini.set(True)
        app._start_single_score()
        _pump_until(self.root, lambda: not app._single_running)
        self.assertIn("Đề tự do (-)", app.lbl_s_meta.cget("text"))
        self.assertEqual(app.lbl_s_fb_badge.cget("text"), SOURCE_GEMINI)
        fb_body = app.txt_single_feedback.get("1.0", "end")
        self.assertIn("He goes", fb_body)
        df = db.load_all_results(self.csv_path)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]["De_Bai"], "Tu_Do")
        self.assertEqual(df.iloc[0]["Diem_ASAP_Goc"], "-")

        # QA-08: PermissionError khi Excel đang mở file -> giữ kết quả & cho bấm lưu lại
        with patch("main.db.save_result", side_effect=PermissionError("File đang được mở bởi Excel")), patch("main.messagebox.showwarning") as m_warn:
            app._start_single_score()
            _pump_until(self.root, lambda: not app._single_running)
            m_warn.assert_called_once()
        self.assertIsNotNone(app._unsaved_single_record)
        self.assertEqual(app.btn_retry_save_single.winfo_manager(), "grid")

        with patch("main.messagebox.showinfo"):
            app._retry_save_single()
        self.assertIsNone(app._unsaved_single_record)
        self.assertEqual(len(db.load_all_results(self.csv_path)), 3)

    def test_t54_batch_mixed_export_and_stop(self) -> None:
        from docx import Document
        import pymupdf

        app = self._make_app(loaded_mock=True)
        app.feedback_engine.generate = _fake_gemini_fb  # type: ignore[method-assign]
        self.assertFalse(app.var_batch_use_gemini.get())

        f_txt = self.tmp / "01_ok.txt"
        f_txt.write_text("Computers improve productivity and help students write better essays.", encoding="utf-8")

        f_docx = self.tmp / "02_ok.docx"
        d = Document()
        d.add_paragraph("Reading diverse books strengthens vocabulary and critical thinking skills.")
        d.save(str(f_docx))

        f_pdf = self.tmp / "03_ok.pdf"
        p = pymupdf.open()
        p.new_page().insert_text((72, 72), "Education empowers communities and builds brighter futures for everyone.")
        p.save(str(f_pdf))
        p.close()

        f_scan = self.tmp / "04_scan.pdf"
        ps = pymupdf.open()
        ps.new_page()
        ps.save(str(f_scan))
        ps.close()

        f_empty = self.tmp / "05_empty.txt"
        f_empty.write_bytes(b"")

        all_files = [f_txt, f_docx, f_pdf, f_scan, f_empty]
        app._batch_add_paths(all_files)
        app._batch_add_paths(all_files)  # không thêm trùng
        self.assertEqual(len(app._batch_files), 5)

        app._start_batch()
        _pump_until(self.root, lambda: not app._batch_running)
        self.assertEqual(app._batch_stats["ok"], 3)
        self.assertEqual(app._batch_stats["err"], 2)
        self.assertIn("Thành công: 3", app.lbl_batch_summary.cget("text"))
        self.assertIn("Lỗi: 2", app.lbl_batch_summary.cget("text"))
        self.assertEqual(len(db.load_all_results(self.csv_path)), 3)

        # Double-click dòng lỗi -> hiện chi tiết lỗi
        app.tree_batch.selection_set("b_4")
        with patch("main.messagebox.showerror") as m_err:
            app._on_batch_double_click()
            m_err.assert_called_once()
            self.assertIn("ảnh quét", m_err.call_args[0][1])

        # Xuất CSV lô (3 dòng, 14 cột sạch UTF-8-SIG)
        out_csv = self.tmp / "batch_report.csv"
        with patch("main.filedialog.asksaveasfilename", return_value=str(out_csv)), patch("main.messagebox.showinfo"):
            app._batch_export_csv()
        raw = out_csv.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
            self.assertEqual(list(rows[0].keys()), db.EXPORT_CLEAN_COLUMNS)
        self.assertEqual(len(rows), 3)

        # Kiểm tra nút Dừng
        def _slow_predict(essay_text: str, prompt_text: str = "", asap_set_id: int | None = None):
            time.sleep(0.08)
            return _fake_score(essay_text, prompt_text, asap_set_id)

        app.scorer.predict = _slow_predict  # type: ignore[method-assign]
        app._start_batch()
        self.root.update()
        app._stop_batch()
        _pump_until(self.root, lambda: not app._batch_running)
        self.assertLess(app._batch_stats["ok"] + app._batch_stats["err"], 5)

    def test_t55_t56_detail_window_and_history_ops(self) -> None:
        app = self._make_app(loaded_mock=True)
        app.feedback_engine.generate = _fake_gemini_fb  # type: ignore[method-assign]

        fb_off = FeedbackEngine(api_key="").generate_fallback("He go to school. Very good.", _fake_score("x", asap_set_id=1))
        id1 = db.save_result(
            db.build_record("NguyenVanA.txt", "txt", "ASAP_1", 120, _fake_score("x", asap_set_id=1), fb_off, "He go to school. Very good.", thoi_gian="2026-12-17 09:00:00"),
            self.csv_path,
        )
        id2 = db.save_result(
            db.build_record("TranThiB.docx", "docx", "ASAP_2", 180, _fake_score("x", asap_set_id=2), fb_off, "Books are vital.", thoi_gian="2026-12-17 09:10:00"),
            self.csv_path,
        )
        app.refresh_history()
        self.assertEqual(len(app.tree_history.get_children()), 2)

        # Mở DetailWindow cho id1 và cập nhật Gemini AI (QA-06)
        app.tree_history.selection_set(id1)
        win = app._history_open_selected()
        assert win is not None
        win.withdraw()
        self.root.update()
        self.assertEqual(win.lbl_source_badge.cget("text"), SOURCE_FALLBACK)
        self.assertEqual(len(win.chart.ax.patches), 6)
        self.assertEqual(len(win.tree_sugg.get_children()), 0)

        win._start_update_gemini()
        _pump_until(self.root, lambda: not win._updating_gemini)
        self.assertEqual(win.lbl_source_badge.cget("text"), SOURCE_GEMINI)
        self.assertEqual(len(win.tree_sugg.get_children()), 2)
        win.tree_sugg.selection_set("s_1")
        win._on_select_suggestion()
        self.assertIn("He goes", win.lbl_sugg_preview.cget("text"))
        win._on_close()

        df = db.load_all_results(self.csv_path)
        self.assertEqual(df.loc[df["Ma_Bai"] == id1, "Nguon_Nhan_Xet"].iloc[0], SOURCE_GEMINI)

        # Lọc & tìm kiếm Tab 3
        app.var_hist_prompt.set("ASAP_2")
        app._apply_history_filter()
        self.assertEqual(list(app.tree_history.get_children()), [id2])

        app.var_hist_prompt.set("Tất cả")
        app.var_hist_search.set("nguyenvana")
        app._apply_history_filter()
        self.assertEqual(list(app.tree_history.get_children()), [id1])

        # Xuất CSV báo cáo 14 cột theo bộ lọc
        rep = self.tmp / "hist_report.csv"
        with patch("main.filedialog.asksaveasfilename", return_value=str(rep)), patch("main.messagebox.showinfo"):
            app._history_export_csv()
        with open(rep, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, db.EXPORT_CLEAN_COLUMNS)
            self.assertEqual(len(list(reader)), 1)

        # Xóa bản ghi id1
        app.tree_history.selection_set(id1)
        with patch("main.messagebox.askyesno", return_value=True):
            app._history_delete_selected()
        self.assertEqual(len(db.load_all_results(self.csv_path)), 1)

    def test_t57_settings_env_and_connection(self) -> None:
        app = self._make_app(auto_load_model=False)
        self.assertEqual(app.ent_api_key.cget("show"), "*")
        app._toggle_api_key_visibility()
        self.assertEqual(app.ent_api_key.cget("show"), "")
        app._toggle_api_key_visibility()
        self.assertEqual(app.ent_api_key.cget("show"), "*")

        app.var_set_api_key.set("AIzaSyFakeKeyForGuiTest999")
        app.var_set_gemini_model.set("gemini-2.5-flash")
        app.var_set_llm_default.set(False)
        app.save_settings_to_env(show_dialog=False)

        self.assertTrue(self.env_path.is_file())
        env_text = self.env_path.read_text(encoding="utf-8")
        self.assertIn("GEMINI_API_KEY=AIzaSyFakeKeyForGuiTest999", env_text)
        self.assertIn("ENABLE_LLM_DEFAULT=false", env_text)
        self.assertTrue(app.feedback_engine.has_api_key())
        self.assertFalse(app.var_single_use_gemini.get())
        self.assertIn("Sẵn sàng", app.lbl_status_gemini.cget("text"))

        with patch.object(app.feedback_engine, "test_connection", return_value=(True, "Kết nối OK.")):
            app._start_test_gemini()
            _pump_until(self.root, lambda: "✅" in app.lbl_test_gemini.cget("text"))
        self.assertIn("Kết nối OK", app.lbl_test_gemini.cget("text"))

    def test_startup_no_torch_and_daemon_threads(self) -> None:
        # 1) Xác nhận mọi `threading.Thread(...)` trong main.py đều đặt `daemon=True`
        tree = ast.parse((PROJECT_ROOT / "main.py").read_text(encoding="utf-8"))
        thread_calls = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "Thread":
                    thread_calls += 1
                    daemon_kw = [kw for kw in node.keywords if kw.arg == "daemon"]
                    self.assertTrue(
                        daemon_kw and isinstance(daemon_kw[0].value, ast.Constant) and daemon_kw[0].value.value is True,
                        msg=f"threading.Thread tại dòng {node.lineno} thiếu daemon=True",
                    )
        self.assertGreaterEqual(thread_calls, 5)

        # 2) Xác nhận import `main` và dựng cửa sổ không kéo theo `torch` hay `transformers`
        startup_csv = self.tmp / "startup.csv"
        startup_env = self.tmp / "startup.env"
        code = (
            "import sys, time; t0 = time.perf_counter(); "
            "import ttkbootstrap as tb; import main; "
            "assert 'torch' not in sys.modules; "
            "assert 'transformers' not in sys.modules; "
            "r = tb.Window(themename='flatly'); r.withdraw(); "
            f"app = main.AESApplication(r, csv_path=r'{startup_csv}', env_path=r'{startup_env}', auto_load_model=False, suppress_startup_dialog=True); "
            "r.update_idletasks(); dt = time.perf_counter() - t0; "
            "app._on_close(); print(f'OK {dt:.3f}s')"
        )
        env = dict(os.environ)
        env["MPLCONFIGDIR"] = str(self.tmp / "mpl")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("OK ", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
