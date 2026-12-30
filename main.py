"""
main.py — Ứng dụng Desktop Tự động Chấm điểm Bài luận Tiếng Anh (AES).

Kiến trúc: 100% Python Desktop App dùng `ttkbootstrap` (chạy trực tiếp: `python main.py`).
Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 4, 5, 8 & 9)
Taskboard: T5.1 – T5.7

Nguyên tắc vận hành (docs/agents.md):
- Khởi động tức thì: cửa sổ hiển thị ngay; nạp mô hình DeBERTa-v3 trên luồng nền.
- An toàn đa luồng Tkinter: mọi tác vụ nặng (nạp AI, đọc tệp, suy luận, gọi Gemini API)
  chạy trong `threading.Thread(daemon=True)`. Mọi cập nhật widget đều đi qua `root.after(0, ...)`.
- Tách biệt trách nhiệm: `main.py` chỉ đảm nhiệm giao diện, biểu đồ `matplotlib` và điều phối
  4 module lõi (`file_parser.py`, `scorer.py`, `feedback.py`, `db.py`).
- An toàn CSV & Excel: luôn bắt `PermissionError` và nhắc người dùng đóng Excel mà không mất kết quả.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import pandas as pd
import ttkbootstrap as tb

import db
from feedback import (
    DEFAULT_GEMINI_MODEL,
    FeedbackEngine,
    FeedbackResult,
    SOURCE_FALLBACK,
    SOURCE_GEMINI,
)
from file_parser import (
    FileParseError,
    SUPPORTED_EXTENSIONS,
    check_essay_warnings,
    compute_text_stats,
    extract_text_from_file,
    normalize_text,
)
from scorer import (
    AES_HEAD_CONFIG_NAME,
    DEFAULT_MODEL_DIR,
    DEFAULT_PROMPT_TEXT,
    EssayScorer,
    HEAD_WEIGHTS_NPZ_NAME,
    ModelNotLoadedError,
    ONNX_FP32_NAME,
    ONNX_INT8_NAME,
    PYTORCH_WEIGHTS_NAME,
    ScoreResult,
)

PROJECT_ROOT = Path(__file__).resolve().parent
PROMPTS_JSON_PATH = PROJECT_ROOT / "prompts_asap.json"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

FREE_PROMPT_LABEL = "Đề bài tự do (tự nhập)"
BATCH_GEMINI_DELAY_SECONDS = 2.5

FONT_FAMILY = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
FONT_TITLE = (FONT_FAMILY, 13, "bold")
FONT_SUBTITLE = (FONT_FAMILY, 9)
FONT_SECTION = (FONT_FAMILY, 10, "bold")
FONT_BODY = (FONT_FAMILY, 10)
FONT_BODY_BOLD = (FONT_FAMILY, 10, "bold")
FONT_SMALL = (FONT_FAMILY, 9)
FONT_SMALL_BOLD = (FONT_FAMILY, 9, "bold")
FONT_SCORE_BIG = (FONT_FAMILY, 28, "bold")
FONT_SCORE_TRAIT = (FONT_FAMILY, 15, "bold")

# Bảng màu đồng bộ chủ đề ttkbootstrap `flatly`
COLOR_HEADER_BG = "#2C3E50"
COLOR_HEADER_FG = "#FFFFFF"
COLOR_HEADER_MUTED = "#D5DBDB"
COLOR_CARD_BG = "#FFFFFF"
COLOR_TRACK_BG = "#ECF0F1"
COLOR_BORDER = "#DCE4EC"
COLOR_TEXT_DARK = "#2C3E50"
COLOR_TEXT_MUTED = "#7B8A8B"
COLOR_DANGER = "#E74C3C"
COLOR_WARNING = "#F39C12"
COLOR_INFO = "#3498DB"
COLOR_SUCCESS = "#18BC9C"
COLOR_WARN_BG = "#FEF5E7"
COLOR_WARN_FG = "#9A6300"

CRITERION_LABELS_VI = {
    "grammar": "Ngữ pháp",
    "vocabulary": "Từ vựng",
    "coherence": "Độ mạch lạc",
}

GEMINI_MODEL_CHOICES = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)


# =============================================================================
# 1. HÀM TIỆN ÍCH GIAO DIỆN & DỮ LIỆU CHUNG
# =============================================================================

def score_color_and_band(score: float) -> tuple[str, str]:
    """Trả về (mã màu hex, nhãn mức điểm tiếng Việt) khớp 4 khung rubric Mục 3.4."""
    val = float(score)
    if val <= 4.0:
        return COLOR_DANGER, "Cần cải thiện"
    if val <= 6.5:
        return COLOR_WARNING, "Trung bình – Khá"
    if val <= 8.0:
        return COLOR_INFO, "Khá – Tốt"
    return COLOR_SUCCESS, "Tốt – Xuất sắc"


def load_asap_prompts(prompts_path: Path = PROMPTS_JSON_PATH) -> list[dict[str, Any]]:
    """Đọc danh sách 8 bộ đề ASAP từ `prompts_asap.json`."""
    if not prompts_path.is_file():
        return []
    try:
        with open(prompts_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def format_prompt_choice(item: dict[str, Any]) -> str:
    return f"{item['code']} — {item['title']} (thang {item['raw_min']}–{item['raw_max']})"


def open_folder_in_os(folder_path: Path) -> None:
    """Mở thư mục trong trình quản lý tệp mặc định của hệ điều hành."""
    target = str(folder_path.resolve())
    if sys.platform.startswith("win"):
        os.startfile(target)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def make_scrolled_text(
    parent: tk.Misc,
    height: int = 8,
    readonly: bool = False,
    font: tuple = FONT_BODY,
    bg: str = COLOR_CARD_BG,
) -> tuple[ttk.Frame, tk.Text]:
    """
    Tạo khung `tk.Text` kèm thanh cuộn dọc `ttkbootstrap` (tương thích cả ttkbootstrap 1.x & 2.x).
    Trả về `(container_frame, text_widget)`.
    """
    frame = tb.Frame(parent, padding=0)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)

    text = tk.Text(
        frame,
        height=height,
        wrap=tk.WORD,
        font=font,
        bg=bg,
        fg=COLOR_TEXT_DARK,
        insertbackground=COLOR_TEXT_DARK,
        relief=tk.SOLID,
        borderwidth=1,
        highlightthickness=0,
        padx=8,
        pady=6,
        undo=not readonly,
    )
    scrollbar = tb.Scrollbar(frame, orient=tk.VERTICAL, command=text.yview, bootstyle="round")
    text.configure(yscrollcommand=scrollbar.set)

    text.grid(row=0, column=0, sticky="nsew")
    scrollbar.grid(row=0, column=1, sticky="ns")

    if readonly:
        text.configure(state=tk.DISABLED, cursor="arrow")

    return frame, text


def configure_feedback_tags(text: tk.Text) -> None:
    """Đăng ký các tag định dạng văn bản giàu nội dung cho khung nhận xét & gợi ý sửa lỗi."""
    text.tag_configure("heading", font=FONT_SECTION, foreground=COLOR_HEADER_BG, spacing1=8, spacing3=3)
    text.tag_configure("subheading", font=FONT_SMALL_BOLD, foreground=COLOR_INFO, spacing1=6, spacing3=2)
    text.tag_configure("body", font=FONT_BODY, foreground=COLOR_TEXT_DARK, spacing3=4)
    text.tag_configure("muted", font=FONT_SMALL, foreground=COLOR_TEXT_MUTED, spacing3=4)
    text.tag_configure("crit_badge", font=FONT_SMALL_BOLD, foreground="#FFFFFF", background=COLOR_INFO)
    text.tag_configure("orig", font=FONT_BODY, foreground=COLOR_DANGER, background="#FDEDEC")
    text.tag_configure("arrow", font=FONT_BODY_BOLD, foreground=COLOR_TEXT_DARK)
    text.tag_configure("sugg", font=FONT_BODY_BOLD, foreground="#117A65", background="#E8F8F5")
    text.tag_configure("expl", font=(FONT_FAMILY, 9, "italic"), foreground="#566573", spacing3=6)
    text.tag_configure("divider", foreground=COLOR_BORDER, spacing1=2, spacing3=4)


def render_feedback_to_text(
    text: tk.Text,
    feedback: FeedbackResult,
    include_suggestions: bool = True,
) -> None:
    """Đổ nội dung `FeedbackResult` vào `tk.Text` chỉ đọc với định dạng rõ ràng."""
    text.configure(state=tk.NORMAL)
    text.delete("1.0", tk.END)

    text.insert(tk.END, "Nhận xét tổng quan\n", "heading")
    text.insert(tk.END, (feedback.summary or "Chưa có nhận xét.") + "\n", "body")

    text.insert(tk.END, "Phân tích chi tiết 3 tiêu chí\n", "heading")
    criteria_rows = (
        ("• Ngữ pháp (Grammar): ", feedback.grammar_comment),
        ("• Từ vựng (Vocabulary): ", feedback.vocabulary_comment),
        ("• Độ mạch lạc (Coherence): ", feedback.coherence_comment),
    )
    for label, comment in criteria_rows:
        text.insert(tk.END, label, "subheading")
        text.insert(tk.END, (comment or "—") + "\n", "body")

    if include_suggestions:
        count = len(feedback.suggestions)
        text.insert(tk.END, f"Lỗi trích dẫn & Gợi ý sửa ({count})\n", "heading")
        if not feedback.suggestions:
            if feedback.source == SOURCE_FALLBACK:
                text.insert(
                    tk.END,
                    "Chế độ Local Fallback chỉ hiển thị nhận xét theo khung điểm và thống kê ngôn ngữ. "
                    "Bật Gemini AI để xem danh sách trích dẫn & gợi ý sửa lỗi chi tiết.\n",
                    "muted",
                )
            else:
                text.insert(tk.END, "Không phát hiện lỗi nổi bật cần sửa thêm.\n", "muted")
        else:
            for idx, item in enumerate(feedback.suggestions, start=1):
                crit_vi = CRITERION_LABELS_VI.get(item.criterion, item.criterion)
                text.insert(tk.END, f"{idx}. ", "subheading")
                text.insert(tk.END, f" {crit_vi} ", "crit_badge")
                text.insert(tk.END, "  ", "body")
                text.insert(tk.END, f" {item.original_text} ", "orig")
                text.insert(tk.END, "  →  ", "arrow")
                text.insert(tk.END, f" {item.suggested_text} ", "sugg")
                text.insert(tk.END, f"\n   {item.explanation}\n", "expl")

    text.see("1.0")
    text.configure(state=tk.DISABLED)


def center_window(win: tk.Toplevel | tk.Tk, width: int, height: int) -> None:
    """Căn giữa cửa sổ trên màn hình hiện tại."""
    win.update_idletasks()
    screen_w = win.winfo_screenwidth()
    screen_h = win.winfo_screenheight()
    x = max(0, (screen_w - width) // 2)
    y = max(0, (screen_h - height) // 2)
    win.geometry(f"{width}x{height}+{x}+{y}")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if pd.isna(value):
            return default
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


# =============================================================================
# 2. BIỂU ĐỒ ĐIỂM 3 TIÊU CHÍ (MATPLOTLIB NHÚNG BẰNG FigureCanvasTkAgg) — T5.3
# =============================================================================

class TraitScoreChart(ttk.Frame):
    """Biểu đồ thanh ngang 3 tiêu chí (Ngữ pháp, Từ vựng, Mạch lạc) nhúng trong Tkinter."""

    _mpl_ready = False

    def __init__(self, parent: tk.Misc, figsize: tuple[float, float] = (4.5, 1.85), dpi: int = 94) -> None:
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._figsize = figsize
        self._dpi = dpi
        self.figure = None
        self.ax = None
        self.canvas = None
        self.canvas_widget: tk.Widget | None = None

        # Khởi tạo lười matplotlib để rút ngắn thời gian mở cửa sổ chính lúc khởi động
        self._placeholder_lbl = tk.Label(
            self,
            text="Chưa có dữ liệu điểm — hãy bấm 'Chấm bài'",
            font=(FONT_FAMILY, 9, "italic"),
            bg=COLOR_CARD_BG,
            fg=COLOR_TEXT_MUTED,
            height=7,
            anchor="center",
        )
        self._placeholder_lbl.grid(row=0, column=0, sticky="nsew")

    def _ensure_canvas(self) -> None:
        if self.canvas is not None:
            return
        if not TraitScoreChart._mpl_ready:
            import matplotlib

            matplotlib.use("TkAgg")
            matplotlib.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            TraitScoreChart._mpl_ready = True

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self._placeholder_lbl.grid_forget()
        self.figure = Figure(figsize=self._figsize, dpi=self._dpi, facecolor=COLOR_CARD_BG)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(bg=COLOR_CARD_BG, highlightthickness=0)
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

    def clear(self, placeholder: str = "Chưa có dữ liệu điểm — hãy bấm 'Chấm bài'") -> None:
        if self.canvas_widget is not None:
            self.canvas_widget.grid_forget()
        self._placeholder_lbl.configure(text=placeholder)
        self._placeholder_lbl.grid(row=0, column=0, sticky="nsew")

    def update_scores(self, grammar: float, vocabulary: float, coherence: float, overall: float | None = None) -> None:
        self._ensure_canvas()
        assert self.ax is not None and self.figure is not None and self.canvas is not None and self.canvas_widget is not None
        if not self.canvas_widget.winfo_manager():
            self._placeholder_lbl.grid_forget()
            self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        ax = self.ax
        ax.clear()
        ax.set_facecolor(COLOR_CARD_BG)

        labels = ["Độ mạch lạc", "Từ vựng", "Ngữ pháp"]
        values = [float(coherence), float(vocabulary), float(grammar)]
        colors = [score_color_and_band(v)[0] for v in values]
        y_pos = [0, 1, 2]

        # Thanh nền mờ biểu thị thang tối đa 10.0
        ax.barh(y_pos, [10.0, 10.0, 10.0], height=0.54, color=COLOR_TRACK_BG, edgecolor="none", zorder=1)
        ax.barh(y_pos, values, height=0.54, color=colors, edgecolor="none", zorder=2)

        # Căn thẳng cột nhãn điểm bên phải ngoài thanh (x=10.28) để không bao giờ bị vạch Tổng cắt ngang
        for y, val in zip(y_pos, values):
            ax.text(
                10.28,
                y,
                f"{val:.1f} / 10",
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
                color=COLOR_TEXT_DARK,
                zorder=5,
            )

        if overall is not None:
            ov = max(0.0, min(10.0, float(overall)))
            ax.axvline(ov, color=COLOR_HEADER_BG, linestyle="--", linewidth=1.2, alpha=0.55, zorder=3)
            text_x = ov - 0.18 if ov > 7.6 else ov + 0.18
            ha = "right" if ov > 7.6 else "left"
            ax.text(
                text_x,
                2.44,
                f"Tổng: {ov:.1f}",
                fontsize=8.0,
                color=COLOR_HEADER_BG,
                fontweight="bold",
                va="bottom",
                ha=ha,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.2, color=COLOR_TEXT_DARK)
        ax.set_xlim(0, 11.95)
        ax.set_ylim(-0.55, 2.82)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.tick_params(axis="x", labelsize=8, colors=COLOR_TEXT_MUTED)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.xaxis.grid(True, linestyle=":", color="#D5DBDB", alpha=0.8, zorder=0)
        ax.set_axisbelow(True)

        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(COLOR_BORDER)
        ax.spines["bottom"].set_color(COLOR_BORDER)

        self.figure.subplots_adjust(left=0.21, right=0.98, top=0.87, bottom=0.18)
        self.canvas.draw_idle()


# =============================================================================
# 3. CỬA SỔ PHỤ CHI TIẾT BÀI LUẬN (Toplevel) — T5.5
# =============================================================================

class DetailWindow(tb.Toplevel):
    """Cửa sổ xem toàn văn bài luận, 4 điểm, biểu đồ, bảng gợi ý sửa và nút cập nhật Gemini."""

    def __init__(
        self,
        parent: tk.Misc,
        record: dict[str, Any],
        prompts_by_code: dict[str, dict[str, Any]],
        feedback_engine: FeedbackEngine,
        csv_path: Path,
        on_record_updated: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        ten_bai = str(record.get("Ten_Bai_Hoac_File") or "Bài luận")
        ma_bai = str(record.get("Ma_Bai") or "")
        super().__init__(master=parent, title=f"Chi tiết bài luận — {ten_bai} ({ma_bai})")

        self.record = dict(record)
        self.prompts_by_code = prompts_by_code
        self.feedback_engine = feedback_engine
        self.csv_path = csv_path
        self.on_record_updated = on_record_updated
        self._closed = False
        self._updating_gemini = False
        self._suggestions_map: dict[str, Any] = {}
        self._ui_queue: queue.SimpleQueue[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]] = queue.SimpleQueue()
        self._poll_after_id: str | None = None

        self.minsize(860, 560)
        self.transient(parent.winfo_toplevel())
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._populate()
        center_window(self, 1080, 700)
        self._poll_after_id = self.after(20, self._poll_ui_queue)

    def _on_close(self) -> None:
        self._closed = True
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        self.destroy()

    def _ui(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Đẩy callback vào hàng đợi an toàn (worker thread không chạm trực tiếp vào Tk)."""
        if not self._closed:
            self._ui_queue.put((fn, args, kwargs))

    def _poll_ui_queue(self) -> None:
        while not self._closed:
            try:
                fn, args, kwargs = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if self.winfo_exists():
                    fn(*args, **kwargs)
            except tk.TclError:
                pass
        if not self._closed:
            try:
                if self.winfo_exists():
                    self._poll_after_id = self.after(20, self._poll_ui_queue)
            except tk.TclError:
                pass

    def _build_ui(self) -> None:
        outer = tb.Frame(self, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        paned = tb.Panedwindow(outer, orient=tk.HORIZONTAL)
        paned.grid(row=0, column=0, sticky="nsew")

        # --- Cột trái: Toàn văn bài luận ---
        left = tb.Labelframe(paned, text="  Toàn văn bài luận  ", padding=8)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        paned.add(left, weight=4)

        self.lbl_meta = tb.Label(left, text="", font=FONT_SMALL, foreground=COLOR_TEXT_MUTED, justify=tk.LEFT)
        self.lbl_meta.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        essay_frame, self.txt_essay = make_scrolled_text(left, height=24, readonly=True)
        essay_frame.grid(row=1, column=0, sticky="nsew")

        # --- Cột phải: Điểm số, biểu đồ, nhận xét & bảng gợi ý ---
        right = tb.Frame(paned, padding=(8, 0, 0, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=3)
        right.rowconfigure(3, weight=2)
        paned.add(right, weight=6)

        # Thẻ 4 điểm số
        score_bar = tb.Frame(right, padding=(0, 0, 0, 6))
        score_bar.grid(row=0, column=0, sticky="ew")
        for col_idx in range(4):
            score_bar.columnconfigure(col_idx, weight=1, uniform="d_score")

        self.lbl_scores: dict[str, tk.Label] = {}
        titles = (
            ("overall", "TỔNG ĐIỂM"),
            ("grammar", "NGỮ PHÁP"),
            ("vocabulary", "TỪ VỰNG"),
            ("coherence", "MẠCH LẠC"),
        )
        for idx, (key, label) in enumerate(titles):
            card = tk.Frame(score_bar, bg=COLOR_CARD_BG, highlightbackground=COLOR_BORDER, highlightthickness=1, padx=8, pady=6)
            card.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 4, 0))
            tk.Label(card, text=label, font=(FONT_FAMILY, 8, "bold"), bg=COLOR_CARD_BG, fg=COLOR_TEXT_MUTED).pack()
            val_lbl = tk.Label(card, text="—", font=FONT_SCORE_TRAIT if key != "overall" else (FONT_FAMILY, 19, "bold"), bg=COLOR_CARD_BG, fg=COLOR_TEXT_DARK)
            val_lbl.pack()
            self.lbl_scores[key] = val_lbl

        # Hàng 1: badge nguồn & biểu đồ 3 tiêu chí
        chart_card = tk.Frame(right, bg=COLOR_CARD_BG, highlightbackground=COLOR_BORDER, highlightthickness=1, padx=6, pady=4)
        chart_card.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        chart_card.columnconfigure(0, weight=1)

        info_line = tk.Frame(chart_card, bg=COLOR_CARD_BG)
        info_line.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 2))
        self.lbl_asap_info = tk.Label(info_line, text="", font=FONT_SMALL, bg=COLOR_CARD_BG, fg=COLOR_TEXT_MUTED)
        self.lbl_asap_info.pack(side=tk.LEFT)
        self.lbl_source_badge = tk.Label(info_line, text="", font=(FONT_FAMILY, 8, "bold"), fg="#FFFFFF", padx=8, pady=2)
        self.lbl_source_badge.pack(side=tk.RIGHT)

        self.chart = TraitScoreChart(chart_card, figsize=(5.2, 1.55), dpi=90)
        self.chart.grid(row=1, column=0, sticky="ew")

        # Khung cảnh báo + nhận xét
        fb_frame = tb.Labelframe(right, text="  Nhận xét tổng quan & 3 tiêu chí  ", padding=6)
        fb_frame.grid(row=2, column=0, sticky="nsew", pady=(0, 6))
        fb_frame.columnconfigure(0, weight=1)
        fb_frame.rowconfigure(1, weight=1)

        self.lbl_warning = tk.Label(
            fb_frame,
            text="",
            font=FONT_SMALL,
            bg=COLOR_WARN_BG,
            fg=COLOR_WARN_FG,
            anchor="w",
            justify=tk.LEFT,
            wraplength=540,
            padx=8,
            pady=4,
        )
        fb_text_wrap, self.txt_feedback = make_scrolled_text(fb_frame, height=8, readonly=True)
        configure_feedback_tags(self.txt_feedback)
        fb_text_wrap.grid(row=1, column=0, sticky="nsew")

        # Bảng gợi ý sửa lỗi
        sugg_frame = tb.Labelframe(right, text="  Bảng gợi ý sửa lỗi  ", padding=6)
        sugg_frame.grid(row=3, column=0, sticky="nsew")
        sugg_frame.columnconfigure(0, weight=1)
        sugg_frame.rowconfigure(0, weight=1)

        cols = ("criterion", "original", "suggested", "explanation")
        self.tree_sugg = tb.Treeview(sugg_frame, columns=cols, show="headings", height=5)
        self.tree_sugg.heading("criterion", text="Tiêu chí")
        self.tree_sugg.heading("original", text="Câu / cụm gốc")
        self.tree_sugg.heading("suggested", text="Đề xuất sửa")
        self.tree_sugg.heading("explanation", text="Giải thích")
        self.tree_sugg.column("criterion", width=85, anchor=tk.CENTER, stretch=False)
        self.tree_sugg.column("original", width=150, anchor=tk.W)
        self.tree_sugg.column("suggested", width=150, anchor=tk.W)
        self.tree_sugg.column("explanation", width=180, anchor=tk.W)

        vsb = tb.Scrollbar(sugg_frame, orient=tk.VERTICAL, command=self.tree_sugg.yview, bootstyle="round")
        self.tree_sugg.configure(yscrollcommand=vsb.set)
        self.tree_sugg.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.tree_sugg.bind("<<TreeviewSelect>>", self._on_select_suggestion)

        self.lbl_sugg_preview = tk.Label(
            sugg_frame,
            text="Chọn một dòng gợi ý để xem đầy đủ nội dung câu sửa và giải thích.",
            font=FONT_SMALL,
            fg=COLOR_TEXT_MUTED,
            bg="#F8F9F9",
            anchor="w",
            justify=tk.LEFT,
            wraplength=540,
            padx=6,
            pady=4,
        )
        self.lbl_sugg_preview.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        # Thanh nút đáy
        btn_row = tb.Frame(outer, padding=(0, 8, 0, 0))
        btn_row.grid(row=1, column=0, sticky="ew")

        self.btn_gemini = tb.Button(
            btn_row,
            text="✨ Tạo / Cập nhật giải thích Gemini",
            bootstyle="info",
            command=self._start_update_gemini,
        )
        self.btn_gemini.pack(side=tk.LEFT)

        self.lbl_action_status = tb.Label(btn_row, text="", font=FONT_SMALL, foreground=COLOR_TEXT_MUTED)
        self.lbl_action_status.pack(side=tk.LEFT, padx=(10, 0))

        tb.Button(btn_row, text="Đóng", bootstyle="secondary-outline", command=self._on_close).pack(side=tk.RIGHT)

    def _populate(self) -> None:
        rec = self.record
        ma_bai = str(rec.get("Ma_Bai") or "—")
        thoi_gian = str(rec.get("Thoi_Gian") or "—")
        ma_lo = str(rec.get("Ma_Lo") or "Don_Le")
        de_bai = str(rec.get("De_Bai") or "Tu_Do")
        dinh_dang = str(rec.get("Dinh_Dang") or "text").upper()
        so_tu = safe_int(rec.get("So_Tu"), 0)

        self.lbl_meta.configure(
            text=f"Mã: {ma_bai}  |  Lô: {ma_lo}  |  Đề: {de_bai}\nThời gian: {thoi_gian}  |  Định dạng: {dinh_dang}  |  Số từ: {so_tu}"
        )

        self.txt_essay.configure(state=tk.NORMAL)
        self.txt_essay.delete("1.0", tk.END)
        self.txt_essay.insert("1.0", str(rec.get("Noi_Dung_Bai_Luan") or ""))
        self.txt_essay.configure(state=tk.DISABLED)

        overall = safe_float(rec.get("Tong_Diem"))
        grammar = safe_float(rec.get("Diem_Ngu_Phap"))
        vocab = safe_float(rec.get("Diem_Tu_Vung"))
        coherence = safe_float(rec.get("Diem_Mach_Lac"))

        for key, val in (("overall", overall), ("grammar", grammar), ("vocabulary", vocab), ("coherence", coherence)):
            color, _ = score_color_and_band(val)
            self.lbl_scores[key].configure(text=f"{val:.1f}", fg=color)

        asap_str = str(rec.get("Diem_ASAP_Goc") or "-")
        _, band = score_color_and_band(overall)
        self.lbl_asap_info.configure(text=f"Xếp loại: {band}  ·  Điểm ASAP gốc: {asap_str}")

        fb = FeedbackResult.from_detail_json(
            str(rec.get("Chi_Tiet_JSON") or ""),
            source=str(rec.get("Nguon_Nhan_Xet") or SOURCE_FALLBACK),
            summary=str(rec.get("Nhan_Xet_Tong_Quan") or ""),
        )
        badge_bg = COLOR_SUCCESS if fb.source == SOURCE_GEMINI else COLOR_TEXT_MUTED
        self.lbl_source_badge.configure(text=fb.source, bg=badge_bg)

        self.chart.update_scores(grammar, vocab, coherence, overall=overall)

        if fb.warning:
            self.lbl_warning.configure(text=f"⚠ {fb.warning}")
            self.lbl_warning.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        else:
            self.lbl_warning.grid_forget()

        render_feedback_to_text(self.txt_feedback, fb, include_suggestions=False)

        for iid in self.tree_sugg.get_children():
            self.tree_sugg.delete(iid)
        self._suggestions_map.clear()

        for idx, item in enumerate(fb.suggestions, start=1):
            iid = f"s_{idx}"
            crit_vi = CRITERION_LABELS_VI.get(item.criterion, item.criterion)
            self.tree_sugg.insert("", tk.END, iid=iid, values=(crit_vi, item.original_text, item.suggested_text, item.explanation))
            self._suggestions_map[iid] = item

        if not fb.suggestions:
            self.lbl_sugg_preview.configure(
                text="Chưa có danh sách gợi ý sửa lỗi. Bấm '✨ Tạo / Cập nhật giải thích Gemini' bên dưới để phân tích chi tiết."
                if fb.source == SOURCE_FALLBACK
                else "Không có lỗi nổi bật nào được trích dẫn."
            )
        else:
            self.lbl_sugg_preview.configure(text=f"Có {len(fb.suggestions)} gợi ý sửa lỗi. Chọn một dòng để đọc đầy đủ.")

    def _on_select_suggestion(self, _event: tk.Event | None = None) -> None:
        sel = self.tree_sugg.selection()
        if not sel:
            return
        item = self._suggestions_map.get(sel[0])
        if item is None:
            return
        crit_vi = CRITERION_LABELS_VI.get(item.criterion, item.criterion)
        self.lbl_sugg_preview.configure(
            text=f"[{crit_vi}] \"{item.original_text}\"  →  \"{item.suggested_text}\"\nGiải thích: {item.explanation}",
            fg=COLOR_TEXT_DARK,
        )

    def _build_score_result_from_record(self) -> ScoreResult:
        de_bai = str(self.record.get("De_Bai") or "Tu_Do")
        asap_info = self.prompts_by_code.get(de_bai)
        asap_scale = f"{asap_info['raw_min']} - {asap_info['raw_max']}" if asap_info else None
        asap_raw: int | None = None
        asap_str = str(self.record.get("Diem_ASAP_Goc") or "-")
        if "/" in asap_str:
            head = asap_str.split("/", 1)[0].strip()
            if head.isdigit():
                asap_raw = int(head)
        return ScoreResult(
            overall=safe_float(self.record.get("Tong_Diem")),
            grammar=safe_float(self.record.get("Diem_Ngu_Phap")),
            vocabulary=safe_float(self.record.get("Diem_Tu_Vung")),
            coherence=safe_float(self.record.get("Diem_Mach_Lac")),
            asap_raw_score=asap_raw,
            asap_scale=asap_scale,
            inference_time_ms=0,
            device_used="LOCAL",
        )

    def _start_update_gemini(self) -> None:
        if self._updating_gemini:
            return
        essay_text = str(self.record.get("Noi_Dung_Bai_Luan") or "").strip()
        if not essay_text:
            messagebox.showwarning("Thiếu nội dung", "Không có nội dung bài luận để gửi tới Gemini AI.", parent=self)
            return

        de_bai = str(self.record.get("De_Bai") or "Tu_Do")
        prompt_info = self.prompts_by_code.get(de_bai)
        prompt_text = str(prompt_info["prompt_text"]) if prompt_info else DEFAULT_PROMPT_TEXT
        scores = self._build_score_result_from_record()
        ma_bai = str(self.record.get("Ma_Bai") or "")

        self._updating_gemini = True
        self.btn_gemini.configure(state=tk.DISABLED)
        self.lbl_action_status.configure(text="⏳ Đang gọi Gemini AI (tối đa 15 giây)...", foreground=COLOR_INFO)

        def _worker() -> None:
            new_fb = self.feedback_engine.generate(prompt_text, essay_text, scores, use_gemini=True)
            save_err: str | None = None
            if ma_bai and new_fb.source == SOURCE_GEMINI:
                try:
                    db.update_feedback(ma_bai, new_fb, csv_path=self.csv_path)
                except (PermissionError, KeyError) as exc:
                    save_err = str(exc)
            self._ui(self._finish_update_gemini, new_fb, save_err)

        threading.Thread(target=_worker, daemon=True, name="aes-detail-gemini").start()

    def _finish_update_gemini(self, new_fb: FeedbackResult, save_err: str | None) -> None:
        self._updating_gemini = False
        self.btn_gemini.configure(state=tk.NORMAL)

        if new_fb.source != SOURCE_GEMINI:
            msg = new_fb.warning or "Không thể kết nối Gemini AI."
            self.lbl_action_status.configure(text="⚠ Không gọi được Gemini AI.", foreground=COLOR_WARNING)
            messagebox.showwarning("Không thể cập nhật Gemini", msg, parent=self)
            return

        self.record["Nguon_Nhan_Xet"] = new_fb.source
        self.record["Nhan_Xet_Tong_Quan"] = new_fb.summary
        self.record["Chi_Tiet_JSON"] = new_fb.to_detail_json()
        self._populate()

        if save_err:
            self.lbl_action_status.configure(text="⚠ Đã tạo nhận xét nhưng chưa lưu được CSV.", foreground=COLOR_WARNING)
            messagebox.showwarning("Chưa lưu được vào CSV", save_err, parent=self)
            return

        self.lbl_action_status.configure(text="✅ Đã cập nhật và lưu vào ketqua_chamdiem.csv.", foreground=COLOR_SUCCESS)
        if self.on_record_updated is not None:
            self.on_record_updated(dict(self.record))


# =============================================================================
# 4. ỨNG DỤNG CHÍNH 4 TAB (ttkbootstrap) — T5.1, T5.2, T5.4, T5.6, T5.7
# =============================================================================

class AESApplication:
    """Điều phối cửa sổ chính 4 Tab và toàn bộ worker thread nền của ứng dụng AES."""

    def __init__(
        self,
        root: tb.Window,
        csv_path: str | Path | None = None,
        env_path: str | Path | None = None,
        model_dir: str | None = None,
        prompts_path: str | Path | None = None,
        auto_load_model: bool = True,
        suppress_startup_dialog: bool = False,
        batch_gemini_delay: float = BATCH_GEMINI_DELAY_SECONDS,
    ) -> None:
        self.root = root
        self.csv_path = Path(csv_path) if csv_path is not None else (PROJECT_ROOT / db.DEFAULT_CSV_PATH)
        self.env_path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        self.prompts_path = Path(prompts_path) if prompts_path is not None else PROMPTS_JSON_PATH
        self.suppress_startup_dialog = suppress_startup_dialog
        self.batch_gemini_delay = max(0.0, float(batch_gemini_delay))

        self._load_env_file(override=False)

        resolved_model_dir = (model_dir or os.getenv("MODEL_DIR") or DEFAULT_MODEL_DIR).strip() or DEFAULT_MODEL_DIR
        self.prompts = load_asap_prompts(self.prompts_path)
        self.prompts_by_code: dict[str, dict[str, Any]] = {str(p["code"]): p for p in self.prompts}
        self.prompt_choice_map: dict[str, dict[str, Any]] = {format_prompt_choice(p): p for p in self.prompts}
        self.prompt_choices: list[str] = list(self.prompt_choice_map.keys()) + [FREE_PROMPT_LABEL]

        self.scorer = EssayScorer(model_dir=resolved_model_dir, prompts_json_path=self.prompts_path)
        self.feedback_engine = FeedbackEngine(env_path=self.env_path)

        # Trạng thái đồng bộ đa luồng
        self._is_closing = False
        self._ui_queue: queue.SimpleQueue[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]] = queue.SimpleQueue()
        self._poll_after_id: str | None = None
        self._scorer_lock = threading.Lock()
        self._model_loading = False
        self._single_running = False
        self._batch_running = False
        self._batch_stop_event = threading.Event()
        self._word_count_after_id: str | None = None

        # Trạng thái dữ liệu Tab 1
        self._single_source_format = "text"
        self._unsaved_single_record: dict[str, Any] | None = None

        # Trạng thái dữ liệu Tab 2
        self._batch_files: list[Path] = []
        self._batch_records: dict[str, dict[str, Any]] = {}  # iid -> record 16 cột (chỉ các dòng chấm được)
        self._batch_errors: dict[str, str] = {}              # iid -> thông báo lỗi đầy đủ
        self._current_batch_id = ""
        self._batch_stats = {"ok": 0, "err": 0, "scores": []}

        # Trạng thái dữ liệu Tab 3
        self._history_df = pd.DataFrame(columns=db.CSV_COLUMNS)
        self._filtered_history_df = pd.DataFrame(columns=db.CSV_COLUMNS)
        self._history_records_by_id: dict[str, dict[str, Any]] = {}

        # Khởi tạo CSV nếu chưa có
        try:
            db.create_database(self.csv_path)
        except PermissionError as exc:
            if not self.suppress_startup_dialog:
                self.root.after(150, lambda msg=str(exc): messagebox.showwarning("Cảnh báo tệp CSV", msg, parent=self.root))

        self._configure_root()
        self._build_layout()
        self._refresh_settings_model_info()
        self._refresh_gemini_status()
        self.refresh_history()
        self._poll_after_id = self.root.after(20, self._poll_ui_queue)

        if auto_load_model:
            self.root.after(60, self.start_model_load)

    def _load_env_file(self, override: bool = False) -> None:
        try:
            from dotenv import load_dotenv

            if self.env_path.is_file():
                load_dotenv(dotenv_path=self.env_path, override=override)
            elif not override:
                load_dotenv(override=False)
        except ImportError:
            pass

    def _ui(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Đẩy callback vào hàng đợi an toàn (worker thread không chạm trực tiếp vào Tk)."""
        if not self._is_closing:
            self._ui_queue.put((fn, args, kwargs))

    def _poll_ui_queue(self) -> None:
        """Rút và thực thi các callback từ worker trên luồng giao diện chính qua `root.after()`."""
        while not self._is_closing:
            try:
                fn, args, kwargs = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if self.root.winfo_exists():
                    fn(*args, **kwargs)
            except tk.TclError:
                pass
        if not self._is_closing:
            try:
                if self.root.winfo_exists():
                    self._poll_after_id = self.root.after(20, self._poll_ui_queue)
            except tk.TclError:
                pass

    def _configure_root(self) -> None:
        self.root.title("AES — Hệ thống Tự động Chấm điểm Bài luận Tiếng Anh")
        self.root.minsize(980, 620)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        style = self.root.style
        style.configure("TNotebook.Tab", font=FONT_BODY_BOLD, padding=(14, 7))
        style.configure("Treeview", font=FONT_SMALL, rowheight=26)
        style.configure("Treeview.Heading", font=FONT_SMALL_BOLD)

    def _on_close(self) -> None:
        self._is_closing = True
        self._batch_stop_event.set()
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        if self._word_count_after_id is not None:
            try:
                self.root.after_cancel(self._word_count_after_id)
            except tk.TclError:
                pass
            self._word_count_after_id = None
        try:
            self.scorer.unload()
        except Exception:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    # -------------------------------------------------------------------------
    # KHUNG TỔNG THỂ: HEADER + NOTEBOOK 4 TAB + STATUS BAR (T5.1)
    # -------------------------------------------------------------------------

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        # Header bar
        header = tk.Frame(self.root, bg=COLOR_HEADER_BG, padx=16, pady=10)
        header.grid(row=0, column=0, sticky="ew")

        title_box = tk.Frame(header, bg=COLOR_HEADER_BG)
        title_box.pack(side=tk.LEFT)
        tk.Label(
            title_box,
            text="Hệ thống Chấm điểm Bài luận Tiếng Anh (AES)",
            font=FONT_TITLE,
            bg=COLOR_HEADER_BG,
            fg=COLOR_HEADER_FG,
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="DeBERTa-v3 Multi-Task · ONNX INT8 Cục bộ · Giải thích Gemini AI (Score-grounded)",
            font=FONT_SUBTITLE,
            bg=COLOR_HEADER_BG,
            fg=COLOR_HEADER_MUTED,
        ).pack(anchor="w")

        self.lbl_header_badge = tk.Label(
            header,
            text="⏳ Đang nạp AI...",
            font=FONT_SMALL_BOLD,
            bg="#34495E",
            fg="#FFFFFF",
            padx=12,
            pady=5,
        )
        self.lbl_header_badge.pack(side=tk.RIGHT)

        # Notebook 4 Tab
        self.notebook = tb.Notebook(self.root, padding=(10, 8, 10, 4))
        self.notebook.grid(row=1, column=0, sticky="nsew")

        self.tab_single = tb.Frame(self.notebook, padding=10)
        self.tab_batch = tb.Frame(self.notebook, padding=10)
        self.tab_history = tb.Frame(self.notebook, padding=10)
        self.tab_settings = tb.Frame(self.notebook, padding=12)

        self.notebook.add(self.tab_single, text="📝 Chấm bài đơn lẻ")
        self.notebook.add(self.tab_batch, text="📚 Chấm hàng loạt")
        self.notebook.add(self.tab_history, text="📊 Lịch sử & Xuất CSV")
        self.notebook.add(self.tab_settings, text="⚙️ Cài đặt & Hệ thống")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self._build_tab_single()
        self._build_tab_batch()
        self._build_tab_history()
        self._build_tab_settings()

        # Thanh trạng thái dưới đáy
        tb.Separator(self.root, orient=tk.HORIZONTAL).grid(row=2, column=0, sticky="ew")
        status_bar = tb.Frame(self.root, padding=(12, 5))
        status_bar.grid(row=3, column=0, sticky="ew")
        status_bar.columnconfigure(1, weight=1)

        self.lbl_status_model = tb.Label(status_bar, text="⏳ Đang nạp mô hình AI...", font=FONT_SMALL_BOLD, foreground=COLOR_INFO)
        self.lbl_status_model.grid(row=0, column=0, sticky="w")

        self.lbl_status_msg = tb.Label(status_bar, text="", font=FONT_SMALL, foreground=COLOR_TEXT_MUTED)
        self.lbl_status_msg.grid(row=0, column=1, sticky="w", padx=(18, 18))

        self.lbl_status_gemini = tb.Label(status_bar, text="", font=FONT_SMALL, foreground=COLOR_TEXT_MUTED)
        self.lbl_status_gemini.grid(row=0, column=2, sticky="e")

    def _on_tab_changed(self, _event: tk.Event | None = None) -> None:
        current = self.notebook.select()
        if current == str(self.tab_history):
            self.refresh_history()
        elif current == str(self.tab_settings):
            self._refresh_settings_model_info()

    # -------------------------------------------------------------------------
    # NẠP MÔ HÌNH AI TRÊN LUỒNG NỀN (T5.1)
    # -------------------------------------------------------------------------

    def start_model_load(self, new_model_dir: str | None = None) -> None:
        """Nạp (hoặc nạp lại) mô hình DeBERTa-v3 trên `threading.Thread(daemon=True)`."""
        if self._model_loading:
            return
        if self._single_running or self._batch_running:
            messagebox.showinfo(
                "Đang chấm bài",
                "Vui lòng đợi tác vụ chấm bài hiện tại hoàn tất trước khi nạp lại mô hình.",
                parent=self.root,
            )
            return

        if new_model_dir is not None and new_model_dir.strip():
            self.scorer.model_dir = new_model_dir.strip()

        self._model_loading = True
        self._set_model_status("loading", "⏳ Đang nạp mô hình AI...")
        self._update_action_buttons()
        if hasattr(self, "btn_reload_model"):
            self.btn_reload_model.configure(state=tk.DISABLED)

        def _worker() -> None:
            try:
                with self._scorer_lock:
                    self.scorer.load()
                info = self.scorer.get_model_info()
                self._ui(self._on_model_loaded, True, info, None)
            except Exception as exc:
                self._ui(self._on_model_loaded, False, self.scorer.get_model_info(), exc)

        threading.Thread(target=_worker, daemon=True, name="aes-model-loader").start()

    def _on_model_loaded(self, success: bool, info: dict[str, Any], error: Exception | None) -> None:
        self._model_loading = False
        if hasattr(self, "btn_reload_model"):
            self.btn_reload_model.configure(state=tk.NORMAL)

        if success:
            device = info.get("device_used", "ONNX-CPU")
            self._set_model_status("ready", f"✅ Sẵn sàng ({device})")
            self.lbl_status_msg.configure(text=f"Đã nạp trọng số từ: {info.get('model_dir')}")
        else:
            self._set_model_status("error", "⚠️ Chưa có trọng số mô hình")
            err_msg = str(error) if error else "Không thể nạp mô hình."
            self.lbl_status_msg.configure(text="Mở Tab Cài đặt để kiểm tra đường dẫn trọng số.")
            if not self.suppress_startup_dialog:
                messagebox.showwarning("Chưa nạp được mô hình AI", err_msg, parent=self.root)

        self._update_action_buttons()
        self._refresh_settings_model_info()

    def _set_model_status(self, state: str, text: str) -> None:
        if state == "ready":
            fg, bg = COLOR_SUCCESS, "#16A085"
        elif state == "loading":
            fg, bg = COLOR_INFO, "#2980B9"
        else:
            fg, bg = COLOR_WARNING, "#D68910"
        self.lbl_status_model.configure(text=text, foreground=fg)
        self.lbl_header_badge.configure(text=text, bg=bg)

    def _refresh_gemini_status(self) -> None:
        if self.feedback_engine.has_api_key():
            self.lbl_status_gemini.configure(
                text=f"✨ Gemini AI: Sẵn sàng ({self.feedback_engine.model_name})",
                foreground=COLOR_SUCCESS,
            )
        else:
            self.lbl_status_gemini.configure(
                text="🔌 Gemini AI: Chưa có API key (Local Fallback)",
                foreground=COLOR_TEXT_MUTED,
            )

    def _update_action_buttons(self) -> None:
        can_score = self.scorer.is_loaded and not self._model_loading and not self._single_running and not self._batch_running
        if hasattr(self, "btn_single_score"):
            self.btn_single_score.configure(state=tk.NORMAL if can_score else tk.DISABLED)
        if hasattr(self, "btn_batch_start"):
            has_files = len(self._batch_files) > 0
            self.btn_batch_start.configure(state=tk.NORMAL if (can_score and has_files) else tk.DISABLED)
        if hasattr(self, "btn_batch_stop"):
            self.btn_batch_stop.configure(state=tk.NORMAL if self._batch_running else tk.DISABLED)

    # -------------------------------------------------------------------------
    # TAB 1 — CHẤM BÀI ĐƠN LẺ (T5.2 & T5.3)
    # -------------------------------------------------------------------------

    def _build_tab_single(self) -> None:
        self.tab_single.columnconfigure(0, weight=1)
        self.tab_single.rowconfigure(0, weight=1)

        paned = tb.Panedwindow(self.tab_single, orient=tk.HORIZONTAL)
        paned.grid(row=0, column=0, sticky="nsew")

        # === Khung trái: Đầu vào ===
        left = tb.Labelframe(paned, text="  Đầu vào bài luận  ", padding=10)
        left.columnconfigure(1, weight=1)
        left.rowconfigure(4, weight=1)
        paned.add(left, weight=1)

        # Hàng 0: Chọn đề bài
        tb.Label(left, text="Đề bài:", font=FONT_SMALL_BOLD).grid(row=0, column=0, sticky="w", padx=(0, 8), pady=(0, 6))
        self.var_single_prompt_choice = tk.StringVar(value=self.prompt_choices[0] if self.prompt_choices else FREE_PROMPT_LABEL)
        self.cmb_single_prompt = tb.Combobox(
            left,
            textvariable=self.var_single_prompt_choice,
            values=self.prompt_choices,
            state="readonly",
            font=FONT_SMALL,
        )
        self.cmb_single_prompt.grid(row=0, column=1, sticky="ew", pady=(0, 6))
        self.cmb_single_prompt.bind("<<ComboboxSelected>>", self._on_single_prompt_changed)

        self.btn_view_prompt = tb.Button(
            left,
            text="👁 Xem đề",
            bootstyle="secondary-outline",
            command=lambda: self._show_prompt_popup(self.var_single_prompt_choice.get(), self.var_single_custom_prompt.get()),
        )
        self.btn_view_prompt.grid(row=0, column=2, padx=(6, 0), pady=(0, 6))

        # Hàng 1: Ô nhập đề bài tự do (chỉ hiện khi chọn Đề tự do)
        self.lbl_single_custom = tb.Label(left, text="Đề tự do:", font=FONT_SMALL_BOLD)
        self.var_single_custom_prompt = tk.StringVar()
        self.ent_single_custom = tb.Entry(left, textvariable=self.var_single_custom_prompt, font=FONT_SMALL)

        # Hàng 2: Tên học sinh / bài & nút mở file
        tb.Label(left, text="Tên bài / HS:", font=FONT_SMALL_BOLD).grid(row=2, column=0, sticky="w", padx=(0, 8), pady=(0, 6))
        self.var_single_title = tk.StringVar()
        tb.Entry(left, textvariable=self.var_single_title, font=FONT_SMALL).grid(row=2, column=1, sticky="ew", pady=(0, 6))

        file_btns = tb.Frame(left)
        file_btns.grid(row=2, column=2, padx=(6, 0), pady=(0, 6))
        tb.Button(file_btns, text="📂 Mở file", bootstyle="info-outline", command=self._single_open_file).pack(side=tk.LEFT)
        tb.Button(file_btns, text="Xóa", bootstyle="secondary-outline", command=self._single_clear).pack(side=tk.LEFT, padx=(4, 0))

        # Hàng 3: Nhãn nguồn & đếm từ
        stat_bar = tb.Frame(left)
        stat_bar.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        self.lbl_single_source = tb.Label(stat_bar, text="Nguồn: Nhập trực tiếp", font=FONT_SMALL, foreground=COLOR_TEXT_MUTED)
        self.lbl_single_source.pack(side=tk.LEFT)
        self.lbl_single_wordcount = tb.Label(stat_bar, text="0 từ · 0 câu · TTR: 0.000", font=FONT_SMALL_BOLD, foreground=COLOR_INFO)
        self.lbl_single_wordcount.pack(side=tk.RIGHT)

        # Hàng 4: Khung nhập bài luận
        essay_wrap, self.txt_single_essay = make_scrolled_text(left, height=16, readonly=False)
        essay_wrap.grid(row=4, column=0, columnspan=3, sticky="nsew", pady=(0, 8))
        self.txt_single_essay.bind("<<Modified>>", self._on_single_text_modified)

        # Hàng 5: Công tắc Gemini + nút Chấm bài
        action_bar = tb.Frame(left)
        action_bar.grid(row=5, column=0, columnspan=3, sticky="ew")

        default_llm = (os.getenv("ENABLE_LLM_DEFAULT", "true").strip().lower() != "false")
        self.var_single_use_gemini = tk.BooleanVar(value=default_llm)
        tb.Checkbutton(
            action_bar,
            text="✨ Sinh giải thích chi tiết (Gemini AI)",
            variable=self.var_single_use_gemini,
            bootstyle="success-round-toggle",
        ).pack(side=tk.LEFT)

        self.btn_single_score = tb.Button(
            action_bar,
            text="▶ Chấm bài",
            bootstyle="primary",
            command=self._start_single_score,
            state=tk.DISABLED,
        )
        self.btn_single_score.pack(side=tk.RIGHT)

        self.pb_single = tb.Progressbar(action_bar, mode="indeterminate", length=90, bootstyle="info-striped")

        self._on_single_prompt_changed()

        # === Khung phải: Kết quả ===
        right = tb.Frame(paned, padding=(8, 0, 0, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)
        paned.add(right, weight=1)

        # Thẻ điểm tổng + 3 tiêu chí
        score_card = tk.Frame(right, bg=COLOR_CARD_BG, highlightbackground=COLOR_BORDER, highlightthickness=1, padx=12, pady=10)
        score_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        score_card.columnconfigure(1, weight=1)

        ov_box = tk.Frame(score_card, bg=COLOR_CARD_BG, padx=6)
        ov_box.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        tk.Label(ov_box, text="ĐIỂM TỔNG", font=(FONT_FAMILY, 8, "bold"), bg=COLOR_CARD_BG, fg=COLOR_TEXT_MUTED).pack()
        ov_num_row = tk.Frame(ov_box, bg=COLOR_CARD_BG)
        ov_num_row.pack()
        self.lbl_s_overall = tk.Label(ov_num_row, text="—", font=FONT_SCORE_BIG, bg=COLOR_CARD_BG, fg=COLOR_TEXT_DARK)
        self.lbl_s_overall.pack(side=tk.LEFT)
        tk.Label(ov_num_row, text="/10", font=FONT_SECTION, bg=COLOR_CARD_BG, fg=COLOR_TEXT_MUTED).pack(side=tk.LEFT, anchor="s", pady=(0, 6))
        self.lbl_s_band = tk.Label(ov_box, text="Chưa chấm", font=(FONT_FAMILY, 8, "bold"), bg=COLOR_TRACK_BG, fg=COLOR_TEXT_MUTED, padx=8, pady=2)
        self.lbl_s_band.pack(pady=(2, 0))

        traits_box = tk.Frame(score_card, bg=COLOR_CARD_BG)
        traits_box.grid(row=0, column=1, sticky="nsew")
        for c in range(3):
            traits_box.columnconfigure(c, weight=1, uniform="s_trait")

        self.lbl_s_traits: dict[str, tk.Label] = {}
        for idx, (key, label) in enumerate((("grammar", "NGỮ PHÁP"), ("vocabulary", "TỪ VỰNG"), ("coherence", "MẠCH LẠC"))):
            mini = tk.Frame(traits_box, bg="#F8F9F9", highlightbackground=COLOR_BORDER, highlightthickness=1, padx=6, pady=6)
            mini.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 5, 0))
            tk.Label(mini, text=label, font=(FONT_FAMILY, 8, "bold"), bg="#F8F9F9", fg=COLOR_TEXT_MUTED).pack()
            lbl = tk.Label(mini, text="—", font=FONT_SCORE_TRAIT, bg="#F8F9F9", fg=COLOR_TEXT_DARK)
            lbl.pack()
            self.lbl_s_traits[key] = lbl

        meta_strip = tk.Frame(traits_box, bg=COLOR_CARD_BG)
        meta_strip.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.lbl_s_meta = tk.Label(meta_strip, text="Thang ASAP gốc: —  ·  Thời gian: —", font=FONT_SMALL, bg=COLOR_CARD_BG, fg=COLOR_TEXT_MUTED)
        self.lbl_s_meta.pack(side=tk.LEFT)
        self.lbl_s_fb_badge = tk.Label(meta_strip, text="—", font=(FONT_FAMILY, 8, "bold"), bg=COLOR_TRACK_BG, fg=COLOR_TEXT_MUTED, padx=8, pady=2)
        self.lbl_s_fb_badge.pack(side=tk.RIGHT)

        # Biểu đồ 3 tiêu chí (T5.3)
        chart_wrap = tk.Frame(right, bg=COLOR_CARD_BG, highlightbackground=COLOR_BORDER, highlightthickness=1, padx=6, pady=4)
        chart_wrap.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        chart_wrap.columnconfigure(0, weight=1)
        self.single_chart = TraitScoreChart(chart_wrap, figsize=(4.8, 1.75), dpi=92)
        self.single_chart.grid(row=0, column=0, sticky="ew")

        # Khung nhận xét & gợi ý sửa lỗi
        fb_box = tb.Labelframe(right, text="  Nhận xét & Gợi ý sửa lỗi  ", padding=6)
        fb_box.grid(row=2, column=0, sticky="nsew")
        fb_box.columnconfigure(0, weight=1)
        fb_box.rowconfigure(2, weight=1)

        self.lbl_s_warning = tk.Label(
            fb_box,
            text="",
            font=FONT_SMALL,
            bg=COLOR_WARN_BG,
            fg=COLOR_WARN_FG,
            anchor="w",
            justify=tk.LEFT,
            wraplength=490,
            padx=8,
            pady=4,
        )
        self.btn_retry_save_single = tb.Button(
            fb_box,
            text="💾 Lưu lại kết quả vào CSV",
            bootstyle="warning",
            command=self._retry_save_single,
        )

        fb_wrap, self.txt_single_feedback = make_scrolled_text(fb_box, height=10, readonly=True)
        configure_feedback_tags(self.txt_single_feedback)
        fb_wrap.grid(row=2, column=0, sticky="nsew")
        self._reset_single_feedback_placeholder()

    def _reset_single_feedback_placeholder(self) -> None:
        self.txt_single_feedback.configure(state=tk.NORMAL)
        self.txt_single_feedback.delete("1.0", tk.END)
        self.txt_single_feedback.insert(
            "1.0",
            "Chọn đề bài, nhập hoặc mở một tệp bài luận (.txt, .docx, .pdf) ở khung bên trái, "
            "sau đó bấm '▶ Chấm bài' để xem điểm chi tiết và nhận xét.",
            "muted",
        )
        self.txt_single_feedback.configure(state=tk.DISABLED)

    def _on_single_prompt_changed(self, _event: tk.Event | None = None) -> None:
        is_free = self.var_single_prompt_choice.get() == FREE_PROMPT_LABEL
        if is_free:
            self.lbl_single_custom.grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(0, 6))
            self.ent_single_custom.grid(row=1, column=1, columnspan=2, sticky="ew", pady=(0, 6))
        else:
            self.lbl_single_custom.grid_forget()
            self.ent_single_custom.grid_forget()

    def _show_prompt_popup(self, choice: str, custom_text: str) -> None:
        item = self.prompt_choice_map.get(choice)
        if item is not None:
            info = (
                f"Mã đề: {item['code']}  |  Thể loại: {item.get('genre', '—')}  |  Khối lớp: {item.get('grade_level', '—')}\n"
                f"Thang điểm gốc ASAP: {item['raw_min']} – {item['raw_max']}\n\n"
                f"{item['prompt_text']}"
            )
            messagebox.showinfo(str(item["title"]), info, parent=self.root)
        else:
            body = custom_text.strip() or f"(Chưa nhập — mặc định sử dụng: '{DEFAULT_PROMPT_TEXT}')"
            messagebox.showinfo("Đề bài tự do", body, parent=self.root)

    def _resolve_prompt_selection(self, choice: str, custom_text: str) -> tuple[str, str, int | None]:
        item = self.prompt_choice_map.get(choice)
        if item is not None:
            return str(item["code"]), str(item["prompt_text"]), int(item["asap_set_id"])
        clean_custom = (custom_text or "").strip() or DEFAULT_PROMPT_TEXT
        return "Tu_Do", clean_custom, None

    def _on_single_text_modified(self, _event: tk.Event | None = None) -> None:
        if not self.txt_single_essay.edit_modified():
            return
        self.txt_single_essay.edit_modified(False)
        if self._word_count_after_id is not None:
            try:
                self.root.after_cancel(self._word_count_after_id)
            except tk.TclError:
                pass
        self._word_count_after_id = self.root.after(80, self._update_single_wordcount)

    def _update_single_wordcount(self) -> None:
        self._word_count_after_id = None
        content = self.txt_single_essay.get("1.0", tk.END)
        stats = compute_text_stats(content)
        self.lbl_single_wordcount.configure(
            text=f"{stats['word_count']} từ · {stats['sentence_count']} câu · TTR: {stats['type_token_ratio']:.3f}"
        )

    def _single_open_file(self) -> None:
        path_str = filedialog.askopenfilename(
            title="Chọn tệp bài luận",
            filetypes=[
                ("Tệp bài luận", "*.txt *.docx *.pdf"),
                ("Văn bản thuần (*.txt)", "*.txt"),
                ("Word (*.docx)", "*.docx"),
                ("PDF (*.pdf)", "*.pdf"),
            ],
            parent=self.root,
        )
        if not path_str:
            return
        try:
            parsed = extract_text_from_file(path_str)
        except FileParseError as exc:
            messagebox.showerror("Không thể đọc tệp", str(exc), parent=self.root)
            return

        self.txt_single_essay.delete("1.0", tk.END)
        self.txt_single_essay.insert("1.0", parsed.text)
        self.txt_single_essay.edit_modified(False)
        self._single_source_format = parsed.source_format
        self.var_single_title.set(parsed.filename)
        self.lbl_single_source.configure(text=f"Nguồn: {parsed.filename} ({parsed.source_format.upper()})")
        self._update_single_wordcount()

    def _single_clear(self) -> None:
        self.txt_single_essay.delete("1.0", tk.END)
        self.txt_single_essay.edit_modified(False)
        self.var_single_title.set("")
        self._single_source_format = "text"
        self.lbl_single_source.configure(text="Nguồn: Nhập trực tiếp")
        self._update_single_wordcount()

    def _start_single_score(self) -> None:
        if self._single_running or self._batch_running:
            return
        if not self.scorer.is_loaded:
            messagebox.showwarning(
                "Chưa có mô hình AI",
                "Mô hình DeBERTa-v3 chưa được nạp. Vui lòng kiểm tra Tab Cài đặt.",
                parent=self.root,
            )
            return

        raw_text = self.txt_single_essay.get("1.0", tk.END)
        essay_text = normalize_text(raw_text)
        if not essay_text:
            messagebox.showwarning("Bài luận rỗng", "Vui lòng nhập hoặc mở một bài luận trước khi chấm.", parent=self.root)
            return

        stats = compute_text_stats(essay_text)
        if int(stats["word_count"]) == 0:
            messagebox.showwarning("Bài luận không hợp lệ", "Bài luận không chứa từ ngữ hợp lệ để chấm điểm.", parent=self.root)
            return

        de_bai_code, prompt_text, asap_set_id = self._resolve_prompt_selection(
            self.var_single_prompt_choice.get(),
            self.var_single_custom_prompt.get(),
        )
        title = self.var_single_title.get().strip() or f"Bai_Luan_{datetime.now().strftime('%H%M%S')}"
        source_fmt = self._single_source_format
        use_gemini = bool(self.var_single_use_gemini.get())
        word_count = int(stats["word_count"])

        self._single_running = True
        self._unsaved_single_record = None
        self.btn_retry_save_single.grid_forget()
        self.lbl_s_warning.grid_forget()
        self._update_action_buttons()
        self.pb_single.pack(side=tk.RIGHT, padx=(0, 8))
        self.pb_single.start(12)
        self.lbl_status_msg.configure(text=f"Đang chấm '{title}'...")

        def _worker() -> None:
            try:
                with self._scorer_lock:
                    scores = self.scorer.predict(essay_text, prompt_text=prompt_text, asap_set_id=asap_set_id)
            except (ModelNotLoadedError, ValueError, RuntimeError) as exc:
                self._ui(self._finish_single_error, str(exc))
                return

            if use_gemini:
                self._ui(self.lbl_status_msg.configure, text="Đang sinh nhận xét chi tiết từ Gemini AI...")
            feedback = self.feedback_engine.generate(prompt_text, essay_text, scores, use_gemini=use_gemini)

            record = db.build_record(
                ten_bai_hoac_file=title,
                dinh_dang=source_fmt,
                de_bai=de_bai_code,
                so_tu=word_count,
                scores=scores,
                feedback=feedback,
                noi_dung_bai_luan=essay_text,
                ma_lo="Don_Le",
            )
            save_error: str | None = None
            try:
                ma_bai = db.save_result(record, csv_path=self.csv_path)
                record["Ma_Bai"] = ma_bai
            except PermissionError as exc:
                save_error = str(exc)

            self._ui(self._finish_single_success, scores, feedback, record, save_error, essay_text)

        threading.Thread(target=_worker, daemon=True, name="aes-single-score").start()

    def _finish_single_error(self, error_msg: str) -> None:
        self._single_running = False
        self.pb_single.stop()
        self.pb_single.pack_forget()
        self._update_action_buttons()
        self.lbl_status_msg.configure(text="Chấm bài thất bại.")
        messagebox.showerror("Lỗi chấm bài", error_msg, parent=self.root)

    def _finish_single_success(
        self,
        scores: ScoreResult,
        feedback: FeedbackResult,
        record: dict[str, Any],
        save_error: str | None,
        essay_text: str,
    ) -> None:
        self._single_running = False
        self.pb_single.stop()
        self.pb_single.pack_forget()
        self._update_action_buttons()

        ov_color, band_label = score_color_and_band(scores.overall)
        self.lbl_s_overall.configure(text=f"{scores.overall:.1f}", fg=ov_color)
        self.lbl_s_band.configure(text=band_label, bg=ov_color, fg="#FFFFFF")

        for key, val in (("grammar", scores.grammar), ("vocabulary", scores.vocabulary), ("coherence", scores.coherence)):
            c, _ = score_color_and_band(val)
            self.lbl_s_traits[key].configure(text=f"{val:.1f}", fg=c)

        asap_text = (
            f"{scores.format_asap_score()} ({scores.asap_scale})"
            if scores.asap_raw_score is not None and scores.asap_scale
            else "Đề tự do (-)"
        )
        self.lbl_s_meta.configure(text=f"ASAP: {asap_text}  ·  {scores.inference_time_ms} ms  ·  {scores.device_used}")

        badge_bg = COLOR_SUCCESS if feedback.source == SOURCE_GEMINI else COLOR_TEXT_MUTED
        self.lbl_s_fb_badge.configure(text=feedback.source, bg=badge_bg, fg="#FFFFFF")

        self.single_chart.update_scores(scores.grammar, scores.vocabulary, scores.coherence, overall=scores.overall)

        warns: list[str] = []
        if feedback.warning:
            warns.append(feedback.warning)
        else:
            warns.extend(check_essay_warnings(essay_text))
        if warns:
            self.lbl_s_warning.configure(text="⚠ " + " | ".join(warns))
            self.lbl_s_warning.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        else:
            self.lbl_s_warning.grid_forget()

        render_feedback_to_text(self.txt_single_feedback, feedback, include_suggestions=True)

        if save_error:
            self._unsaved_single_record = record
            self.btn_retry_save_single.grid(row=1, column=0, sticky="w", pady=(0, 4))
            self.lbl_status_msg.configure(text="⚠ Đã chấm xong nhưng chưa lưu được vào CSV (Excel đang mở).")
            messagebox.showwarning("Chưa lưu được kết quả", save_error, parent=self.root)
        else:
            self._unsaved_single_record = None
            self.btn_retry_save_single.grid_forget()
            self.lbl_status_msg.configure(text=f"✅ Đã chấm và lưu bài '{record['Ten_Bai_Hoac_File']}' ({record['Ma_Bai']}).")
            self.refresh_history()

    def _retry_save_single(self) -> None:
        if not self._unsaved_single_record:
            return
        try:
            ma_bai = db.save_result(self._unsaved_single_record, csv_path=self.csv_path)
            self._unsaved_single_record["Ma_Bai"] = ma_bai
        except PermissionError as exc:
            messagebox.showwarning("Vẫn chưa lưu được", str(exc), parent=self.root)
            return
        self._unsaved_single_record = None
        self.btn_retry_save_single.grid_forget()
        self.lbl_status_msg.configure(text=f"✅ Đã lưu lại kết quả ({ma_bai}) vào ketqua_chamdiem.csv.")
        self.refresh_history()
        messagebox.showinfo("Lưu thành công", f"Đã lưu kết quả ({ma_bai}) vào {self.csv_path.name}.", parent=self.root)

    # -------------------------------------------------------------------------
    # TAB 2 — CHẤM HÀNG LOẠT (T5.4)
    # -------------------------------------------------------------------------

    def _build_tab_batch(self) -> None:
        self.tab_batch.columnconfigure(0, weight=1)
        self.tab_batch.rowconfigure(2, weight=1)

        # Thanh điều khiển trên
        ctrl = tb.Labelframe(self.tab_batch, text="  Điều khiển lô chấm bài  ", padding=8)
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ctrl.columnconfigure(1, weight=1)

        tb.Label(ctrl, text="Đề bài chung:", font=FONT_SMALL_BOLD).grid(row=0, column=0, sticky="w", padx=(0, 8), pady=(0, 6))
        self.var_batch_prompt_choice = tk.StringVar(value=self.prompt_choices[0] if self.prompt_choices else FREE_PROMPT_LABEL)
        self.cmb_batch_prompt = tb.Combobox(
            ctrl,
            textvariable=self.var_batch_prompt_choice,
            values=self.prompt_choices,
            state="readonly",
            font=FONT_SMALL,
        )
        self.cmb_batch_prompt.grid(row=0, column=1, sticky="ew", pady=(0, 6))
        self.cmb_batch_prompt.bind("<<ComboboxSelected>>", self._on_batch_prompt_changed)

        btn_pick = tb.Frame(ctrl)
        btn_pick.grid(row=0, column=2, padx=(8, 0), pady=(0, 6))
        tb.Button(btn_pick, text="📂 Chọn nhiều tệp", bootstyle="info-outline", command=self._batch_pick_files).pack(side=tk.LEFT)
        tb.Button(btn_pick, text="📁 Chọn thư mục", bootstyle="info-outline", command=self._batch_pick_folder).pack(side=tk.LEFT, padx=(4, 0))
        tb.Button(btn_pick, text="🗑 Xóa DS", bootstyle="secondary-outline", command=self._batch_clear).pack(side=tk.LEFT, padx=(4, 0))

        self.lbl_batch_custom = tb.Label(ctrl, text="Đề tự do:", font=FONT_SMALL_BOLD)
        self.var_batch_custom_prompt = tk.StringVar()
        self.ent_batch_custom = tb.Entry(ctrl, textvariable=self.var_batch_custom_prompt, font=FONT_SMALL)

        run_row = tb.Frame(ctrl)
        run_row.grid(row=2, column=0, columnspan=3, sticky="ew")

        # Mặc định TẮT theo đặc tả để chấm nhanh & tránh chạm HTTP 429
        self.var_batch_use_gemini = tk.BooleanVar(value=False)
        tb.Checkbutton(
            run_row,
            text="✨ Sinh giải thích Gemini cho cả lô (mặc định tắt để chấm nhanh; tự giãn cách ~2.5s/bài)",
            variable=self.var_batch_use_gemini,
            bootstyle="success-round-toggle",
        ).pack(side=tk.LEFT)

        self.btn_batch_stop = tb.Button(run_row, text="⏹ Dừng", bootstyle="danger-outline", command=self._stop_batch, state=tk.DISABLED)
        self.btn_batch_stop.pack(side=tk.RIGHT, padx=(6, 0))
        self.btn_batch_start = tb.Button(run_row, text="▶ Bắt đầu chấm lô", bootstyle="success", command=self._start_batch, state=tk.DISABLED)
        self.btn_batch_start.pack(side=tk.RIGHT)

        self._on_batch_prompt_changed()

        # Tiến độ
        prog_box = tb.Frame(self.tab_batch)
        prog_box.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        prog_box.columnconfigure(0, weight=1)
        self.lbl_batch_progress = tb.Label(prog_box, text="Chưa chọn tệp nào (.txt, .docx, .pdf).", font=FONT_SMALL_BOLD, foreground=COLOR_TEXT_MUTED)
        self.lbl_batch_progress.grid(row=0, column=0, sticky="w", pady=(0, 3))
        self.pb_batch = tb.Progressbar(prog_box, mode="determinate", bootstyle="info-striped", maximum=100, value=0)
        self.pb_batch.grid(row=1, column=0, sticky="ew")

        # Bảng kết quả lô
        table_box = tb.Frame(self.tab_batch)
        table_box.grid(row=2, column=0, sticky="nsew")
        table_box.columnconfigure(0, weight=1)
        table_box.rowconfigure(0, weight=1)

        cols = ("stt", "filename", "words", "overall", "grammar", "vocabulary", "coherence", "status")
        self.tree_batch = tb.Treeview(table_box, columns=cols, show="headings")
        headers = (
            ("stt", "STT", 48, tk.CENTER, False),
            ("filename", "Tên tệp", 240, tk.W, True),
            ("words", "Số từ", 68, tk.CENTER, False),
            ("overall", "Tổng điểm", 82, tk.CENTER, False),
            ("grammar", "Ngữ pháp", 80, tk.CENTER, False),
            ("vocabulary", "Từ vựng", 76, tk.CENTER, False),
            ("coherence", "Mạch lạc", 80, tk.CENTER, False),
            ("status", "Trạng thái", 280, tk.W, True),
        )
        for cid, label, width, anchor, stretch in headers:
            self.tree_batch.heading(cid, text=label)
            self.tree_batch.column(cid, width=width, anchor=anchor, stretch=stretch)

        self.tree_batch.tag_configure("pending", foreground=COLOR_TEXT_MUTED)
        self.tree_batch.tag_configure("running", foreground=COLOR_INFO, background="#EBF5FB")
        self.tree_batch.tag_configure("ok", foreground=COLOR_TEXT_DARK)
        self.tree_batch.tag_configure("err", foreground="#A93226", background="#FDEDEC")
        self.tree_batch.bind("<Double-1>", self._on_batch_double_click)

        vsb = tb.Scrollbar(table_box, orient=tk.VERTICAL, command=self.tree_batch.yview, bootstyle="round")
        self.tree_batch.configure(yscrollcommand=vsb.set)
        self.tree_batch.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")

        # Thanh tổng kết đáy
        footer = tb.Frame(self.tab_batch, padding=(0, 8, 0, 0))
        footer.grid(row=3, column=0, sticky="ew")
        self.lbl_batch_summary = tb.Label(
            footer,
            text="Tổng: 0  |  Thành công: 0  |  Lỗi: 0  |  Điểm TB: —  |  Cao nhất: —  |  Thấp nhất: —  (Nhấp đúp dòng để xem chi tiết)",
            font=FONT_SMALL_BOLD,
            foreground=COLOR_TEXT_DARK,
        )
        self.lbl_batch_summary.pack(side=tk.LEFT)

        self.btn_batch_export = tb.Button(
            footer,
            text="💾 Xuất CSV lô này",
            bootstyle="success-outline",
            command=self._batch_export_csv,
            state=tk.DISABLED,
        )
        self.btn_batch_export.pack(side=tk.RIGHT)

    def _on_batch_prompt_changed(self, _event: tk.Event | None = None) -> None:
        is_free = self.var_batch_prompt_choice.get() == FREE_PROMPT_LABEL
        if is_free:
            self.lbl_batch_custom.grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(0, 6))
            self.ent_batch_custom.grid(row=1, column=1, columnspan=2, sticky="ew", pady=(0, 6))
        else:
            self.lbl_batch_custom.grid_forget()
            self.ent_batch_custom.grid_forget()

    def _batch_add_paths(self, paths: list[Path]) -> None:
        if self._batch_running:
            messagebox.showinfo("Đang chấm lô", "Vui lòng đợi hoặc dừng lô hiện tại trước khi thay đổi danh sách.", parent=self.root)
            return
        existing = {p.resolve() for p in self._batch_files}
        added = 0
        for p in paths:
            if p.is_file() and p.resolve() not in existing:
                self._batch_files.append(p)
                existing.add(p.resolve())
                idx = len(self._batch_files)
                iid = f"b_{idx}"
                self.tree_batch.insert("", tk.END, iid=iid, values=(idx, p.name, "—", "—", "—", "—", "—", "Chờ chấm"), tags=("pending",))
                added += 1

        total = len(self._batch_files)
        self.lbl_batch_progress.configure(text=f"Đã nạp {total} tệp (+{added} mới). Sẵn sàng chấm lô.")
        self._update_batch_summary_label()
        self._update_action_buttons()

    def _batch_pick_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Chọn nhiều tệp bài luận",
            filetypes=[
                ("Tệp bài luận", "*.txt *.docx *.pdf"),
                ("Tất cả tệp", "*.*"),
            ],
            parent=self.root,
        )
        if paths:
            self._batch_add_paths([Path(p) for p in paths])

    def _batch_pick_folder(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục chứa bài luận", parent=self.root)
        if not folder:
            return
        found = sorted(
            p for p in Path(folder).iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not found:
            messagebox.showinfo("Thư mục trống", "Không tìm thấy tệp .txt, .docx hoặc .pdf nào trong thư mục đã chọn.", parent=self.root)
            return
        self._batch_add_paths(found)

    def _batch_clear(self) -> None:
        if self._batch_running:
            return
        self._batch_files.clear()
        self._batch_records.clear()
        self._batch_errors.clear()
        self._batch_stats = {"ok": 0, "err": 0, "scores": []}
        self._current_batch_id = ""
        for iid in self.tree_batch.get_children():
            self.tree_batch.delete(iid)
        self.pb_batch.configure(value=0)
        self.lbl_batch_progress.configure(text="Chưa chọn tệp nào (.txt, .docx, .pdf).")
        self.btn_batch_export.configure(state=tk.DISABLED)
        self._update_batch_summary_label()
        self._update_action_buttons()

    def _update_batch_summary_label(self) -> None:
        total = len(self._batch_files)
        ok = self._batch_stats["ok"]
        err = self._batch_stats["err"]
        scores: list[float] = self._batch_stats["scores"]
        if scores:
            avg_s = f"{sum(scores) / len(scores):.2f}"
            max_s = f"{max(scores):.1f}"
            min_s = f"{min(scores):.1f}"
        else:
            avg_s = max_s = min_s = "—"
        self.lbl_batch_summary.configure(
            text=f"Tổng: {total}  |  Thành công: {ok}  |  Lỗi: {err}  |  Điểm TB: {avg_s}  |  Cao nhất: {max_s}  |  Thấp nhất: {min_s}"
        )

    def _start_batch(self) -> None:
        if self._batch_running or self._single_running or not self._batch_files:
            return
        if not self.scorer.is_loaded:
            messagebox.showwarning("Chưa có mô hình AI", "Mô hình DeBERTa-v3 chưa được nạp.", parent=self.root)
            return

        de_bai_code, prompt_text, asap_set_id = self._resolve_prompt_selection(
            self.var_batch_prompt_choice.get(),
            self.var_batch_custom_prompt.get(),
        )
        use_gemini = bool(self.var_batch_use_gemini.get())
        batch_id = f"Lo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        files_snapshot = list(self._batch_files)
        total = len(files_snapshot)

        # Reset kết quả cũ trên bảng
        self._batch_records.clear()
        self._batch_errors.clear()
        self._batch_stats = {"ok": 0, "err": 0, "scores": []}
        self._current_batch_id = batch_id
        for idx, p in enumerate(files_snapshot, start=1):
            self.tree_batch.item(f"b_{idx}", values=(idx, p.name, "—", "—", "—", "—", "—", "Chờ chấm"), tags=("pending",))

        self._batch_running = True
        self._batch_stop_event.clear()
        self.pb_batch.configure(maximum=total, value=0)
        self.btn_batch_export.configure(state=tk.DISABLED)
        self._update_batch_summary_label()
        self._update_action_buttons()

        def _worker() -> None:
            gemini_called = 0
            stopped = False
            for idx, fpath in enumerate(files_snapshot, start=1):
                if self._batch_stop_event.is_set() or self._is_closing:
                    stopped = True
                    break

                iid = f"b_{idx}"
                self._ui(self._batch_mark_running, idx, total, iid, fpath.name)

                try:
                    parsed = extract_text_from_file(fpath)
                except FileParseError as exc:
                    self._ui(self._batch_mark_error, idx, total, iid, fpath.name, str(exc))
                    continue

                try:
                    with self._scorer_lock:
                        scores = self.scorer.predict(parsed.text, prompt_text=prompt_text, asap_set_id=asap_set_id)
                except Exception as exc:
                    self._ui(self._batch_mark_error, idx, total, iid, fpath.name, f"Lỗi suy luận AI: {exc}")
                    continue

                if use_gemini and gemini_called > 0 and self.batch_gemini_delay > 0:
                    if self._batch_stop_event.wait(self.batch_gemini_delay):
                        stopped = True
                        break

                feedback = self.feedback_engine.generate(prompt_text, parsed.text, scores, use_gemini=use_gemini)
                if use_gemini and feedback.source == SOURCE_GEMINI:
                    gemini_called += 1

                record = db.build_record(
                    ten_bai_hoac_file=parsed.filename,
                    dinh_dang=parsed.source_format,
                    de_bai=de_bai_code,
                    so_tu=parsed.word_count,
                    scores=scores,
                    feedback=feedback,
                    noi_dung_bai_luan=parsed.text,
                    ma_lo=batch_id,
                )
                save_err: str | None = None
                try:
                    record["Ma_Bai"] = db.save_result(record, csv_path=self.csv_path)
                except PermissionError as exc:
                    save_err = str(exc)

                self._ui(self._batch_mark_success, idx, total, iid, record, save_err)

            self._ui(self._batch_finish, batch_id, total, stopped)

        threading.Thread(target=_worker, daemon=True, name="aes-batch-score").start()

    def _stop_batch(self) -> None:
        if self._batch_running:
            self._batch_stop_event.set()
            self.lbl_batch_progress.configure(text="⏹ Đang dừng sau tệp hiện tại...")
            self.btn_batch_stop.configure(state=tk.DISABLED)

    def _batch_mark_running(self, idx: int, total: int, iid: str, filename: str) -> None:
        self.lbl_batch_progress.configure(text=f"⏳ Đang chấm {idx}/{total}: {filename}...")
        self.tree_batch.item(iid, values=(idx, filename, "—", "—", "—", "—", "—", "Đang chấm..."), tags=("running",))
        self.tree_batch.see(iid)

    def _batch_mark_success(self, idx: int, total: int, iid: str, record: dict[str, Any], save_err: str | None) -> None:
        self._batch_records[iid] = record
        self._batch_stats["ok"] += 1
        ov = safe_float(record["Tong_Diem"])
        self._batch_stats["scores"].append(ov)

        status_text = (
            f"⚠ Đã chấm ({record['Nguon_Nhan_Xet']}) — chưa lưu CSV"
            if save_err
            else f"✅ Thành công ({record['Nguon_Nhan_Xet']})"
        )
        self.tree_batch.item(
            iid,
            values=(
                idx,
                record["Ten_Bai_Hoac_File"],
                record["So_Tu"],
                f"{ov:.1f}",
                f"{safe_float(record['Diem_Ngu_Phap']):.1f}",
                f"{safe_float(record['Diem_Tu_Vung']):.1f}",
                f"{safe_float(record['Diem_Mach_Lac']):.1f}",
                status_text,
            ),
            tags=("ok",),
        )
        self.pb_batch.configure(value=idx)
        self._update_batch_summary_label()

    def _batch_mark_error(self, idx: int, total: int, iid: str, filename: str, reason: str) -> None:
        self._batch_errors[iid] = reason
        self._batch_stats["err"] += 1
        short_reason = reason if len(reason) <= 68 else reason[:65] + "..."
        self.tree_batch.item(iid, values=(idx, filename, "—", "—", "—", "—", "—", f"❌ {short_reason}"), tags=("err",))
        self.pb_batch.configure(value=idx)
        self._update_batch_summary_label()

    def _batch_finish(self, batch_id: str, total: int, stopped: bool) -> None:
        self._batch_running = False
        self._update_action_buttons()
        ok = self._batch_stats["ok"]
        err = self._batch_stats["err"]
        if ok > 0:
            self.btn_batch_export.configure(state=tk.NORMAL)

        if stopped:
            msg = f"⏹ Đã dừng lô {batch_id}: {ok} thành công, {err} lỗi (trên tổng {total} tệp)."
        else:
            msg = f"✅ Hoàn tất lô {batch_id}: {ok} thành công, {err} lỗi."
        self.lbl_batch_progress.configure(text=msg)
        self.lbl_status_msg.configure(text=msg)
        self.refresh_history()
        if not self.suppress_startup_dialog:
            messagebox.showinfo("Kết quả chấm hàng loạt", msg, parent=self.root)

    def _on_batch_double_click(self, _event: tk.Event | None = None) -> None:
        sel = self.tree_batch.selection()
        if not sel:
            return
        iid = sel[0]
        if iid in self._batch_records:
            self._open_detail_window(self._batch_records[iid], batch_iid=iid)
        elif iid in self._batch_errors:
            filename = self.tree_batch.item(iid, "values")[1]
            messagebox.showerror(f"Chi tiết lỗi — {filename}", self._batch_errors[iid], parent=self.root)

    def _batch_export_csv(self) -> None:
        if not self._batch_records:
            messagebox.showinfo("Chưa có dữ liệu", "Chưa có bài luận nào chấm thành công trong lô này.", parent=self.root)
            return
        default_name = f"baocao_{self._current_batch_id or 'lo'}.csv"
        dest = filedialog.asksaveasfilename(
            title="Xuất CSV báo cáo lô chấm",
            initialfile=default_name,
            defaultextension=".csv",
            filetypes=[("CSV files (*.csv)", "*.csv")],
            parent=self.root,
        )
        if not dest:
            return
        df_batch = pd.DataFrame(list(self._batch_records.values()))
        try:
            db.export_clean_csv(df_batch, dest)
        except PermissionError as exc:
            messagebox.showwarning("Không thể xuất CSV", str(exc), parent=self.root)
            return
        messagebox.showinfo("Xuất CSV thành công", f"Đã xuất {len(df_batch)} dòng (14 cột sạch) tới:\n{dest}", parent=self.root)

    # -------------------------------------------------------------------------
    # TAB 3 — LỊCH SỬ & XUẤT CSV (T5.6)
    # -------------------------------------------------------------------------

    def _build_tab_history(self) -> None:
        self.tab_history.columnconfigure(0, weight=1)
        self.tab_history.rowconfigure(1, weight=1)

        # Thanh lọc & nút thao tác
        top = tb.Frame(self.tab_history, padding=(0, 0, 0, 8))
        top.grid(row=0, column=0, sticky="ew")

        tb.Label(top, text="Tìm kiếm:", font=FONT_SMALL_BOLD).pack(side=tk.LEFT, padx=(0, 6))
        self.var_hist_search = tk.StringVar()
        ent_search = tb.Entry(top, textvariable=self.var_hist_search, width=28, font=FONT_SMALL)
        ent_search.pack(side=tk.LEFT)
        ent_search.bind("<KeyRelease>", lambda _e: self._apply_history_filter())

        tb.Label(top, text="Đề bài:", font=FONT_SMALL_BOLD).pack(side=tk.LEFT, padx=(14, 6))
        filter_values = ["Tất cả"] + [str(p["code"]) for p in self.prompts] + ["Tu_Do"]
        self.var_hist_prompt = tk.StringVar(value="Tất cả")
        cmb_filter = tb.Combobox(top, textvariable=self.var_hist_prompt, values=filter_values, state="readonly", width=11, font=FONT_SMALL)
        cmb_filter.pack(side=tk.LEFT)
        cmb_filter.bind("<<ComboboxSelected>>", lambda _e: self._apply_history_filter())

        tb.Button(top, text="💾 Xuất CSV báo cáo", bootstyle="success", command=self._history_export_csv).pack(side=tk.RIGHT)
        tb.Button(top, text="🗑 Xóa bài chọn", bootstyle="danger-outline", command=self._history_delete_selected).pack(side=tk.RIGHT, padx=(0, 6))
        tb.Button(top, text="👁 Xem chi tiết", bootstyle="info-outline", command=self._history_open_selected).pack(side=tk.RIGHT, padx=(0, 6))
        tb.Button(top, text="🔄 Làm mới", bootstyle="secondary-outline", command=self.refresh_history).pack(side=tk.RIGHT, padx=(0, 6))

        # Bảng lịch sử
        table_box = tb.Frame(self.tab_history)
        table_box.grid(row=1, column=0, sticky="nsew")
        table_box.columnconfigure(0, weight=1)
        table_box.rowconfigure(0, weight=1)

        cols = ("stt", "thoi_gian", "ten_bai", "de_bai", "tong_diem", "ngu_phap", "tu_vung", "mach_lac", "asap_goc", "nguon")
        self.tree_history = tb.Treeview(table_box, columns=cols, show="headings")
        headers = (
            ("stt", "STT", 46, tk.CENTER, False),
            ("thoi_gian", "Thời gian", 156, tk.CENTER, False),
            ("ten_bai", "Tên bài / Học sinh", 200, tk.W, True),
            ("de_bai", "Đề bài", 78, tk.CENTER, False),
            ("tong_diem", "Tổng điểm", 92, tk.CENTER, False),
            ("ngu_phap", "Ngữ pháp", 88, tk.CENTER, False),
            ("tu_vung", "Từ vựng", 80, tk.CENTER, False),
            ("mach_lac", "Mạch lạc", 84, tk.CENTER, False),
            ("asap_goc", "ASAP gốc", 88, tk.CENTER, False),
            ("nguon", "Nguồn nhận xét", 134, tk.CENTER, False),
        )
        for cid, label, width, anchor, stretch in headers:
            self.tree_history.heading(cid, text=label)
            self.tree_history.column(cid, width=width, anchor=anchor, stretch=stretch)

        self.tree_history.bind("<Double-1>", lambda _e: self._history_open_selected())
        vsb = tb.Scrollbar(table_box, orient=tk.VERTICAL, command=self.tree_history.yview, bootstyle="round")
        self.tree_history.configure(yscrollcommand=vsb.set)
        self.tree_history.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")

        # Thanh thống kê đáy
        footer = tb.Frame(self.tab_history, padding=(0, 8, 0, 0))
        footer.grid(row=2, column=0, sticky="ew")
        self.lbl_hist_summary = tb.Label(
            footer,
            text="Tổng số bài: 0  |  Điểm TB: —  |  Cao nhất: —  |  Thấp nhất: —  (Nhấp đúp dòng để xem chi tiết)",
            font=FONT_SMALL_BOLD,
            foreground=COLOR_TEXT_DARK,
        )
        self.lbl_hist_summary.pack(side=tk.LEFT)

    def refresh_history(self) -> None:
        try:
            df = db.load_all_results(csv_path=self.csv_path)
        except PermissionError as exc:
            self.lbl_status_msg.configure(text=f"⚠ {exc}")
            return
        self._history_df = df
        self._history_records_by_id = {
            str(row["Ma_Bai"]): row for row in df.to_dict(orient="records")
        }
        self._apply_history_filter()

    def _apply_history_filter(self) -> None:
        df = self._history_df
        keyword = self.var_hist_search.get().strip().lower()
        prompt_filter = self.var_hist_prompt.get().strip()

        if len(df) > 0:
            mask = pd.Series(True, index=df.index)
            if prompt_filter and prompt_filter != "Tất cả":
                mask &= df["De_Bai"].astype(str) == prompt_filter
            if keyword:
                mask &= (
                    df["Ten_Bai_Hoac_File"].astype(str).str.lower().str.contains(keyword, regex=False)
                    | df["Ma_Bai"].astype(str).str.lower().str.contains(keyword, regex=False)
                    | df["Ma_Lo"].astype(str).str.lower().str.contains(keyword, regex=False)
                )
            filtered = df.loc[mask].reset_index(drop=True)
        else:
            filtered = df.copy()

        self._filtered_history_df = filtered
        for iid in self.tree_history.get_children():
            self.tree_history.delete(iid)

        for idx, row in filtered.iterrows():
            ma_bai = str(row["Ma_Bai"])
            self.tree_history.insert(
                "",
                tk.END,
                iid=ma_bai,
                values=(
                    int(idx) + 1,
                    row["Thoi_Gian"],
                    row["Ten_Bai_Hoac_File"],
                    row["De_Bai"],
                    f"{safe_float(row['Tong_Diem']):.1f}",
                    f"{safe_float(row['Diem_Ngu_Phap']):.1f}",
                    f"{safe_float(row['Diem_Tu_Vung']):.1f}",
                    f"{safe_float(row['Diem_Mach_Lac']):.1f}",
                    row["Diem_ASAP_Goc"],
                    row["Nguon_Nhan_Xet"],
                ),
            )

        count = len(filtered)
        if count > 0:
            avg_s = f"{filtered['Tong_Diem'].mean():.2f}"
            max_s = f"{filtered['Tong_Diem'].max():.1f}"
            min_s = f"{filtered['Tong_Diem'].min():.1f}"
        else:
            avg_s = max_s = min_s = "—"
        self.lbl_hist_summary.configure(
            text=f"Tổng số bài: {count}  |  Điểm TB: {avg_s}  |  Cao nhất: {max_s}  |  Thấp nhất: {min_s}"
        )

    def _open_detail_window(self, record: dict[str, Any], batch_iid: str | None = None) -> DetailWindow:
        def _on_updated(updated: dict[str, Any]) -> None:
            if batch_iid and batch_iid in self._batch_records:
                self._batch_records[batch_iid] = updated
                if self.tree_batch.exists(batch_iid):
                    vals = list(self.tree_batch.item(batch_iid, "values"))
                    vals[7] = f"✅ Thành công ({updated.get('Nguon_Nhan_Xet', SOURCE_GEMINI)})"
                    self.tree_batch.item(batch_iid, values=vals)
            self.refresh_history()

        return DetailWindow(
            parent=self.root,
            record=record,
            prompts_by_code=self.prompts_by_code,
            feedback_engine=self.feedback_engine,
            csv_path=self.csv_path,
            on_record_updated=_on_updated,
        )

    def _history_open_selected(self) -> DetailWindow | None:
        sel = self.tree_history.selection()
        if not sel:
            return None
        record = self._history_records_by_id.get(sel[0])
        if record is None:
            return None
        return self._open_detail_window(record)

    def _history_delete_selected(self) -> None:
        sel = self.tree_history.selection()
        if not sel:
            messagebox.showinfo("Chưa chọn bài", "Vui lòng chọn một dòng trong bảng lịch sử để xóa.", parent=self.root)
            return
        ma_bai = sel[0]
        rec = self._history_records_by_id.get(ma_bai, {})
        ten_bai = rec.get("Ten_Bai_Hoac_File", ma_bai)
        if not messagebox.askyesno("Xác nhận xóa", f"Bạn có chắc muốn xóa bản ghi '{ten_bai}' ({ma_bai})?", parent=self.root):
            return
        try:
            db.delete_result(ma_bai, csv_path=self.csv_path)
        except (PermissionError, KeyError) as exc:
            messagebox.showwarning("Không thể xóa", str(exc), parent=self.root)
            return
        self.lbl_status_msg.configure(text=f"🗑 Đã xóa bản ghi {ma_bai}.")
        self.refresh_history()

    def _history_export_csv(self) -> None:
        if len(self._filtered_history_df) == 0:
            messagebox.showinfo("Chưa có dữ liệu", "Không có bản ghi nào để xuất báo cáo.", parent=self.root)
            return
        default_name = f"baocao_chamdiem_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        dest = filedialog.asksaveasfilename(
            title="Xuất CSV báo cáo (14 cột sạch)",
            initialfile=default_name,
            defaultextension=".csv",
            filetypes=[("CSV files (*.csv)", "*.csv")],
            parent=self.root,
        )
        if not dest:
            return
        try:
            db.export_clean_csv(self._filtered_history_df, dest)
        except PermissionError as exc:
            messagebox.showwarning("Không thể xuất CSV", str(exc), parent=self.root)
            return
        messagebox.showinfo(
            "Xuất CSV thành công",
            f"Đã xuất {len(self._filtered_history_df)} bản ghi (14 cột sạch chuẩn Excel UTF-8-SIG) tới:\n{dest}",
            parent=self.root,
        )

    # -------------------------------------------------------------------------
    # TAB 4 — CÀI ĐẶT & HỆ THỐNG (T5.7)
    # -------------------------------------------------------------------------

    def _build_tab_settings(self) -> None:
        self.tab_settings.columnconfigure(0, weight=1)

        # Khối 1: Mô hình AI cục bộ
        m_box = tb.Labelframe(self.tab_settings, text="  1. Mô hình DeBERTa-v3 cục bộ  ", padding=12)
        m_box.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        m_box.columnconfigure(1, weight=1)

        tb.Label(m_box, text="Thư mục trọng số:", font=FONT_SMALL_BOLD).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 8))
        self.var_set_model_dir = tk.StringVar(value=self.scorer.model_dir)
        tb.Entry(m_box, textvariable=self.var_set_model_dir, font=FONT_SMALL).grid(row=0, column=1, sticky="ew", pady=(0, 8))
        tb.Button(m_box, text="📂 Chọn...", bootstyle="secondary-outline", command=self._settings_pick_model_dir).grid(row=0, column=2, padx=(6, 0), pady=(0, 8))
        self.btn_reload_model = tb.Button(m_box, text="🔄 Nạp lại mô hình", bootstyle="primary", command=self._settings_reload_model)
        self.btn_reload_model.grid(row=0, column=3, padx=(6, 0), pady=(0, 8))

        self.lbl_set_model_info = tb.Label(m_box, text="", font=FONT_SMALL, justify=tk.LEFT, foreground=COLOR_TEXT_DARK)
        self.lbl_set_model_info.grid(row=1, column=0, columnspan=4, sticky="w")

        # Khối 2: Cấu hình Gemini AI
        g_box = tb.Labelframe(self.tab_settings, text="  2. Cấu hình Google Gemini API (.env)  ", padding=12)
        g_box.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        g_box.columnconfigure(1, weight=1)

        tb.Label(g_box, text="GEMINI_API_KEY:", font=FONT_SMALL_BOLD).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 8))
        self.var_set_api_key = tk.StringVar(value=self.feedback_engine._resolve_api_key() or "")
        self._api_key_visible = False
        self.ent_api_key = tb.Entry(g_box, textvariable=self.var_set_api_key, show="*", font=FONT_SMALL)
        self.ent_api_key.grid(row=0, column=1, sticky="ew", pady=(0, 8))
        self.btn_toggle_key = tb.Button(g_box, text="👁 Hiện", bootstyle="secondary-outline", command=self._toggle_api_key_visibility)
        self.btn_toggle_key.grid(row=0, column=2, padx=(6, 0), pady=(0, 8))

        tb.Label(g_box, text="Mô hình Gemini:", font=FONT_SMALL_BOLD).grid(row=1, column=0, sticky="w", padx=(0, 10), pady=(0, 8))
        self.var_set_gemini_model = tk.StringVar(value=self.feedback_engine.model_name or DEFAULT_GEMINI_MODEL)
        tb.Combobox(g_box, textvariable=self.var_set_gemini_model, values=list(GEMINI_MODEL_CHOICES), font=FONT_SMALL).grid(row=1, column=1, sticky="ew", pady=(0, 8))

        self.var_set_llm_default = tk.BooleanVar(value=bool(self.var_single_use_gemini.get()))
        tb.Checkbutton(
            g_box,
            text="Bật mặc định 'Sinh giải thích Gemini AI' ở Tab Chấm bài đơn lẻ",
            variable=self.var_set_llm_default,
            bootstyle="success-round-toggle",
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 8))

        g_btns = tb.Frame(g_box)
        g_btns.grid(row=3, column=0, columnspan=3, sticky="ew")
        tb.Button(g_btns, text="💾 Lưu vào .env", bootstyle="success", command=self.save_settings_to_env).pack(side=tk.LEFT)
        self.btn_test_gemini = tb.Button(g_btns, text="🔌 Kiểm tra kết nối Gemini", bootstyle="info-outline", command=self._start_test_gemini)
        self.btn_test_gemini.pack(side=tk.LEFT, padx=(8, 0))
        self.lbl_test_gemini = tb.Label(g_btns, text="", font=FONT_SMALL, foreground=COLOR_TEXT_MUTED)
        self.lbl_test_gemini.pack(side=tk.LEFT, padx=(12, 0))

        # Khối 3: Dữ liệu & Thư mục dự án
        f_box = tb.Labelframe(self.tab_settings, text="  3. Dữ liệu cục bộ & Thư mục dự án  ", padding=12)
        f_box.grid(row=2, column=0, sticky="ew")
        f_box.columnconfigure(0, weight=1)

        tb.Label(
            f_box,
            text=(
                f"Thư mục dự án : {PROJECT_ROOT}\n"
                f"Tệp lịch sử CSV: {self.csv_path.resolve()}\n"
                f"Tệp cấu hình   : {self.env_path.resolve()} (đã loại trừ trong .gitignore)"
            ),
            font=FONT_SMALL,
            justify=tk.LEFT,
            foreground=COLOR_TEXT_DARK,
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))

        f_btns = tb.Frame(f_box)
        f_btns.grid(row=1, column=0, sticky="w")
        tb.Button(f_btns, text="📂 Mở thư mục dự án", bootstyle="secondary-outline", command=lambda: self._open_dir_safe(PROJECT_ROOT)).pack(side=tk.LEFT)
        tb.Button(f_btns, text="📄 Mở thư mục chứa CSV", bootstyle="secondary-outline", command=lambda: self._open_dir_safe(self.csv_path.parent)).pack(side=tk.LEFT, padx=(8, 0))

    def _refresh_settings_model_info(self) -> None:
        if not hasattr(self, "lbl_set_model_info"):
            return
        info = self.scorer.get_model_info()
        mdir = Path(str(info["model_dir"]))
        if not mdir.is_absolute():
            alt = PROJECT_ROOT / mdir
            if alt.is_dir():
                mdir = alt

        checks: list[str] = []
        if mdir.is_dir():
            for fname in (ONNX_INT8_NAME, ONNX_FP32_NAME, HEAD_WEIGHTS_NPZ_NAME, PYTORCH_WEIGHTS_NAME, AES_HEAD_CONFIG_NAME):
                mark = "✓" if (mdir / fname).is_file() else "✗"
                checks.append(f"{mark} {fname}")
            has_tok = any((mdir / t).is_file() for t in ("tokenizer.json", "tokenizer_config.json", "spm.model"))
            checks.append(f"{'✓' if has_tok else '✗'} tokenizer")
            files_line = "  |  ".join(checks)
        else:
            files_line = "(Thư mục chưa tồn tại — chép trọng số đã xuất vào đây)"

        status_text = "Đã nạp sẵn sàng" if info["is_loaded"] else ("Đang nạp..." if self._model_loading else "Chưa nạp")
        self.lbl_set_model_info.configure(
            text=(
                f"Trạng thái: {status_text}   ·   Thiết bị: {info['device_used']}   ·   "
                f"Độ dài tối đa: {info['max_length']} (Sliding Window: {info['window_size']}/{info['stride']})\n"
                f"Tệp kiểm tra: {files_line}"
            )
        )

    def _settings_pick_model_dir(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục chứa trọng số DeBERTa-v3", parent=self.root)
        if folder:
            self.var_set_model_dir.set(folder)

    def _settings_reload_model(self) -> None:
        target = self.var_set_model_dir.get().strip() or DEFAULT_MODEL_DIR
        self.start_model_load(new_model_dir=target)

    def _toggle_api_key_visibility(self) -> None:
        self._api_key_visible = not self._api_key_visible
        self.ent_api_key.configure(show="" if self._api_key_visible else "*")
        self.btn_toggle_key.configure(text="🙈 Ẩn" if self._api_key_visible else "👁 Hiện")

    def save_settings_to_env(self, show_dialog: bool = True) -> None:
        """Lưu cấu hình Gemini API Key, model và tùy chọn mặc định vào tệp `.env` cục bộ."""
        from dotenv import set_key

        api_key = self.var_set_api_key.get().strip()
        gemini_model = self.var_set_gemini_model.get().strip() or DEFAULT_GEMINI_MODEL
        model_dir = self.var_set_model_dir.get().strip() or DEFAULT_MODEL_DIR
        llm_default = "true" if self.var_set_llm_default.get() else "false"

        if self.env_path.parent and str(self.env_path.parent) not in ("", "."):
            self.env_path.parent.mkdir(parents=True, exist_ok=True)
        self.env_path.touch(exist_ok=True)

        env_str = str(self.env_path)
        set_key(env_str, "GEMINI_API_KEY", api_key, quote_mode="never")
        set_key(env_str, "GEMINI_MODEL", gemini_model, quote_mode="never")
        set_key(env_str, "MODEL_DIR", model_dir, quote_mode="never")
        set_key(env_str, "ENABLE_LLM_DEFAULT", llm_default, quote_mode="never")

        self.feedback_engine.reload_config(api_key=api_key, model_name=gemini_model)
        self.var_single_use_gemini.set(llm_default == "true")
        self._refresh_gemini_status()
        self.lbl_status_msg.configure(text=f"💾 Đã lưu cấu hình vào {self.env_path.name}.")
        if show_dialog and not self.suppress_startup_dialog:
            messagebox.showinfo("Đã lưu cài đặt", f"Đã lưu cấu hình thành công vào:\n{self.env_path.resolve()}", parent=self.root)

    def _start_test_gemini(self) -> None:
        typed_key = self.var_set_api_key.get().strip()
        model_name = self.var_set_gemini_model.get().strip() or DEFAULT_GEMINI_MODEL
        self.btn_test_gemini.configure(state=tk.DISABLED)
        self.lbl_test_gemini.configure(text="⏳ Đang kiểm tra kết nối...", foreground=COLOR_INFO)

        def _worker() -> None:
            saved_key = self.feedback_engine._resolve_api_key() or ""
            if typed_key == saved_key and model_name == self.feedback_engine.model_name:
                ok, msg = self.feedback_engine.test_connection()
            else:
                probe = FeedbackEngine(api_key=typed_key, model_name=model_name, env_path=self.env_path)
                ok, msg = probe.test_connection()
            self._ui(self._finish_test_gemini, ok, msg, typed_key != saved_key)

        threading.Thread(target=_worker, daemon=True, name="aes-test-gemini").start()

    def _finish_test_gemini(self, ok: bool, msg: str, unsaved: bool) -> None:
        self.btn_test_gemini.configure(state=tk.NORMAL)
        suffix = " (Nhớ bấm 'Lưu vào .env')" if (ok and unsaved) else ""
        prefix = "✅ " if ok else "❌ "
        self.lbl_test_gemini.configure(text=f"{prefix}{msg}{suffix}", foreground=COLOR_SUCCESS if ok else COLOR_DANGER)

    def _open_dir_safe(self, folder: Path) -> None:
        try:
            open_folder_in_os(folder)
        except Exception as exc:
            messagebox.showerror("Không mở được thư mục", str(exc), parent=self.root)


# =============================================================================
# 5. ĐIỂM KHỞI CHẠY ỨNG DỤNG
# =============================================================================

def main() -> None:
    """Khởi tạo giao diện ttkbootstrap (4 Tab Notebook) và nạp mô hình AI trên luồng nền."""
    root = tb.Window(themename="flatly")
    root.geometry("1150x720")
    AESApplication(root)
    center_window(root, 1150, 720)
    root.mainloop()


if __name__ == "__main__":
    main()
