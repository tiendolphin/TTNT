"""
db.py — Quản lý lưu trữ cục bộ ketqua_chamdiem.csv chuẩn Excel Việt Nam (utf-8-sig, QUOTE_ALL).

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 6.1, 7.4 & 9.2)
Taskboard: T4.6

Quy chuẩn an toàn CSV (docs/agents.md):
- Mã hóa `utf-8-sig`, `newline=""`, `quoting=csv.QUOTE_ALL` để mở trực tiếp trên
  Microsoft Excel Windows không lỗi tiếng Việt và không vỡ cột khi chứa dấu phẩy/xuống dòng.
- An toàn đa luồng bằng `threading.RLock()`.
- Bắt ngoại lệ `PermissionError` khi Excel đang khóa tệp CSV và báo lỗi tiếng Việt thân thiện.
- `ketqua_chamdiem.csv` lưu đủ 16 cột; `export_clean_csv()` chỉ xuất 14 cột đầu tiên.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from feedback import FeedbackResult, SOURCE_FALLBACK
from scorer import ScoreResult

DEFAULT_CSV_PATH = "ketqua_chamdiem.csv"

CSV_COLUMNS: list[str] = [
    "Ma_Bai",
    "Thoi_Gian",
    "Ma_Lo",
    "Ten_Bai_Hoac_File",
    "Dinh_Dang",
    "De_Bai",
    "So_Tu",
    "Tong_Diem",
    "Diem_Ngu_Phap",
    "Diem_Tu_Vung",
    "Diem_Mach_Lac",
    "Diem_ASAP_Goc",
    "Nguon_Nhan_Xet",
    "Nhan_Xet_Tong_Quan",
    "Chi_Tiet_JSON",
    "Noi_Dung_Bai_Luan",
]

EXPORT_CLEAN_COLUMNS: list[str] = CSV_COLUMNS[:14]

_FLOAT_COLUMNS = ("Tong_Diem", "Diem_Ngu_Phap", "Diem_Tu_Vung", "Diem_Mach_Lac")
_CSV_LOCK = threading.RLock()
_LAST_ID_STAMP = ""
_LAST_ID_SEQ = 0

# Nâng giới hạn ô CSV từ 128 KB lên 10 MB để an toàn với bài luận tối đa 5 MB + JSON chi tiết
csv.field_size_limit(max(csv.field_size_limit(), 10 * 1024 * 1024))


def _friendly_permission_error(path: Path, exc: PermissionError) -> PermissionError:
    return PermissionError(
        f"File '{path.name}' đang được mở bởi Excel hoặc ứng dụng khác. "
        "Vui lòng đóng file rồi thử lưu lại."
    )


def _ensure_parent_dir(path: Path) -> None:
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)


def _serialize_detail_json(value: Any) -> str:
    if isinstance(value, FeedbackResult):
        return value.to_detail_json()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if value is None:
        return ""
    return str(value)


def _format_score_cell(value: Any) -> str:
    if value is None or value == "":
        return "0.0"
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


def _format_int_cell(value: Any) -> str:
    if value is None or value == "":
        return "0"
    try:
        return str(int(round(float(value))))
    except (TypeError, ValueError):
        return "0"


def _read_existing_ids(path: Path) -> set[str]:
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    ids: set[str] = set()
    with open(path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ma = (row.get("Ma_Bai") or "").strip()
            if ma:
                ids.add(ma)
    return ids


def generate_ma_bai(existing_ids: set[str] | None = None, now: datetime | None = None) -> str:
    """Sinh mã định danh duy nhất dạng `AES_YYYYMMDD_HHMMSS_NNN`."""
    global _LAST_ID_STAMP, _LAST_ID_SEQ
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    taken = existing_ids or set()

    with _CSV_LOCK:
        seq = _LAST_ID_SEQ + 1 if stamp == _LAST_ID_STAMP else 1
        while True:
            candidate = f"AES_{stamp}_{seq:03d}"
            if candidate not in taken:
                _LAST_ID_STAMP = stamp
                _LAST_ID_SEQ = seq
                return candidate
            seq += 1


def build_record(
    ten_bai_hoac_file: str,
    dinh_dang: str,
    de_bai: str,
    so_tu: int,
    scores: ScoreResult,
    feedback: FeedbackResult,
    noi_dung_bai_luan: str,
    ma_lo: str = "Don_Le",
    ma_bai: str = "",
    thoi_gian: str = "",
) -> dict[str, Any]:
    """Tạo từ điển bản ghi 16 cột chuẩn từ kết quả chấm điểm và nhận xét."""
    return {
        "Ma_Bai": ma_bai,
        "Thoi_Gian": thoi_gian,
        "Ma_Lo": (ma_lo or "Don_Le").strip() or "Don_Le",
        "Ten_Bai_Hoac_File": (ten_bai_hoac_file or "Bai_Luan").strip() or "Bai_Luan",
        "Dinh_Dang": (dinh_dang or "text").strip().lower(),
        "De_Bai": (de_bai or "Tu_Do").strip() or "Tu_Do",
        "So_Tu": int(so_tu),
        "Tong_Diem": round(float(scores.overall), 1),
        "Diem_Ngu_Phap": round(float(scores.grammar), 1),
        "Diem_Tu_Vung": round(float(scores.vocabulary), 1),
        "Diem_Mach_Lac": round(float(scores.coherence), 1),
        "Diem_ASAP_Goc": scores.format_asap_score() if hasattr(scores, "format_asap_score") else "-",
        "Nguon_Nhan_Xet": feedback.source or SOURCE_FALLBACK,
        "Nhan_Xet_Tong_Quan": feedback.summary or "",
        "Chi_Tiet_JSON": feedback.to_detail_json(),
        "Noi_Dung_Bai_Luan": noi_dung_bai_luan or "",
    }


def _atomic_write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Ghi toàn bộ CSV qua tệp tạm cùng thư mục rồi `os.replace()` để tránh hỏng tệp khi lỗi."""
    _ensure_parent_dir(path)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=str(path.parent or Path(".")),
            prefix=f".{path.stem}_",
            suffix=".tmp",
            encoding="utf-8-sig",
            newline="",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            writer = csv.DictWriter(
                tmp,
                fieldnames=fieldnames,
                quoting=csv.QUOTE_ALL,
                extrasaction="ignore",
                lineterminator="\r\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({col: "" if row.get(col) is None else str(row.get(col)) for col in fieldnames})
        os.replace(tmp_path, path)
        tmp_path = None
    except PermissionError as exc:
        raise _friendly_permission_error(path, exc) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def create_database(csv_path: str | Path = DEFAULT_CSV_PATH) -> None:
    """Tạo tệp ketqua_chamdiem.csv với 16 cột chuẩn utf-8-sig nếu chưa tồn tại hoặc rỗng."""
    path = Path(csv_path)
    with _CSV_LOCK:
        _ensure_parent_dir(path)
        if path.is_file() and path.stat().st_size > 0:
            return
        try:
            with open(path, mode="w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=CSV_COLUMNS,
                    quoting=csv.QUOTE_ALL,
                    lineterminator="\r\n",
                )
                writer.writeheader()
        except PermissionError as exc:
            raise _friendly_permission_error(path, exc) from exc


def save_result(record: dict[str, Any], csv_path: str | Path = DEFAULT_CSV_PATH) -> str:
    """Ghi nối 1 dòng kết quả chấm bài (quoting=csv.QUOTE_ALL) và trả về Ma_Bai."""
    path = Path(csv_path)
    with _CSV_LOCK:
        create_database(path)
        now = datetime.now()
        try:
            existing_ids = _read_existing_ids(path)
        except PermissionError as exc:
            raise _friendly_permission_error(path, exc) from exc

        ma_bai = str(record.get("Ma_Bai") or "").strip()
        if not ma_bai:
            ma_bai = generate_ma_bai(existing_ids=existing_ids, now=now)

        thoi_gian = str(record.get("Thoi_Gian") or "").strip() or now.strftime("%Y-%m-%d %H:%M:%S")

        row: dict[str, str] = {
            "Ma_Bai": ma_bai,
            "Thoi_Gian": thoi_gian,
            "Ma_Lo": str(record.get("Ma_Lo") or "Don_Le").strip() or "Don_Le",
            "Ten_Bai_Hoac_File": str(record.get("Ten_Bai_Hoac_File") or "").strip(),
            "Dinh_Dang": str(record.get("Dinh_Dang") or "text").strip().lower(),
            "De_Bai": str(record.get("De_Bai") or "Tu_Do").strip() or "Tu_Do",
            "So_Tu": _format_int_cell(record.get("So_Tu", 0)),
            "Tong_Diem": _format_score_cell(record.get("Tong_Diem", 0.0)),
            "Diem_Ngu_Phap": _format_score_cell(record.get("Diem_Ngu_Phap", 0.0)),
            "Diem_Tu_Vung": _format_score_cell(record.get("Diem_Tu_Vung", 0.0)),
            "Diem_Mach_Lac": _format_score_cell(record.get("Diem_Mach_Lac", 0.0)),
            "Diem_ASAP_Goc": str(record.get("Diem_ASAP_Goc") or "-").strip() or "-",
            "Nguon_Nhan_Xet": str(record.get("Nguon_Nhan_Xet") or SOURCE_FALLBACK).strip() or SOURCE_FALLBACK,
            "Nhan_Xet_Tong_Quan": "" if record.get("Nhan_Xet_Tong_Quan") is None else str(record.get("Nhan_Xet_Tong_Quan")),
            "Chi_Tiet_JSON": _serialize_detail_json(record.get("Chi_Tiet_JSON")),
            "Noi_Dung_Bai_Luan": "" if record.get("Noi_Dung_Bai_Luan") is None else str(record.get("Noi_Dung_Bai_Luan")),
        }

        try:
            with open(path, mode="a", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=CSV_COLUMNS,
                    quoting=csv.QUOTE_ALL,
                    extrasaction="ignore",
                    lineterminator="\r\n",
                )
                writer.writerow(row)
        except PermissionError as exc:
            raise _friendly_permission_error(path, exc) from exc

        return ma_bai


def _empty_results_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=CSV_COLUMNS)
    df["So_Tu"] = df["So_Tu"].astype("int64")
    for col in _FLOAT_COLUMNS:
        df[col] = df[col].astype("float64")
    return df


def load_all_results(csv_path: str | Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Đọc toàn bộ lịch sử chấm bài từ ketqua_chamdiem.csv (sắp xếp mới nhất lên trên)."""
    path = Path(csv_path)
    with _CSV_LOCK:
        if not path.is_file() or path.stat().st_size == 0:
            create_database(path)
            return _empty_results_df()

        try:
            with open(path, mode="r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
        except PermissionError as exc:
            raise _friendly_permission_error(path, exc) from exc

    if not rows:
        return _empty_results_df()

    df = pd.DataFrame(rows)
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[CSV_COLUMNS].fillna("")

    df["So_Tu"] = pd.to_numeric(df["So_Tu"], errors="coerce").fillna(0).astype("int64")
    for col in _FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float64")

    df = df.sort_values(by=["Thoi_Gian", "Ma_Bai"], ascending=[False, False], kind="mergesort")
    return df.reset_index(drop=True)


def update_feedback(
    ma_bai: str,
    feedback: FeedbackResult,
    csv_path: str | Path = DEFAULT_CSV_PATH,
) -> None:
    """Cập nhật nhận xét khi giáo viên bấm 'Tạo giải thích Gemini' cho bài chấm nhanh trước đó."""
    path = Path(csv_path)
    target_id = (ma_bai or "").strip()
    if not target_id:
        raise KeyError("Mã bài luận (Ma_Bai) không được để trống.")

    with _CSV_LOCK:
        if not path.is_file() or path.stat().st_size == 0:
            raise KeyError(f"Không tìm thấy bài luận có mã '{target_id}'.")

        try:
            with open(path, mode="r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        except PermissionError as exc:
            raise _friendly_permission_error(path, exc) from exc

        found = False
        for row in rows:
            if (row.get("Ma_Bai") or "").strip() == target_id:
                row["Nguon_Nhan_Xet"] = feedback.source or SOURCE_FALLBACK
                row["Nhan_Xet_Tong_Quan"] = feedback.summary or ""
                row["Chi_Tiet_JSON"] = feedback.to_detail_json()
                found = True
                break

        if not found:
            raise KeyError(f"Không tìm thấy bài luận có mã '{target_id}'.")

        _atomic_write_rows(path, CSV_COLUMNS, rows)


def delete_result(ma_bai: str, csv_path: str | Path = DEFAULT_CSV_PATH) -> None:
    """Xóa một bản ghi khỏi lịch sử theo Ma_Bai."""
    path = Path(csv_path)
    target_id = (ma_bai or "").strip()
    if not target_id:
        raise KeyError("Mã bài luận (Ma_Bai) không được để trống.")

    with _CSV_LOCK:
        if not path.is_file() or path.stat().st_size == 0:
            raise KeyError(f"Không tìm thấy bài luận có mã '{target_id}'.")

        try:
            with open(path, mode="r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        except PermissionError as exc:
            raise _friendly_permission_error(path, exc) from exc

        kept = [row for row in rows if (row.get("Ma_Bai") or "").strip() != target_id]
        if len(kept) == len(rows):
            raise KeyError(f"Không tìm thấy bài luận có mã '{target_id}'.")

        _atomic_write_rows(path, CSV_COLUMNS, kept)


def export_clean_csv(df: pd.DataFrame, destination_path: str | Path) -> None:
    """Xuất báo cáo 14 cột sạch chuẩn utf-8-sig + QUOTE_ALL để mở trực tiếp trên Excel."""
    dest = Path(destination_path)
    rows: list[dict[str, Any]] = []
    if df is not None and len(df) > 0:
        for _, rec in df.iterrows():
            row: dict[str, Any] = {}
            for col in EXPORT_CLEAN_COLUMNS:
                val = rec[col] if col in df.columns else ""
                if pd.isna(val):
                    row[col] = ""
                elif col in _FLOAT_COLUMNS:
                    row[col] = _format_score_cell(val)
                elif col == "So_Tu":
                    row[col] = _format_int_cell(val)
                else:
                    row[col] = str(val)
            rows.append(row)

    with _CSV_LOCK:
        _atomic_write_rows(dest, EXPORT_CLEAN_COLUMNS, rows)
