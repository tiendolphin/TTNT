"""
db.py — Quản lý lưu trữ cục bộ ketqua_chamdiem.csv chuẩn Excel Việt Nam (utf-8-sig, QUOTE_ALL).

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 6.1 & 7.4)
Taskboard: T4.6
"""

import pandas as pd

from feedback import FeedbackResult

DEFAULT_CSV_PATH = "ketqua_chamdiem.csv"

CSV_COLUMNS = [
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

EXPORT_CLEAN_COLUMNS = CSV_COLUMNS[:14]


def create_database(csv_path: str = DEFAULT_CSV_PATH) -> None:
    """Tạo tệp ketqua_chamdiem.csv với 16 cột chuẩn utf-8-sig nếu chưa tồn tại."""
    # TODO (T4.6): Tạo file CSV mới nếu chưa có.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.6.")


def save_result(record: dict, csv_path: str = DEFAULT_CSV_PATH) -> str:
    """Ghi nối 1 dòng kết quả chấm bài (quoting=csv.QUOTE_ALL) và trả về Ma_Bai."""
    # TODO (T4.6): Ghi nối bản ghi và xử lý PermissionError khi Excel đang mở file.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.6.")


def load_all_results(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Đọc toàn bộ lịch sử chấm bài từ ketqua_chamdiem.csv (sắp xếp mới nhất lên trên)."""
    # TODO (T4.6): Đọc DataFrame an toàn.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.6.")


def update_feedback(
    ma_bai: str,
    feedback: FeedbackResult,
    csv_path: str = DEFAULT_CSV_PATH,
) -> None:
    """Cập nhật nhận xét khi giáo viên bấm 'Tạo giải thích Gemini' cho bài chấm nhanh trước đó."""
    # TODO (T4.6): Cập nhật dòng theo Ma_Bai.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.6.")


def delete_result(ma_bai: str, csv_path: str = DEFAULT_CSV_PATH) -> None:
    """Xóa một bản ghi khỏi lịch sử theo Ma_Bai."""
    # TODO (T4.6): Xóa dòng theo Ma_Bai.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.6.")


def export_clean_csv(df: pd.DataFrame, destination_path: str) -> None:
    """Xuất báo cáo 14 cột sạch chuẩn utf-8-sig để giáo viên mở trực tiếp trên Excel."""
    # TODO (T4.6): Lọc 14 cột sạch và xuất CSV.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.6.")
