"""
file_parser.py — Trích xuất văn bản đa định dạng (.txt, .docx, .pdf) và thống kê cơ bản.

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 7.1 & 9.2)
Taskboard: T4.1, T4.2
"""

from dataclasses import dataclass


class FileParseError(Exception):
    """Ngoại lệ phát sinh khi tệp bài luận không hợp lệ, hỏng hoặc PDF ảnh quét."""


@dataclass
class ParsedEssay:
    filename: str
    source_format: str  # "txt" | "docx" | "pdf"
    text: str
    word_count: int
    sentence_count: int


def compute_text_stats(text: str) -> dict[str, float | int]:
    """
    Tính các thống kê ngôn ngữ cơ bản:
    - word_count: Tổng số từ
    - sentence_count: Tổng số câu
    - avg_sentence_length: Độ dài câu trung bình (từ/câu)
    - type_token_ratio: Độ đa dạng từ vựng (TTR)
    """
    # TODO (T4.1): Cài đặt tính thống kê văn bản chuẩn hóa UTF-8.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.1.")


def extract_text_from_file(file_path: str, max_size_mb: float = 5.0) -> ParsedEssay:
    """
    Đọc nội dung bài luận từ tệp .txt, .docx (python-docx) hoặc .pdf (PyMuPDF).
    Ném FileParseError nếu sai định dạng, vượt dung lượng, tệp hỏng hoặc PDF scan (< 20 ký tự).
    """
    # TODO (T4.1, T4.2): Cài đặt parser đa định dạng và kiểm tra ngoại lệ.
    raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.1 - T4.2.")
