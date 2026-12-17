"""
file_parser.py — Trích xuất văn bản đa định dạng (.txt, .docx, .pdf) và thống kê cơ bản.

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 2.4, 7.1 & 9.2)
Taskboard: T4.1, T4.2

Lưu ý khoa học (docs/agents.md):
- KHÔNG xóa stopwords, KHÔNG stemming/lemmatization và KHÔNG tự động sửa chính tả
  bài luận đầu vào nhằm giữ nguyên tín hiệu về ngữ pháp và từ vựng cho mô hình chấm điểm.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".txt", ".docx", ".pdf")
DEFAULT_MAX_SIZE_MB: float = 5.0
MIN_PDF_TEXT_CHARS: int = 20
MIN_RECOMMENDED_WORDS: int = 30
MIN_ENGLISH_ALPHA_RATIO: float = 0.90

_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|eg|ie|No|Fig|Vol|Inc|Ltd|Co|U\.S|U\.K|Ph\.D|e\.g|i\.e|a\.m|p\.m)\.",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?…]+")


class FileParseError(Exception):
    """Ngoại lệ phát sinh khi tệp bài luận không hợp lệ, hỏng hoặc PDF ảnh quét."""


@dataclass
class ParsedEssay:
    filename: str
    source_format: str  # "txt" | "docx" | "pdf"
    text: str
    word_count: int
    sentence_count: int


def normalize_text(text: str) -> str:
    """
    Chuẩn hóa nhẹ định dạng UTF-8 (NFC, bỏ BOM/ký tự rỗng, đồng bộ dấu xuống dòng,
    gọn khoảng trắng thừa) nhưng giữ nguyên hoàn toàn chính tả, chữ hoa/thường và dấu câu gốc.
    """
    if not text:
        return ""

    cleaned = text.replace("\ufeff", "").replace("\u200b", "").replace("\x00", "")
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    cleaned = cleaned.replace("\xa0", " ").replace("\t", " ")

    lines = [re.sub(r" {2,}", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def compute_text_stats(text: str) -> dict[str, float | int]:
    """
    Tính các thống kê ngôn ngữ cơ bản:
    - word_count: Tổng số từ
    - sentence_count: Tổng số câu
    - avg_sentence_length: Độ dài câu trung bình (từ/câu)
    - type_token_ratio: Độ đa dạng từ vựng (TTR = số từ duy nhất / tổng số từ)
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return {
            "word_count": 0,
            "sentence_count": 0,
            "avg_sentence_length": 0.0,
            "type_token_ratio": 0.0,
        }

    words = _WORD_RE.findall(cleaned)
    word_count = len(words)
    if word_count == 0:
        return {
            "word_count": 0,
            "sentence_count": 0,
            "avg_sentence_length": 0.0,
            "type_token_ratio": 0.0,
        }

    # Che dấu chấm trong URL, email, số thập phân và từ viết tắt phổ biến trước khi tách câu
    sentence_count = 0
    for paragraph in re.split(r"\n{2,}", cleaned):
        para = paragraph.strip()
        if not para:
            continue
        masked = _URL_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), para)
        masked = _EMAIL_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), masked)
        masked = _DECIMAL_DOT_RE.sub("<DOT>", masked)
        masked = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), masked)

        for seg in _SENTENCE_SPLIT_RE.split(masked):
            if _WORD_RE.search(seg.replace("<DOT>", " ")):
                sentence_count += 1

    if sentence_count == 0:
        sentence_count = 1

    unique_words = {w.lower() for w in words}
    avg_sentence_length = round(word_count / sentence_count, 1)
    type_token_ratio = round(len(unique_words) / word_count, 3)

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": avg_sentence_length,
        "type_token_ratio": type_token_ratio,
    }


def check_essay_warnings(text: str) -> list[str]:
    """
    Kiểm tra các cảnh báo mềm theo Mục 9.2 đặc tả (không chặn chấm bài):
    - Bài luận quá ngắn (< 30 từ)
    - Văn bản có dấu hiệu không phải tiếng Anh (tỷ lệ chữ cái Latin ASCII thấp)
    """
    warnings: list[str] = []
    cleaned = normalize_text(text)
    if not cleaned:
        return warnings

    stats = compute_text_stats(cleaned)
    word_count = int(stats["word_count"])
    if 0 < word_count < MIN_RECOMMENDED_WORDS:
        warnings.append(
            f"Bài luận khá ngắn ({word_count} từ < {MIN_RECOMMENDED_WORDS} từ); "
            "độ tin cậy của điểm số có thể thấp."
        )

    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    if len(alpha_chars) >= 20:
        ascii_alpha = sum(1 for ch in alpha_chars if "a" <= ch.lower() <= "z")
        ascii_ratio = ascii_alpha / len(alpha_chars)
        if ascii_ratio < MIN_ENGLISH_ALPHA_RATIO:
            warnings.append(
                f"Văn bản có thể không phải tiếng Anh (tỷ lệ ký tự Latin ASCII: {ascii_ratio:.0%}); "
                "mô hình được huấn luyện cho bài luận tiếng Anh."
            )

    return warnings


def _read_txt(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise FileParseError(f"Không thể đọc tệp '{path.name}': {exc}") from exc

    # Ưu tiên giải mã theo BOM nếu là UTF-32 hoặc UTF-16
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        try:
            return raw.decode("utf-32")
        except UnicodeDecodeError as exc:
            raise FileParseError(f"Tệp '{path.name}' có mã hóa UTF-32 bị lỗi: {exc}") from exc

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise FileParseError(f"Tệp '{path.name}' có mã hóa UTF-16 bị lỗi: {exc}") from exc

    # Chặn tệp nhị phân bị đổi đuôi sang .txt
    if b"\x00" in raw:
        raise FileParseError(
            f"Tệp '{path.name}' chứa dữ liệu nhị phân hoặc bị hỏng, không phải tệp văn bản thuần (.txt)."
        )

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise FileParseError(f"Không thể xác định bảng mã ký tự của tệp '{path.name}'.")


def _extract_table_text(table) -> list[str]:
    blocks: list[str] = []
    seen_tc: set[int] = set()
    for row in table.rows:
        row_parts: list[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tc:
                continue
            seen_tc.add(tc_id)
            cell_text = cell.text.strip()
            if cell_text:
                row_parts.append(cell_text)
        if row_parts:
            blocks.append(" ".join(row_parts))
    return blocks


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise FileParseError(
            "Thiếu thư viện 'python-docx' để đọc tệp .docx. "
            "Vui lòng cài đặt bằng lệnh: pip install python-docx"
        ) from exc

    try:
        doc = Document(str(path))
        parts: list[str] = []

        if hasattr(doc, "iter_inner_content"):
            for item in doc.iter_inner_content():
                if isinstance(item, Paragraph):
                    if item.text.strip():
                        parts.append(item.text)
                elif isinstance(item, Table):
                    parts.extend(_extract_table_text(item))
        else:
            for para in doc.paragraphs:
                if para.text.strip():
                    parts.append(para.text)
            for table in doc.tables:
                parts.extend(_extract_table_text(table))

        return "\n\n".join(parts)
    except FileParseError:
        raise
    except Exception as exc:
        raise FileParseError(
            f"Không thể đọc tệp Word '{path.name}' (tệp có thể bị hỏng hoặc không đúng chuẩn .docx): {exc}"
        ) from exc


def _read_pdf(path: Path) -> str:
    try:
        try:
            import pymupdf  # PyMuPDF >= 1.24.3 / 2.x (tránh FutureWarning từ `fitz`)
        except ImportError:
            import fitz as pymupdf  # Fallback cho PyMuPDF 1.24 cũ
    except ImportError as exc:
        raise FileParseError(
            "Thiếu thư viện 'PyMuPDF' để đọc tệp .pdf. "
            "Vui lòng cài đặt bằng lệnh: pip install PyMuPDF"
        ) from exc

    try:
        with pymupdf.open(str(path)) as doc:
            if doc.is_encrypted and not doc.authenticate(""):
                raise FileParseError(
                    f"File PDF '{path.name}' đang được đặt mật khẩu bảo vệ, không thể trích xuất văn bản."
                )
            pages = [page.get_text("text") or "" for page in doc]
    except FileParseError:
        raise
    except Exception as exc:
        raise FileParseError(
            f"Không thể đọc tệp PDF '{path.name}' (tệp có thể bị hỏng hoặc không hợp lệ): {exc}"
        ) from exc

    combined = normalize_text("\n\n".join(pages))
    if len(combined) < MIN_PDF_TEXT_CHARS:
        raise FileParseError(
            "File PDF không có lớp văn bản (ảnh quét chưa hỗ trợ OCR)."
        )
    return combined


def extract_text_from_file(
    file_path: str | Path,
    max_size_mb: float = DEFAULT_MAX_SIZE_MB,
) -> ParsedEssay:
    """
    Đọc nội dung bài luận từ tệp .txt, .docx (python-docx) hoặc .pdf (PyMuPDF).
    Ném FileParseError nếu sai định dạng, vượt dung lượng, tệp hỏng, rỗng
    hoặc PDF dạng ảnh quét (văn bản trích xuất < 20 ký tự).
    """
    if max_size_mb <= 0:
        raise ValueError("max_size_mb phải lớn hơn 0.")

    path = Path(file_path)
    if not path.exists():
        raise FileParseError(f"Không tìm thấy tệp bài luận: '{path.name}'.")
    if not path.is_file():
        raise FileParseError(f"Đường dẫn '{path.name}' không phải là một tệp hợp lệ.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported_str = ", ".join(SUPPORTED_EXTENSIONS)
        raise FileParseError(
            f"Định dạng tệp '{ext or '(không có đuôi)'}' không được hỗ trợ. "
            f"Chỉ chấp nhận: {supported_str}."
        )

    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        raise FileParseError(f"Không thể kiểm tra dung lượng tệp '{path.name}': {exc}") from exc

    if size_bytes == 0:
        raise FileParseError(f"Tệp bài luận '{path.name}' bị rỗng (0 byte).")

    max_bytes = int(max_size_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise FileParseError(
            f"Tệp '{path.name}' quá lớn ({size_mb:.2f} MB). "
            f"Dung lượng tối đa cho phép là {max_size_mb:.1f} MB."
        )

    if ext == ".txt":
        raw_text = _read_txt(path)
    elif ext == ".docx":
        raw_text = _read_docx(path)
    else:
        raw_text = _read_pdf(path)

    text = normalize_text(raw_text)
    if not text:
        raise FileParseError(f"Tệp bài luận '{path.name}' không chứa nội dung văn bản (rỗng).")

    stats = compute_text_stats(text)
    if int(stats["word_count"]) == 0:
        raise FileParseError(f"Tệp bài luận '{path.name}' không chứa từ ngữ hợp lệ để chấm điểm.")

    return ParsedEssay(
        filename=path.name,
        source_format=ext[1:],
        text=text,
        word_count=int(stats["word_count"]),
        sentence_count=int(stats["sentence_count"]),
    )
