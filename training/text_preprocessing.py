"""
training/text_preprocessing.py — Chuẩn hóa thẻ ẩn danh ASAP (@PERSON1, @CAPS1...) và sửa lỗi mã hóa ký tự.

Nguyên tắc nghiêm ngặt (docs/SYSTEM_SPECIFICATION.md Mục 2.4 & docs/agents.md Mục 2.5):
- Thay thế toàn bộ 14 nhóm thẻ ẩn danh đặc thù của ASAP bằng từ tiếng Anh tự nhiên tương đương
  để giảm lệch miền (domain shift) khi chấm bài luận thực tế của học sinh.
- Sửa các ký tự điều khiển C1 (cp1252/mojibake dấu nháy cong) do mã hóa tệp gốc ISO-8859-1.
- TUYỆT ĐỐI KHÔNG sửa lỗi chính tả, KHÔNG xóa stopwords, KHÔNG stemming/lemmatization
  và KHÔNG xóa dấu câu để giữ nguyên tín hiệu về Ngữ pháp và Từ vựng của bài luận.

Taskboard: T1.6 [P0]
"""

from __future__ import annotations

import re
from collections import Counter

# Các mẫu ký tự lỗi mã hóa (UTF-8 mojibake & Windows-1252 C1 control bytes khi đọc bằng ISO-8859-1)
_MOJIBAKE_AND_CP1252_MAP: tuple[tuple[str, str], ...] = (
    # UTF-8 3-byte punctuation bị đọc dưới dạng Latin-1
    ("\u00e2\u0080\u0099", "'"),
    ("\u00e2\u0080\u0098", "'"),
    ("\u00e2\u0080\u009c", '"'),
    ("\u00e2\u0080\u009d", '"'),
    ("\u00e2\u0080\u0093", "-"),
    ("\u00e2\u0080\u0094", "-"),
    ("\u00e2\u0080\u00a6", "..."),
    # Windows-1252 bytes 0x80..0x9F bị đọc dưới dạng ISO-8859-1
    ("\u0091", "'"),
    ("\u0092", "'"),
    ("\u0093", '"'),
    ("\u0094", '"'),
    ("\u0096", "-"),
    ("\u0097", "-"),
    ("\u0085", "..."),
    ("\u00a0", " "),
)

# 14 nhóm thẻ ẩn danh chính thức xuất hiện trong toàn bộ 12.978 bài luận ASAP
ASAP_ENTITY_NAMES: tuple[str, ...] = (
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "DATE",
    "CAPS",
    "NUM",
    "MONTH",
    "PERCENT",
    "TIME",
    "MONEY",
    "DR",
    "STATE",
    "CITY",
    "EMAIL",
)

# Regex bắt chặt 14 nhóm thẻ ẩn danh ASAP (kèm chỉ số số nguyên tùy chọn như @PERSON1, @CAPS12)
ASAP_ENTITY_PATTERN = re.compile(
    r"@(" + "|".join(ASAP_ENTITY_NAMES) + r")\d*"
)

# Tách 2 thẻ dính liền nhau (ví dụ: @MONEY3@NUM3 -> @MONEY3 @NUM3)
_ADJACENT_ENTITY_PATTERN = re.compile(
    r"(@(?:" + "|".join(ASAP_ENTITY_NAMES) + r")\d*)(?=@(?:" + "|".join(ASAP_ENTITY_NAMES) + r")\d*)"
)

# Các từ hạn định đứng ngay trước để tránh lặp "the the organization" / "a the city"
_DETERMINERS = frozenset({
    "the", "a", "an", "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their",
    "each", "every", "some", "any", "another", "no",
})

# Ngữ cảnh đứng ngay trước @MONTH chỉ tên tháng (ngược lại phần lớn @MONTH trong ASAP là động từ "may")
_MONTH_PRECEDING_WORDS = frozenset({
    "in", "on", "of", "by", "since", "until", "till", "during",
    "from", "through", "before", "after", "last", "next", "this",
    "every", "around", "late", "early", "mid",
})

_PREV_WORD_PATTERN = re.compile(r"([A-Za-z]+)\s+$")


def repair_encoding_artifacts(text: str) -> str:
    """Khôi phục dấu nháy/dấu gạch ngang bị lỗi mã hóa cp1252/UTF-8 mojibake mà không sửa chính tả."""
    if not isinstance(text, str) or not text:
        return ""
    repaired = text
    for bad_seq, clean_char in _MOJIBAKE_AND_CP1252_MAP:
        if bad_seq in repaired:
            repaired = repaired.replace(bad_seq, clean_char)
    return repaired


def normalize_asap_entities(text: str) -> str:
    """
    Thay thế các thẻ ẩn danh ASAP (@PERSON1, @ORGANIZATION1, @LOCATION1, @DATE1, @CAPS1, @NUM1...)
    bằng từ tiếng Anh tự nhiên tương đương theo Mục 2.4 của docs/SYSTEM_SPECIFICATION.md.

    - Giữ nguyên tuyệt đối lỗi chính tả, ngữ pháp, stopwords và dấu câu gốc của bài luận.
    - Tránh lặp mạo từ ("the @ORGANIZATION1" -> "the organization", không tạo "the the organization").
    - Xử lý ngữ cảnh cho @MONTH ("in @MONTH1" -> "in May", "they @MONTH1 not" -> "they may not").
    """
    if not isinstance(text, str) or not text:
        return ""

    # Bước 1: Chèn 1 khoảng trắng nếu hai thẻ ẩn danh dính sát nhau (VD: @MONEY3@NUM3)
    work = _ADJACENT_ENTITY_PATTERN.sub(r"\1 ", text)

    def _replace_match(match: re.Match[str]) -> str:
        tag = match.group(1)
        start = match.start()
        end = match.end()

        prefix_slice = work[max(0, start - 24):start]
        prev_word_m = _PREV_WORD_PATTERN.search(prefix_slice)
        prev_word = prev_word_m.group(1).lower() if prev_word_m else ""
        prev_char = work[start - 1] if start > 0 else ""
        next_char = work[end] if end < len(work) else ""

        if tag == "PERSON":
            return "Alex"
        if tag == "ORGANIZATION":
            return "organization" if prev_word in _DETERMINERS else "the organization"
        if tag == "LOCATION":
            return "city" if prev_word in _DETERMINERS else "the city"
        if tag == "DATE":
            return "date" if prev_word in _DETERMINERS else "the date"
        if tag == "CAPS":
            return "Term"
        if tag == "NUM":
            return "10"
        if tag == "MONTH":
            # Trong ASAP, bộ ẩn danh thường gắn nhầm động từ khuyết thiếu "may" thành @MONTH1
            at_sentence_start = start == 0 or bool(re.search(r"[.!?]\s+$", prefix_slice))
            if prev_word in _MONTH_PRECEDING_WORDS or at_sentence_start:
                return "May"
            return "may"
        if tag == "PERCENT":
            return "50" if next_char == "%" else "50%"
        if tag == "TIME":
            return "3:00"
        if tag == "MONEY":
            return "50" if prev_char == "$" else "$50"
        if tag == "DR":
            return "Smith"
        if tag == "STATE":
            return "California"
        if tag == "CITY":
            return "Boston"
        if tag == "EMAIL":
            return "alex@example.com"
        return "Term"

    return ASAP_ENTITY_PATTERN.sub(_replace_match, work)


def preprocess_asap_essay(text: str) -> str:
    """Chuỗi tiền xử lý chuẩn cho tập huấn luyện ASAP (T1.6): sửa lỗi mã hóa ký tự + chuẩn hóa thẻ @ENTITY."""
    repaired = repair_encoding_artifacts(text)
    normalized = normalize_asap_entities(repaired)
    return normalized


def count_asap_entities(text: str) -> int:
    """Đếm số lượt thẻ ẩn danh ASAP còn tồn tại trong văn bản."""
    if not isinstance(text, str) or not text:
        return 0
    return len(ASAP_ENTITY_PATTERN.findall(text))


def summarize_entity_counts(texts: list[str] | tuple[str, ...]) -> dict[str, int]:
    """Thống kê số lượt xuất hiện theo từng nhóm thẻ ẩn danh ASAP trên một danh sách bài luận."""
    counter: Counter[str] = Counter()
    for text in texts:
        if isinstance(text, str):
            counter.update(ASAP_ENTITY_PATTERN.findall(text))
    return dict(counter.most_common())
