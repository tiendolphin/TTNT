"""
feedback.py — Gemini API Score-grounded Feedback Engine và cơ chế Local Fallback khi offline.

Tham chiếu đặc tả: docs/SYSTEM_SPECIFICATION.md (Mục 3.4 & 7.3)
Taskboard: T4.4, T4.5
"""

from dataclasses import dataclass, field

from scorer import ScoreResult


@dataclass
class SuggestionItem:
    criterion: str       # "grammar" | "vocabulary" | "coherence"
    original_text: str
    suggested_text: str
    explanation: str


@dataclass
class FeedbackResult:
    source: str          # "Gemini AI" | "Local Fallback"
    summary: str
    grammar_comment: str
    vocabulary_comment: str
    coherence_comment: str
    suggestions: list[SuggestionItem] = field(default_factory=list)
    warning: str | None = None


class FeedbackEngine:
    """Sinh nhận xét chi tiết & gợi ý sửa lỗi neo theo 4 điểm cố định từ DeBERTa-v3."""

    def __init__(self, api_key: str | None = None, model_name: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key
        self.model_name = model_name

    def generate(
        self,
        prompt_text: str,
        essay_text: str,
        scores: ScoreResult,
        use_gemini: bool = True,
    ) -> FeedbackResult:
        """Gọi Gemini API (JSON Schema cố định, timeout 15s); tự động fallback khi lỗi/offline."""
        # TODO (T4.4): Triển khai gọi google-genai kèm Score-grounded Prompting.
        raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.4.")

    def generate_fallback(
        self,
        essay_text: str,
        scores: ScoreResult,
        reason: str = "",
    ) -> FeedbackResult:
        """Sinh nhận xét cục bộ theo khung mức điểm và thống kê văn bản (không cần Internet)."""
        # TODO (T4.5): Triển khai nhận xét Local Fallback theo khung rubric 0-10.
        raise NotImplementedError("Sẽ được triển khai ở tác vụ T4.5.")
