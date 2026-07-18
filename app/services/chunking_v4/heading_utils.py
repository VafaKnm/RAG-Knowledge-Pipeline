from __future__ import annotations

import re
from typing import Any

_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

PARENT_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"فصل\s+[\w\u0600-\u06FF\d]+(?:\s*[-–—ـ:]\s*.+)?"
    r"|بخش\s+[\w\u0600-\u06FF\d]+(?:\s*[-–—ـ:]\s*.+)?"
    r"|باب\s+[\w\u0600-\u06FF\d]+(?:\s*[-–—ـ:]\s*.+)?"
    r"|chapter\s+\w+(?:\s*[-–—:]\s*.+)?"
    r"|section\s+\w+(?:\s*[-–—:]\s*.+)?"
    r"|part\s+\w+(?:\s*[-–—:]\s*.+)?"
    r")\s*$",
    flags=re.IGNORECASE,
)

ARTICLE_HEADING_RE = re.compile(
    r"^\s*(?:ماده|تبصره|بند)\s*[\w\u0600-\u06FF\d]+[.)،:\-–—\s]?.*",
    flags=re.IGNORECASE,
)

NUMBERED_MAJOR_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+){0,2}|[۰-۹]+(?:\.[۰-۹]+){0,2})\s*[-–—:]\s+\S.+$",
    flags=re.IGNORECASE,
)


def normalize_text_key(text: str | None) -> str:
    value = str(text or "").translate(_PERSIAN_DIGITS)
    value = value.replace("ي", "ی").replace("ك", "ک")
    value = value.replace("ـ", "-")
    value = re.sub(r"\s*[-–—]+\s*", " - ", value)
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def clean_heading_text(text: str | None, *, max_chars: int = 220) -> str:
    value = str(text or "")
    value = value.replace("\u200c", " ")
    value = re.sub(r"\s+", " ", value).strip()
    value = value.strip("-–—:：؛،. ")
    return value[:max_chars].strip()


def infer_unit_type_from_text(text: str | None, *, layout_type: str | None = None) -> str:
    cleaned = clean_heading_text(text)
    layout = str(layout_type or "").lower()

    if not cleaned:
        return "paragraph"

    if is_parent_heading(cleaned):
        return "parent_heading"

    if ARTICLE_HEADING_RE.match(cleaned):
        return "article_heading"

    if layout == "heading" or NUMBERED_MAJOR_RE.match(cleaned):
        return "local_heading"

    if layout in {"table", "list", "procedure", "form", "qa", "code"}:
        return layout

    return "paragraph"


def is_parent_heading(text: str | None) -> bool:
    cleaned = clean_heading_text(text)
    if not cleaned or len(cleaned) > 180:
        return False
    return bool(PARENT_HEADING_RE.match(cleaned))


def is_article_heading(text: str | None) -> bool:
    return bool(ARTICLE_HEADING_RE.match(clean_heading_text(text)))


def evidence_confidence(*, unit_type: str, layout_confidence: float | None = None, text: str = "") -> float:
    base = 0.70
    if unit_type == "parent_heading":
        base = 0.92
    elif is_parent_heading(text):
        base = 0.88

    if isinstance(layout_confidence, (int, float)):
        base = (base * 0.75) + (float(layout_confidence) * 0.25)

    return round(max(0.0, min(1.0, base)), 4)


def text_preview(text: str | None, *, max_chars: int = 320) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    return value[:max_chars]


def safe_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except Exception:
        return default
