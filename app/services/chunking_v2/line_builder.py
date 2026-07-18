from __future__ import annotations

import re
from typing import Iterable

from .types import DocumentLine


PAGE_MARKER_RE = re.compile(
    r"^=+\s*PAGE\s+(?P<page>\d+)\s+(START|END)\s*=+$",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t ]+\n", "\n", text)
    text = re.sub(r"\n{5,}", "\n\n\n", text)
    return text.strip()


def normalize_for_compare(text: str) -> str:
    text = text or ""
    replacements = {
        "ي": "ی",
        "ك": "ک",
        "ۀ": "ه",
        "ة": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "آ": "ا",
        "\u200c": " ",
        "\u200f": "",
        "\u200e": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    fa_digits = "۰۱۲۳۴۵۶۷۸۹"
    ar_digits = "٠١٢٣٤٥٦٧٨٩"
    en_digits = "0123456789"
    for f, e in zip(fa_digits, en_digits):
        text = text.replace(f, e)
    for a, e in zip(ar_digits, en_digits):
        text = text.replace(a, e)

    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[^\w\u0600-\u06FF]+", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def build_page_aware_lines(text: str) -> list[DocumentLine]:
    """
    Converts OCR text into stable page-aware line objects.

    The final chunk text is always reconstructed from these line objects; the LLM only sees line ids.
    """
    normalized = normalize_text(text)
    lines: list[DocumentLine] = []
    cursor = 0
    current_page: int | None = None
    line_id = 1

    for raw_line in normalized.splitlines(keepends=True):
        line_start = cursor
        cursor += len(raw_line)
        line_no_newline = raw_line.rstrip("\n")
        line_text = line_no_newline.strip()

        marker = PAGE_MARKER_RE.match(line_text)
        is_marker = marker is not None
        if marker:
            current_page = int(marker.group("page"))

        line = DocumentLine(
            line_id=line_id,
            page_number=current_page,
            text=line_text,
            start_char=line_start,
            end_char=line_start + len(line_no_newline),
            is_page_marker=is_marker,
            is_blank=not bool(line_text),
        )
        lines.append(line)
        line_id += 1

    # If the source had no trailing newline and splitlines returned nothing.
    if normalized and not lines:
        lines.append(
            DocumentLine(
                line_id=1,
                page_number=None,
                text=normalized,
                start_char=0,
                end_char=len(normalized),
            )
        )

    return lines


def meaningful_lines(lines: Iterable[DocumentLine]) -> list[DocumentLine]:
    return [
        line for line in lines
        if line.text.strip() and not line.is_page_marker and not line.is_header_footer
    ]


def lines_to_text(lines: Iterable[DocumentLine]) -> str:
    selected = [line.text.strip() for line in lines if line.text.strip()]
    return "\n".join(selected).strip()
