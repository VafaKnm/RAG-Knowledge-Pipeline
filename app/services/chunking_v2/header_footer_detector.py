from __future__ import annotations

from collections import Counter, defaultdict

from app.core.config import settings

from .line_builder import normalize_for_compare
from .types import DocumentLine


def mark_repeated_headers_footers(lines: list[DocumentLine]) -> dict[str, object]:
    """
    Deterministic repeated header/footer detector.

    It only marks lines in the top/bottom page bands, and only when the normalized line repeats
    across enough pages. The raw text is not deleted from artifacts; it is excluded from chunk text.
    """
    pages: dict[int, list[DocumentLine]] = defaultdict(list)
    for line in lines:
        if line.page_number is None or line.is_blank or line.is_page_marker:
            continue
        pages[int(line.page_number)].append(line)

    total_pages = len(pages)
    if total_pages < max(2, int(getattr(settings, "hybrid_header_footer_min_pages", 3))):
        return {
            "total_pages": total_pages,
            "marked_lines": 0,
            "repeated_candidates": [],
        }

    top_n = max(1, int(getattr(settings, "hybrid_header_footer_top_lines", 3)))
    bottom_n = max(1, int(getattr(settings, "hybrid_header_footer_bottom_lines", 3)))
    min_ratio = float(getattr(settings, "hybrid_header_footer_min_ratio", 0.30))
    min_count = max(2, int(total_pages * min_ratio))

    counter: Counter[str] = Counter()
    line_ids_by_norm: dict[str, list[int]] = defaultdict(list)

    for page_lines in pages.values():
        candidates = page_lines[:top_n]
        if bottom_n:
            candidates = candidates + page_lines[-bottom_n:]

        seen_on_page: set[str] = set()
        for line in candidates:
            norm = normalize_for_compare(line.text)
            if len(norm) < 2:
                continue
            if norm in seen_on_page:
                continue
            seen_on_page.add(norm)
            counter[norm] += 1
            line_ids_by_norm[norm].append(line.line_id)

    repeated = {norm for norm, count in counter.items() if count >= min_count}

    marked = 0
    for line in lines:
        if line.page_number is None or line.is_blank or line.is_page_marker:
            continue
        norm = normalize_for_compare(line.text)
        if norm in repeated:
            line.is_header_footer = True
            marked += 1

    repeated_candidates = [
        {
            "normalized": norm,
            "count": counter[norm],
            "line_ids_preview": line_ids_by_norm[norm][:10],
        }
        for norm in sorted(repeated, key=lambda x: (-counter[x], x))
    ]

    return {
        "total_pages": total_pages,
        "marked_lines": marked,
        "min_count": min_count,
        "repeated_candidates": repeated_candidates[:50],
    }
