from __future__ import annotations

from pathlib import Path
import re
import unicodedata


_DASH_TRANSLATION = {
    "–": "-",
    "—": "-",
    "−": "-",
    "‐": "-",
    "-": "-",
}


def normalize_source_name(source_name: str | None) -> str:
    value = unicodedata.normalize("NFKC", str(source_name or "")).strip()

    for src, dst in _DASH_TRANSLATION.items():
        value = value.replace(src, dst)

    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"\s*-\s*", "-", value)
    return value


def source_stem(source_name: str | None) -> str:
    normalized = normalize_source_name(source_name)
    if not normalized:
        return ""

    # pathlib handles .docx/.doc and keeps Persian names safely.
    return normalize_source_name(Path(normalized).stem)


def build_revision_key(source_name: str | None) -> str | None:
    """
    Customer rule:
    If a full document code is a-bbb-cc-ddd-e, the revision key is a-bbb-cc-ddd.

    Examples:
      L-BSS-WI-166-1.docx -> L-BSS-WI-166
      L-BSS-WI-166-0.docx -> L-BSS-WI-166
      L-EFP-RG-102-2.docx -> L-EFP-RG-102
      L-EFP-RG-102.doc    -> L-EFP-RG-102
    """
    stem = source_stem(source_name)
    if not stem:
        return None

    parts = [p for p in stem.split("-") if p]

    if len(parts) >= 5:
        return "-".join(parts[:4])

    if len(parts) == 4:
        return "-".join(parts)

    # For non-standard names, use the normalized stem.
    # This keeps exact-name replacement safe while still storing a value.
    return stem
