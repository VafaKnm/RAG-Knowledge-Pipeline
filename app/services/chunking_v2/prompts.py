from __future__ import annotations

import json
from typing import Iterable

from app.core.config import settings

from .types import DocumentLine


LAYOUT_TYPES = [
    "heading",
    "paragraph",
    "list",
    "procedure",
    "table",
    "form",
    "qa",
    "code",
    "formula",
    "caption",
    "header_footer",
    "noise",
]

SPLIT_POLICIES = [
    "never",
    "between_sentences",
    "between_items",
    "between_rows",
    "between_fields",
    "free",
]


def format_lines_for_prompt(lines: Iterable[DocumentLine]) -> str:
    rendered: list[str] = []
    for line in lines:
        page = line.page_number if line.page_number is not None else "?"
        rendered.append(f"[PAGE {page}][LINE {line.line_id:06d}] {line.text}")
    return "\n".join(rendered)


def build_layout_prompt(*, window_id: str, lines: list[DocumentLine]) -> str:
    schema = {
        "document_window_id": window_id,
        "blocks": [
            {
                "block_id": "b001",
                "type": "heading|paragraph|list|procedure|table|form|qa|code|formula|caption|header_footer|noise",
                "start_line": 1,
                "end_line": 4,
                "confidence": 0.0,
                "keep_together": True,
                "split_policy": "never|between_sentences|between_items|between_rows|between_fields|free",
                "belongs_to_previous_block": False,
                "reason": "short reason",
                "items": [{"start_line": 2, "end_line": 3, "marker": "1"}],
                "header_lines": [1],
                "row_ranges": [{"start_line": 2, "end_line": 2}],
            }
        ],
    }

    return f"""
You are a production-grade LLM-assisted layout parser for a RAG ingestion pipeline.

Language: {settings.language}

Task:
Group the numbered OCR lines into structural blocks.
You MUST NOT rewrite, correct, translate, summarize, or generate document text.
Return only line id spans and labels.

Allowed block types:
{json.dumps(LAYOUT_TYPES, ensure_ascii=False)}

Allowed split policies:
{json.dumps(SPLIT_POLICIES, ensure_ascii=False)}

Rules:
- Every meaningful input line should belong to exactly one block.
- Use global LINE ids exactly as shown in the input.
- Do not invent line ids.
- Keep headings as separate heading blocks when they are actual document structure.
- Do not mark a normal body sentence as heading only because it is important.
- A heading is usually short, standalone, and introduces following content.
- If a line is a continuation of the previous line/sentence, keep it in the same paragraph/list/table block.
- Detect tables by row/column structure, repeated delimiters, aligned values, or OCR table-like structure.
- Detect lists/procedures by numbered/bulleted/lettered items, step-like instructions, or repeated item structure.
- Mark tables, procedures, formulas, forms, and captions as keep_together=true when possible.
- If a table/procedure/list is too long, split_policy should be between_rows or between_items, not free.
- If a line is a repeated header/footer/page marker/noise, mark it as header_footer or noise.
- If unsure, use paragraph with lower confidence.
- Output must be valid JSON only. No markdown. No explanation.
- Root object must contain document_window_id and blocks.

Output schema:
{json.dumps(schema, ensure_ascii=False, indent=2)}

Input lines:
<<<LINES_START
{format_lines_for_prompt(lines)}
LINES_END>>>
""".strip()


def build_metadata_prompt(*, chunk_text: str, section_path: list[str], block_types: list[str]) -> str:
    schema = {
        "title": "short meaningful title in the same language as the input",
        "summary": "2 to 5 concise sentences based only on this chunk",
        "keywords": ["keyword 1", "keyword 2"],
        "positive_questions": ["natural Persian question answerable directly by this chunk"],
        "negative_questions": ["negative or misconception-style Persian question this chunk can correct"],
        "topics": ["topic 1", "topic 2"],
        "entities": ["explicit named entity only"],
        "references": ["explicit article/section/table/date/code reference only"],
        "metadata": {
            "topic": "main topic",
            "section_path": section_path,
            "content_type": "paragraph|table|list|qa|code|form|mixed",
            "starts_with_heading": False,
            "semantic_boundary_reason": "why this is a coherent retrieval unit",
            "split_confidence": 0.0,
        },
    }

    clipped = chunk_text[: int(getattr(settings, "hybrid_metadata_max_input_chars", 6000))]

    return f"""
You are a strict metadata generator for RAG chunks.

Language: {settings.language}

Task:
Generate retrieval metadata for the given chunk only.
Do not invent facts.
Do not use information outside the chunk.
Do not rewrite the chunk text.
Return valid JSON only.

Known section_path produced by the chunker:
{json.dumps(section_path, ensure_ascii=False)}

Detected block_types:
{json.dumps(block_types, ensure_ascii=False)}

Important structural rule:
- metadata.section_path MUST be exactly the Known section_path above.
- Do not add body lines, neighboring headings, previous chunk lines, formulas, page markers, or inferred labels to metadata.section_path.
- You may describe the topic in metadata.topic, title, summary, topics, and keywords.
- Structural fields such as page/line ranges, block_types, parent/dependency relations, and section_path are owned by code, not by you.

Rules:
- title must be meaningful and in the same language as the chunk.
- summary must describe only this chunk.
- keywords: 8 to 20 useful retrieval keywords if possible.
- positive_questions: 3 to 7 natural Persian user questions answerable from this chunk.
- negative_questions: 2 to 5 inverse/misconception questions this chunk can correct.
- entities: only explicitly visible named entities.
- references: only explicit article numbers, section numbers, table numbers, dates, document codes, standards, or legal references.
- If nothing is available for a field, return an empty list or empty string.

Output schema:
{json.dumps(schema, ensure_ascii=False, indent=2)}

Chunk text:
<<<CHUNK_START
{clipped}
CHUNK_END>>>
""".strip()
