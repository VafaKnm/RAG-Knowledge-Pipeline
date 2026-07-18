from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

from app.core.config import settings


class RelationBuilder:
    """
    Adds content-agnostic relational metadata to already-built chunks.

    v3 step1.1 cleanup rules:
    - Remove pipeline/OCR wrapper markers from text-like fields.
    - Keep overlap in embedding_text only when the chunk is actually dependent on
      the previous chunk. Otherwise retrieval expansion should provide context.
    - Sanitize section_path as a breadcrumb signal only. It is NOT used as a hard
      rule to force split or to cut dependency.
    - Build clean parent/context embedding_text without duplicate titles/markers.
    """

    _MARKER_LINE_RE = re.compile(
        r"^\s*=+\s*(?:DOCUMENT\b.*?\b(?:START|END)|PAGE\s+\d+\s+(?:START|END))\s*=+\s*$",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    _MULTI_BLANK_RE = re.compile(r"\n{3,}")
    _SPACE_RE = re.compile(r"\s+")

    def __init__(self) -> None:
        self.sibling_window = max(0, int(getattr(settings, "hybrid_context_sibling_window", 1)))
        self.parent_summary_max_chars = max(200, int(getattr(settings, "hybrid_context_parent_summary_max_chars", 1200)))
        self.max_children = max(10, int(getattr(settings, "hybrid_context_unit_max_children", 200)))
        self.cleanup_noise_markers = bool(getattr(settings, "hybrid_cleanup_noise_markers_enabled", True))
        self.overlap_only_for_dependencies = bool(getattr(settings, "hybrid_overlap_only_for_dependencies", True))
        self.clean_section_path_enabled = bool(getattr(settings, "hybrid_clean_section_path_enabled", True))
        self.clean_section_path_max_items = max(1, int(getattr(settings, "hybrid_clean_section_path_max_items", 3)))
        self.clean_section_path_max_item_chars = max(40, int(getattr(settings, "hybrid_clean_section_path_max_item_chars", 140)))

        # v3 step1.2:
        # Dependency is a soft score, not a hard rule.
        self.dependency_confidence_threshold = float(getattr(settings, "hybrid_dependency_confidence_threshold", 0.58))
        self.dependency_same_parent_weight = float(getattr(settings, "hybrid_dependency_same_parent_weight", 0.22))
        self.dependency_same_section_weight = float(getattr(settings, "hybrid_dependency_same_section_weight", 0.18))
        self.dependency_continuation_weight = float(getattr(settings, "hybrid_dependency_continuation_weight", 0.34))
        self.dependency_previous_open_weight = float(getattr(settings, "hybrid_dependency_previous_open_weight", 0.16))
        self.dependency_overlap_weight = float(getattr(settings, "hybrid_dependency_overlap_weight", 0.10))
        self.dependency_heading_penalty = float(getattr(settings, "hybrid_dependency_heading_penalty", 0.18))
        self.dependency_store_debug = bool(getattr(settings, "hybrid_dependency_store_debug", True))

        self.prefer_chunk_start_headings_for_section_path = bool(
            getattr(settings, "hybrid_prefer_chunk_start_headings_for_section_path", True)
        )
        self.section_path_start_scan_lines = max(1, int(getattr(settings, "hybrid_section_path_start_scan_lines", 8)))

    def enrich(
        self,
        chunks: list[dict[str, Any]],
        *,
        job_id: str,
        source_name: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        if not chunks:
            return [], [], [], {"enabled": True, "chunks": 0, "context_units": 0, "relations": 0}

        prepared: list[dict[str, Any]] = []
        group_to_indices: dict[str, list[int]] = defaultdict(list)

        for idx, original in enumerate(chunks):
            chunk = dict(original)
            chunk = self._clean_text_fields(chunk)
            metadata = dict(chunk.get("metadata") or {})

            raw_section_path = self._safe_str_list(metadata.get("section_path"), max_items=12)
            section_path = self._derive_section_path(raw_section_path=raw_section_path, chunk=chunk)
            if raw_section_path != section_path:
                metadata["raw_section_path"] = raw_section_path
                metadata["section_path"] = section_path
                metadata["section_path_sanitized"] = True
            else:
                metadata["section_path"] = section_path
                metadata.setdefault("section_path_sanitized", False)

            chunk["metadata"] = metadata

            chunk_id = str(chunk.get("chunk_id") or f"chunk_{idx + 1:05d}")
            group_key = self._context_group_key(section_path=section_path, chunk=chunk, fallback=f"source:{source_name or job_id}")
            context_group_id = self._stable_id("grp", job_id, group_key)
            parent_id = self._stable_id("ctx", job_id, group_key)

            starts_with_heading = bool(metadata.get("starts_with_heading"))
            role = self._infer_role(
                chunk=chunk,
                metadata=metadata,
                section_path=section_path,
                starts_with_heading=starts_with_heading,
            )

            relation_payload = {
                "role": role,
                "parent_id": parent_id,
                "context_group_id": context_group_id,
                "ancestor_ids": self._ancestor_ids(job_id=job_id, section_path=section_path),
                "depends_on_previous": False,
                "depends_on_ids": [],
                "prev_chunk_id": None,
                "next_chunk_id": None,
                "sibling_ids": [],
                "context_policy": {
                    "include_parent": bool(section_path),
                    "include_dependencies": False,
                    "include_previous": False,
                    "include_next": False,
                    "sibling_window": self.sibling_window,
                },
            }

            chunk.update(relation_payload)
            metadata.update(
                {
                    "role": role,
                    "parent_id": parent_id,
                    "context_group_id": context_group_id,
                    "ancestor_ids": relation_payload["ancestor_ids"],
                    "context_policy": relation_payload["context_policy"],
                }
            )
            chunk["metadata"] = metadata

            prepared.append(chunk)
            group_to_indices[parent_id].append(idx)

        # Fill navigation and dependency relations after all chunks have stable ids.
        for idx, chunk in enumerate(prepared):
            metadata = dict(chunk.get("metadata") or {})
            parent_id = str(chunk.get("parent_id") or "")
            group_indices = group_to_indices.get(parent_id, [])
            position_in_group = group_indices.index(idx) if idx in group_indices else -1

            prev_chunk = prepared[idx - 1] if idx > 0 else None
            next_chunk = prepared[idx + 1] if idx + 1 < len(prepared) else None
            prev_id = str(prev_chunk.get("chunk_id")) if prev_chunk else None
            next_id = str(next_chunk.get("chunk_id")) if next_chunk else None

            dependency_decision = self._dependency_decision(
                current=chunk,
                previous=prev_chunk,
                same_parent=bool(prev_chunk and prev_chunk.get("parent_id") == parent_id),
            )
            depends_on_previous = bool(dependency_decision["depends_on_previous"])
            depends_on_ids = [prev_id] if depends_on_previous and prev_id else []

            sibling_ids: list[str] = []
            if position_in_group >= 0 and self.sibling_window > 0:
                lo = max(0, position_in_group - self.sibling_window)
                hi = min(len(group_indices), position_in_group + self.sibling_window + 1)
                for sibling_index in group_indices[lo:hi]:
                    if sibling_index == idx:
                        continue
                    sibling_ids.append(str(prepared[sibling_index].get("chunk_id")))

            context_policy = dict(chunk.get("context_policy") or {})
            context_policy["include_parent"] = bool(chunk.get("parent_id"))
            context_policy["include_dependencies"] = bool(depends_on_ids)
            context_policy["include_previous"] = bool(depends_on_previous)
            context_policy["include_next"] = False
            context_policy["sibling_window"] = self.sibling_window

            chunk.update(
                {
                    "depends_on_previous": depends_on_previous,
                    "depends_on_ids": depends_on_ids,
                    "prev_chunk_id": prev_id,
                    "next_chunk_id": next_id,
                    "sibling_ids": sibling_ids,
                    "context_policy": context_policy,
                }
            )
            dependency_debug = {}
            if self.dependency_store_debug:
                dependency_debug = {
                    "dependency_confidence": dependency_decision.get("confidence"),
                    "dependency_reasons": dependency_decision.get("reasons") or [],
                    "dependency_negative_reasons": dependency_decision.get("negative_reasons") or [],
                }

            metadata.update(
                {
                    "depends_on_previous": depends_on_previous,
                    "depends_on_ids": depends_on_ids,
                    "prev_chunk_id": prev_id,
                    "next_chunk_id": next_id,
                    "sibling_ids": sibling_ids,
                    "context_policy": context_policy,
                    **dependency_debug,
                }
            )
            if dependency_debug:
                chunk.update(dependency_debug)
            chunk["metadata"] = metadata
            chunk = self._apply_overlap_policy(chunk)
            chunk = self._rebuild_embedding_text(chunk)
            prepared[idx] = chunk

        context_units = self._build_context_units(prepared, group_to_indices, source_name=source_name, job_id=job_id)
        relations = self._build_relations(prepared)

        stats = {
            "enabled": True,
            "chunks": len(prepared),
            "context_units": len(context_units),
            "relations": len(relations),
            "chunks_with_parent": sum(1 for c in prepared if c.get("parent_id")),
            "chunks_with_dependencies": sum(1 for c in prepared if c.get("depends_on_ids")),
            "chunks_with_sanitized_section_path": sum(1 for c in prepared if (c.get("metadata") or {}).get("section_path_sanitized")),
            "chunks_with_removed_noise_markers": sum(1 for c in prepared if (c.get("metadata") or {}).get("noise_markers_removed")),
            "chunks_with_overlap_removed_by_policy": sum(1 for c in prepared if (c.get("metadata") or {}).get("overlap_prefix_removed_by_policy")),
            "chunks_with_dependency_confidence": sum(1 for c in prepared if (c.get("metadata") or {}).get("dependency_confidence") is not None),
            "avg_dependency_confidence": self._avg_dependency_confidence(prepared),
        }
        return prepared, context_units, relations, stats

    def _context_group_key(self, *, section_path: list[str], chunk: dict[str, Any], fallback: str) -> str:
        # Prefer deterministic structure from sanitized section_path. If absent, fall back to a broad source group.
        if section_path:
            return " > ".join(self._normalize_key(x) for x in section_path if str(x).strip())

        topic = str((chunk.get("metadata") or {}).get("topic") or chunk.get("title") or "").strip()
        if topic:
            return f"topic:{self._normalize_key(topic)}"

        return fallback

    def _infer_role(
        self,
        *,
        chunk: dict[str, Any],
        metadata: dict[str, Any],
        section_path: list[str],
        starts_with_heading: bool,
    ) -> str:
        block_types = set(self._safe_str_list(metadata.get("block_types"), max_items=20))
        if not section_path and starts_with_heading:
            return "standalone"
        if starts_with_heading and {"heading", "caption"} & block_types and len(str(chunk.get("text") or "")) <= 1200:
            return "parent_like"
        if not starts_with_heading and section_path:
            return "child"
        return "standalone" if not section_path else "child"

    def _dependency_decision(
        self,
        *,
        current: dict[str, Any],
        previous: dict[str, Any] | None,
        same_parent: bool,
    ) -> dict[str, Any]:
        """
        Soft dependency detector.

        Important:
        - prev_chunk_id is navigation.
        - depends_on_previous is semantic/structural dependency.
        - A new heading is NOT a hard dependency breaker.
        - A shared parent is NOT enough by itself.
        """
        if previous is None:
            return {
                "depends_on_previous": False,
                "confidence": 0.0,
                "reasons": [],
                "negative_reasons": ["no_previous_chunk"],
            }

        score = 0.0
        reasons: list[str] = []
        negative_reasons: list[str] = []

        current_meta = dict(current.get("metadata") or {})
        previous_meta = dict(previous.get("metadata") or {})

        current_path = self._safe_str_list(current_meta.get("section_path"), max_items=12)
        previous_path = self._safe_str_list(previous_meta.get("section_path"), max_items=12)

        if same_parent:
            score += self.dependency_same_parent_weight
            reasons.append("same_parent")

        if self._section_paths_are_related(current_path, previous_path):
            score += self.dependency_same_section_weight
            reasons.append("related_section_path")

        if self._starts_like_continuation(current):
            score += self.dependency_continuation_weight
            reasons.append("starts_like_continuation")

        if self._previous_ends_open(previous):
            score += self.dependency_previous_open_weight
            reasons.append("previous_ends_open")

        overlap_len = int(current_meta.get("overlap_prefix_chars") or 0)
        if overlap_len > 0:
            score += self.dependency_overlap_weight
            reasons.append("has_overlap_prefix")

        if self._starts_with_stable_heading(current):
            # This is only a soft penalty. It does NOT force dependency=false.
            score -= self.dependency_heading_penalty
            negative_reasons.append("starts_with_stable_heading_soft_penalty")

        score = max(0.0, min(1.0, score))
        depends = score >= self.dependency_confidence_threshold

        return {
            "depends_on_previous": depends,
            "confidence": round(score, 4),
            "reasons": reasons,
            "negative_reasons": negative_reasons,
        }

    def _depends_on_previous(self, *, current: dict[str, Any], previous: dict[str, Any] | None, same_parent: bool) -> bool:
        # Backward-compatible wrapper for any external call.
        return bool(
            self._dependency_decision(
                current=current,
                previous=previous,
                same_parent=same_parent,
            )["depends_on_previous"]
        )

    def _section_paths_are_related(self, a: list[str], b: list[str]) -> bool:
        if not a or not b:
            return False

        a_norm = [self._normalize_key(x) for x in a if str(x).strip()]
        b_norm = [self._normalize_key(x) for x in b if str(x).strip()]
        if not a_norm or not b_norm:
            return False

        # Shared root or one path being a prefix of the other is a weak relation signal.
        if a_norm[0] == b_norm[0]:
            return True

        a_join = " > ".join(a_norm)
        b_join = " > ".join(b_norm)
        return a_join.startswith(b_join) or b_join.startswith(a_join)

    def _starts_like_continuation(self, chunk: dict[str, Any]) -> bool:
        text = str(chunk.get("text") or "").lstrip()
        if not text:
            return False

        first_line = self._first_non_empty_line(text)
        if not first_line:
            return False

        line = self._one_line(first_line)
        if not line:
            return False

        # Starts with punctuation or closing syntax usually means continuation.
        if re.match(r"^[,،;؛:)\]\}»]", line):
            return True

        # Starts with generic connective words. Domain-agnostic, not legal-specific.
        connective_prefixes = (
            "و ",
            "یا ",
            "اما ",
            "ولی ",
            "لذا ",
            "بنابراین ",
            "همچنین ",
            "نیز ",
            "که ",
            "تا ",
            "برای ",
            "در صورت ",
            "چنانچه ",
            "در غیر این صورت ",
            "بر این اساس ",
        )
        if line.startswith(connective_prefixes):
            return True

        # A very short fragment without verb-like shape can be continuation.
        if len(line) < 25 and not self._looks_like_stable_heading(line):
            return True

        return False

    def _previous_ends_open(self, chunk: dict[str, Any]) -> bool:
        text = str(chunk.get("text") or "").rstrip()
        if not text:
            return False

        tail = self._one_line(text[-240:])
        if not tail:
            return False

        if tail.endswith(("،", ",", ":", "؛", ";", "(", "[", "{", "و", "یا", "با", "به", "از", "در", "بر", "برای", "که", "تا")):
            return True

        # Open list/procedure/table signal: previous ends with an introduction phrase.
        if re.search(r"(?:به\s+شرح\s+ذیل|موارد\s+زیر|عبارت\s+است\s+از|به\s+صورت\s+زیر)\s*[:：]?\s*$", tail):
            return True

        return False

    def _starts_with_stable_heading(self, chunk: dict[str, Any]) -> bool:
        text = str(chunk.get("text") or "")
        first_line = self._first_non_empty_line(text)
        return self._looks_like_stable_heading(first_line)

    def _build_context_units(
        self,
        chunks: list[dict[str, Any]],
        group_to_indices: dict[str, list[int]],
        *,
        source_name: str | None,
        job_id: str,
    ) -> list[dict[str, Any]]:
        context_units: list[dict[str, Any]] = []

        for parent_id, indices in group_to_indices.items():
            selected = indices[: self.max_children]
            group_chunks = [chunks[i] for i in selected]
            if not group_chunks:
                continue

            first = group_chunks[0]
            metadata = dict(first.get("metadata") or {})
            section_path = self._safe_str_list(metadata.get("section_path"), max_items=12)
            section_path = self._sanitize_section_path(section_path)
            title = self._context_title(section_path=section_path, first_chunk=first)
            summary = self._context_summary(group_chunks)
            child_ids = [str(c.get("chunk_id")) for c in group_chunks if c.get("chunk_id")]
            pages = [p for c in group_chunks for p in (c.get("metadata", {}).get("page_start"), c.get("metadata", {}).get("page_end")) if p is not None]
            lines = [p for c in group_chunks for p in (c.get("metadata", {}).get("line_start"), c.get("metadata", {}).get("line_end")) if p is not None]

            embedding_parts: list[str] = []
            self._append_unique_part(embedding_parts, title)
            section_joined = " > ".join(section_path) if section_path else ""
            self._append_unique_part(embedding_parts, section_joined)
            self._append_unique_part(embedding_parts, summary)

            context_units.append(
                {
                    "context_unit_id": parent_id,
                    "parent_id": parent_id,
                    "context_group_id": first.get("context_group_id"),
                    "point_type": "context_parent",
                    "role": "parent",
                    "title": title,
                    "summary": summary,
                    "embedding_text": self._strip_noise_markers("\n\n".join(embedding_parts).strip()),
                    "section_path": section_path,
                    "child_chunk_ids": child_ids,
                    "child_count": len(child_ids),
                    "source_name": source_name,
                    "chunking_job_id": job_id,
                    "source_start_char": min((c.get("source_start_char") for c in group_chunks if c.get("source_start_char") is not None), default=None),
                    "source_end_char": max((c.get("source_end_char") for c in group_chunks if c.get("source_end_char") is not None), default=None),
                    "page_start": min(pages) if pages else None,
                    "page_end": max(pages) if pages else None,
                    "line_start": min(lines) if lines else None,
                    "line_end": max(lines) if lines else None,
                    "order_start": min((int(c.get("order") or 0) for c in group_chunks), default=0),
                    "order_end": max((int(c.get("order") or 0) for c in group_chunks), default=0),
                }
            )

        return context_units

    def _build_relations(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        relations: list[dict[str, Any]] = []
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id") or "").strip()
            if not chunk_id:
                continue

            parent_id = str(chunk.get("parent_id") or "").strip()
            if parent_id:
                relations.append({"from_id": chunk_id, "to_id": parent_id, "relation_type": "child_of"})

            for dep_id in chunk.get("depends_on_ids") or []:
                if dep_id:
                    relations.append({"from_id": chunk_id, "to_id": str(dep_id), "relation_type": "depends_on"})

            prev_id = chunk.get("prev_chunk_id")
            if prev_id:
                relations.append({"from_id": chunk_id, "to_id": str(prev_id), "relation_type": "previous"})

            next_id = chunk.get("next_chunk_id")
            if next_id:
                relations.append({"from_id": chunk_id, "to_id": str(next_id), "relation_type": "next"})

        return relations

    def _ancestor_ids(self, *, job_id: str, section_path: list[str]) -> list[str]:
        result: list[str] = []
        for idx in range(1, len(section_path) + 1):
            key = " > ".join(self._normalize_key(x) for x in section_path[:idx])
            result.append(self._stable_id("anc", job_id, key))
        return result[-10:]

    def _context_title(self, *, section_path: list[str], first_chunk: dict[str, Any]) -> str:
        if section_path:
            return section_path[-1][:180]
        return str(first_chunk.get("title") or "Context").strip()[:180]

    def _context_summary(self, chunks: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        seen: set[str] = set()
        for chunk in chunks:
            summary = self._strip_noise_markers(str(chunk.get("summary") or "").strip())
            if not summary:
                continue
            key = self._normalize_key(summary[:120])
            if key in seen:
                continue
            seen.add(key)
            parts.append(summary)
            joined = " ".join(parts).strip()
            if len(joined) >= self.parent_summary_max_chars:
                return joined[: self.parent_summary_max_chars].rstrip()
        return " ".join(parts).strip()[: self.parent_summary_max_chars]

    def _stable_id(self, prefix: str, job_id: str, key: str) -> str:
        digest = hashlib.sha1(f"{job_id}:{prefix}:{key}".encode("utf-8")).hexdigest()[:16]
        return f"{prefix}_{digest}"

    def _safe_str_list(self, value: Any, *, max_items: int) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            raw_items = value
        elif isinstance(value, (tuple, set)):
            raw_items = list(value)
        else:
            raw_items = [value]

        result: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            text = self._one_line(str(item or ""))
            text = self._strip_noise_markers(text)
            if not text:
                continue
            key = self._normalize_key(text)
            if key in seen:
                continue
            seen.add(key)
            result.append(text[:240])
            if len(result) >= max_items:
                break
        return result

    def _derive_section_path(self, *, raw_section_path: list[str], chunk: dict[str, Any]) -> list[str]:
        """
        Build a cleaner breadcrumb-like section_path.

        Priority:
        1. Stable heading-like lines at the beginning of the chunk.
        2. Sanitized raw section_path from the earlier pipeline.

        This is not a split rule and not a dependency rule.
        It only improves metadata/grouping/embedding/citation quality.
        """
        raw_clean = self._sanitize_section_path(raw_section_path)

        if not self.prefer_chunk_start_headings_for_section_path:
            return raw_clean

        start_headings = self._extract_start_section_headings(chunk)
        if start_headings:
            # If chunk starts with a stable heading, prefer it as the local breadcrumb.
            # Keep only short breadcrumb-like headings, not body lines.
            return self._sanitize_section_path(start_headings)

        return raw_clean

    def _extract_start_section_headings(self, chunk: dict[str, Any]) -> list[str]:
        text = str(chunk.get("text") or "")
        if not text:
            return []

        result: list[str] = []
        for raw_line in text.splitlines()[: self.section_path_start_scan_lines]:
            line = self._one_line(raw_line)
            if not line:
                continue

            if self._looks_like_stable_heading(line):
                result.append(line)
                if len(result) >= self.clean_section_path_max_items:
                    break
                continue

            # Stop at the first real body-like line after any heading candidates.
            if result:
                break

            # If the very first meaningful line is not heading-like, do not derive from start.
            break

        return result

    def _looks_like_stable_heading(self, line: str | None) -> bool:
        line = self._one_line(str(line or ""))
        if not line:
            return False

        if self._MARKER_LINE_RE.match(line):
            return False

        # Reject formulas, pure numeric artifacts, and very tiny fragments.
        if re.fullmatch(r"[\W_\d۰-۹٠-٩]+", line):
            return False
        if len(line) < 4:
            return False

        max_chars = self.clean_section_path_max_item_chars
        if len(line) > max_chars:
            return False

        # Reject obvious continuation/body starts/endings.
        continuation_prefixes = (
            "و ",
            "یا ",
            "اما ",
            "ولی ",
            "لذا ",
            "بنابراین ",
            "همچنین ",
            "نیز ",
            "که ",
            "تا ",
            "برای ",
            "در صورت ",
            "چنانچه ",
            "در غیر این صورت ",
            "بر این اساس ",
        )
        if line.startswith(continuation_prefixes):
            return False

        if re.search(r"\s+(?:و|یا|با|به|از|در|بر|برای|که|تا|حسب)$", line):
            return False

        if self._looks_like_body_or_definition_line(line):
            return False

        # Explicit structural headings. This is only for breadcrumb extraction,
        # not for hard split or hard dependency decisions.
        if re.match(
            r"^(?:فصل|بخش|باب|ماده|تبصره|عنوان|قسمت|chapter|section|article)\\s+[\\w\\d۰-۹٠-٩]+",
            line,
            flags=re.IGNORECASE,
        ):
            return True

        # Stable headings often contain separators or numbering.
        # Colon is accepted only when the text after colon is not body-like.
        if re.search(r"[\\-–—]", line):
            return True

        if re.search(r"[:：]", line):
            before, after = re.split(r"[:：]", line, maxsplit=1)
            if after.strip():
                return False
            return bool(before.strip())

        if re.match(r"^[\\d۰-۹٠-٩]+[.)\\-–]\\s+\\S+", line):
            return True

        # Generic short standalone heading.
        word_count = len(line.split())
        if 2 <= word_count <= 8 and not line.endswith((".", "؟", "?", "،", ",", ":", "：")):
            return True

        return False

    def _looks_like_body_or_definition_line(self, line: str | None) -> bool:
        """
        Reject body/definition-like lines from being used as breadcrumb headings.

        This prevents section_path pollution such as:
          "پست ستاره‌دار: پست موقت سازمانی است که ..."
          "افراد تحت تکفل ... عبارت است از:"
          "جبران هزینه‌های ناشی از مأموریت بر اساس ..."
        """
        line = self._one_line(str(line or ""))
        if not line:
            return True

        norm = self._normalize_key(line)
        words = line.split()

        body_phrases = (
            "عبارت است از",
            "عبارتند از",
            "منظور",
            "اطلاق",
            "می باشد",
            "میباشد",
            "می شود",
            "می‌شود",
            "می گردد",
            "می‌گردد",
            "است که",
            "خواهد بود",
            "شامل",
            "به منظور",
            "در خصوص",
            "بر اساس",
            "با توجه به",
            "طبق",
            "حسب",
            "قابل پرداخت",
            "تعیین می",
            "پرداخت می",
            "انجام می",
            "ایجاد شده",
        )

        if any(self._normalize_key(p) in norm for p in body_phrases):
            return True

        # Definition pattern: label + colon + explanatory body.
        if ":" in line or "：" in line:
            before, after = re.split(r"[:：]", line, maxsplit=1)
            after = after.strip()
            if after and len(after.split()) >= 3:
                return True
            if len(before.split()) > 10:
                return True

        # Long prose-like line is not a breadcrumb heading.
        if len(words) > 14:
            return True

        return False

    def _rebuild_embedding_text(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """
        Rebuild embedding_text after final relation cleanup.

        MetadataAgent builds embedding_text before RelationBuilder sanitizes
        section_path and dependency. Therefore old noisy section_path/overlap can
        remain in embedding_text. This method makes the vector input match the
        final clean metadata.
        """
        chunk = dict(chunk)
        metadata = dict(chunk.get("metadata") or {})

        title = self._one_line(str(chunk.get("title") or ""))
        section_path = self._safe_str_list(metadata.get("section_path"), max_items=8)
        summary = self._strip_noise_markers(str(chunk.get("summary") or "").strip())
        text = self._strip_noise_markers(str(chunk.get("text") or "").strip())

        keywords = chunk.get("keywords") or []
        if not isinstance(keywords, list):
            keywords = [keywords]
        keywords = [self._one_line(str(k)) for k in keywords if str(k).strip()]
        keywords = keywords[:20]

        parts: list[str] = []
        self._append_unique_part(parts, title)

        if section_path:
            self._append_unique_part(parts, " > ".join(section_path))

        self._append_unique_part(parts, summary)

        if keywords:
            self._append_unique_part(parts, "کلمات کلیدی: " + "، ".join(keywords))

        self._append_unique_part(parts, text)

        rebuilt = self._strip_noise_markers("\n\n".join(parts).strip())

        if rebuilt:
            old_embedding = str(chunk.get("embedding_text") or "")
            if rebuilt != old_embedding:
                chunk["embedding_text"] = rebuilt
                metadata["embedding_text_rebuilt_after_relations"] = True
                chunk["metadata"] = metadata

        return chunk

    def _first_non_empty_line(self, text: str) -> str:
        for line in str(text or "").splitlines():
            line = line.strip()
            if line:
                return line
        return ""

    def _avg_dependency_confidence(self, chunks: list[dict[str, Any]]) -> float:
        values: list[float] = []
        for c in chunks:
            meta = dict(c.get("metadata") or {})
            value = meta.get("dependency_confidence")
            if value is None:
                continue
            try:
                values.append(float(value))
            except Exception:
                continue
        if not values:
            return 0.0
        return round(sum(values) / len(values), 4)

    def _sanitize_section_path(self, raw_path: list[str]) -> list[str]:
        if not self.clean_section_path_enabled:
            return raw_path

        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in raw_path:
            item = self._clean_section_item(raw)
            if not item:
                continue
            key = self._normalize_key(item)
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(item)
            if len(cleaned) >= self.clean_section_path_max_items:
                break
        return cleaned

    def _clean_section_item(self, value: str) -> str:
        text = self._one_line(value)
        text = self._strip_noise_markers(text)
        if not text:
            return ""

        # Drop obvious non-breadcrumb artifacts: isolated numbers, formulas, or line fragments.
        if re.fullmatch(r"[\W_\d۰-۹٠-٩]+", text):
            return ""
        if len(text) <= 3 and re.search(r"[()（）\[\]{}]", text):
            return ""
        if re.search(r"[=×*/÷]", text) and len(text) < 40:
            return ""

        # Remove trailing continuation particles that indicate the item was not a complete heading.
        text = re.sub(r"\s+(?:و|یا|با|به|از|در|بر|برای|که|تا|حسب)$", "", text).strip()

        max_chars = self.clean_section_path_max_item_chars
        if len(text) > max_chars:
            cut = text[:max_chars].rstrip()
            # Prefer cutting at a natural boundary without inventing text.
            boundary_positions = [cut.rfind(x) for x in ["،", ":", "-", "–", ".", "؛"]]
            boundary = max(boundary_positions)
            if boundary >= 40:
                cut = cut[:boundary].rstrip(" ،:-–.;؛")
            text = cut

        return text

    def _clean_text_fields(self, chunk: dict[str, Any]) -> dict[str, Any]:
        if not self.cleanup_noise_markers:
            return chunk

        changed = False
        for field in ("text", "embedding_text", "summary", "start_quote", "end_quote", "title"):
            if field not in chunk:
                continue
            old = str(chunk.get(field) or "")
            new = self._strip_noise_markers(old)
            if new != old:
                chunk[field] = new
                changed = True

        if changed:
            metadata = dict(chunk.get("metadata") or {})
            metadata["noise_markers_removed"] = True
            text = str(chunk.get("text") or "")
            chunk["start_quote"] = text[:200]
            chunk["end_quote"] = text[-200:]
            chunk["metadata"] = metadata
        return chunk

    def _apply_overlap_policy(self, chunk: dict[str, Any]) -> dict[str, Any]:
        chunk = self._clean_text_fields(dict(chunk))
        if not self.overlap_only_for_dependencies:
            return chunk

        metadata = dict(chunk.get("metadata") or {})
        overlap_len = int(metadata.get("overlap_prefix_chars") or 0)
        if overlap_len <= 0 or bool(chunk.get("depends_on_previous")):
            return chunk

        embedding_text = str(chunk.get("embedding_text") or "")
        if not embedding_text:
            return chunk

        cleaned_embedding = self._remove_leading_overlap_block(embedding_text, expected_chars=overlap_len)
        if cleaned_embedding != embedding_text:
            chunk["embedding_text"] = cleaned_embedding
            metadata["overlap_prefix_removed_by_policy"] = overlap_len
            metadata["overlap_prefix_chars"] = 0
            chunk["metadata"] = metadata
        return chunk

    def _remove_leading_overlap_block(self, text: str, *, expected_chars: int) -> str:
        # MetadataAgent prepends overlap as: prefix + "\n\n" + original_embedding_text.
        parts = text.split("\n\n", 1)
        if len(parts) != 2:
            return text
        first = parts[0].strip()
        rest = parts[1].lstrip()
        if not first or not rest:
            return text
        if abs(len(first) - expected_chars) <= 20 or len(first) <= expected_chars + 20:
            return rest
        return text

    def _strip_noise_markers(self, text: str) -> str:
        if not text:
            return ""
        text = self._MARKER_LINE_RE.sub("", str(text))
        text = self._MULTI_BLANK_RE.sub("\n\n", text)
        return text.strip()

    def _one_line(self, text: str) -> str:
        text = self._strip_noise_markers(str(text or ""))
        text = self._SPACE_RE.sub(" ", text).strip()
        return text

    def _append_unique_part(self, parts: list[str], value: str | None) -> None:
        value = self._strip_noise_markers(str(value or "").strip())
        if not value:
            return
        key = self._normalize_key(value)
        for existing in parts:
            existing_key = self._normalize_key(existing)
            if key == existing_key or key in existing_key or existing_key in key:
                return
        parts.append(value)

    def _normalize_key(self, text: str) -> str:
        text = str(text or "")
        replacements = {
            "ي": "ی",
            "ك": "ک",
            "ۀ": "ه",
            "ة": "ه",
            "\u200c": " ",
            "\u200f": "",
            "\u200e": "",
        }
        for src, dst in replacements.items():
            text = text.replace(src, dst)
        text = re.sub(r"\s+", " ", text).strip().lower()
        return text
