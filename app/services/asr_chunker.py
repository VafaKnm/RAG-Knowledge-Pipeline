from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient
from app.services.job_store import JobStore


class ASRTranscriptChunker:
    """
    Chunker مخصوص audio/video transcript.

    چرا جدا از internal_chunker؟
    - متن ASR معمولاً تیتر و پاراگراف قابل اعتماد ندارد.
    - LLM ممکن است کل transcript را یک موضوع واحد ببیند و فقط یک chunk بدهد.
    - برای RAG باید transcript را با اندازه‌های کنترل‌شده chunk کنیم و بعد metadata بزنیم.
    """

    def __init__(self) -> None:
        self.client = BotEngineClient()
        self.jobs = JobStore()

    async def chunk_transcript(
        self,
        *,
        text: str,
        srt_text: str | None,
        source_name: str | None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        job_id = job_id or str(uuid.uuid4())
        text = self._clean_text(text)

        self.jobs.log(
            job_id,
            "asr_chunking_started",
            "ASR transcript chunking started",
            metadata={
                "source_name": source_name,
                "input_chars": len(text),
                "has_srt": bool(srt_text and srt_text.strip()),
                "target_chunk_chars": settings.target_chunk_chars,
                "min_chunk_chars": settings.min_chunk_chars,
            },
        )

        segments = self._parse_srt(srt_text or "")

        if segments:
            raw_chunks = self._chunk_srt_segments(
                segments=segments,
                fallback_text=text,
                job_id=job_id,
            )
            strategy = "srt_time_aware_chunking"
        else:
            raw_chunks = self._chunk_plain_transcript(
                text=text,
                job_id=job_id,
            )
            strategy = "plain_asr_size_aware_chunking"

        enriched_chunks: list[dict[str, Any]] = []

        for idx, chunk in enumerate(raw_chunks, start=1):
            metadata = await self._generate_metadata_for_chunk(
                chunk_text=chunk["text"],
                order=idx,
                total=len(raw_chunks),
                source_name=source_name,
                job_id=job_id,
            )

            chunk["title"] = metadata.get("title") or f"بخش {idx} متن گفتار"
            chunk["summary"] = metadata.get("summary") or ""
            chunk["keywords"] = metadata.get("keywords") or []
            chunk["metadata"].update(metadata.get("metadata") or {})
            chunk["metadata"]["asr_chunking_strategy"] = strategy
            chunk["metadata"]["job_id"] = job_id

            enriched_chunks.append(chunk)

        final_chunks = self._renumber_and_overlap(enriched_chunks, job_id)

        result = {
            "job_id": job_id,
            "model": settings.llm_model,
            "source_name": source_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunking_strategy": strategy,
            "total_chunks": len(final_chunks),
            "chunks": final_chunks,
        }

        chunks_dir = self.jobs.get_job_dir(job_id) / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        chunks_path = chunks_dir / "final_chunks.json"
        chunks_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self.jobs.log(
            job_id,
            "asr_chunking_completed",
            "ASR transcript chunking completed",
            metadata={
                "total_chunks": len(final_chunks),
                "chunks_json_path": str(chunks_path),
                "strategy": strategy,
            },
        )

        return result

    def _parse_srt(self, srt_text: str) -> list[dict[str, Any]]:
        if not srt_text.strip():
            return []

        blocks = re.split(r"\n\s*\n", srt_text.strip())
        segments: list[dict[str, Any]] = []

        for block in blocks:
            lines = [x.strip() for x in block.splitlines() if x.strip()]

            if len(lines) < 2:
                continue

            # Typical:
            # 1
            # 00:00:00,000 --> 00:00:07,679
            # text...
            time_line_index = None

            for i, line in enumerate(lines):
                if "-->" in line:
                    time_line_index = i
                    break

            if time_line_index is None:
                continue

            time_line = lines[time_line_index]
            text_lines = lines[time_line_index + 1:]
            segment_text = " ".join(text_lines).strip()

            if not segment_text:
                continue

            parts = [x.strip() for x in time_line.split("-->")]
            if len(parts) != 2:
                continue

            start_time = parts[0]
            end_time = parts[1]

            segments.append(
                {
                    "index": len(segments) + 1,
                    "start_time": start_time,
                    "end_time": end_time,
                    "text": segment_text,
                }
            )

        return segments

    def _chunk_srt_segments(
        self,
        *,
        segments: list[dict[str, Any]],
        fallback_text: str,
        job_id: str,
    ) -> list[dict[str, Any]]:
        if not segments:
            return self._chunk_plain_transcript(text=fallback_text, job_id=job_id)

        target = max(800, settings.target_chunk_chars)
        min_chars = max(300, settings.min_chunk_chars)

        chunks: list[dict[str, Any]] = []

        current_segments: list[dict[str, Any]] = []
        current_text = ""

        for seg in segments:
            seg_text = seg["text"].strip()

            candidate = (current_text + " " + seg_text).strip() if current_text else seg_text

            if current_text and len(candidate) > target and len(current_text) >= min_chars:
                chunks.append(
                    self._build_chunk_from_segments(
                        segments=current_segments,
                        chunk_text=current_text,
                        job_id=job_id,
                        local_order=len(chunks) + 1,
                    )
                )
                current_segments = [seg]
                current_text = seg_text
            else:
                current_segments.append(seg)
                current_text = candidate

        if current_text.strip():
            chunks.append(
                self._build_chunk_from_segments(
                    segments=current_segments,
                    chunk_text=current_text,
                    job_id=job_id,
                    local_order=len(chunks) + 1,
                )
            )

        return chunks

    def _build_chunk_from_segments(
        self,
        *,
        segments: list[dict[str, Any]],
        chunk_text: str,
        job_id: str,
        local_order: int,
    ) -> dict[str, Any]:
        first = segments[0] if segments else {}
        last = segments[-1] if segments else {}

        return {
            "chunk_id": f"{job_id}_asr_raw_{local_order:05d}",
            "order": local_order,
            "title": f"بخش {local_order} متن گفتار",
            "text": chunk_text.strip(),
            "embedding_text": chunk_text.strip(),
            "summary": "",
            "keywords": [],
            "source_start_char": 0,
            "source_end_char": len(chunk_text),
            "start_quote": chunk_text[:200],
            "end_quote": chunk_text[-200:],
            "extraction_method": "asr_srt_grouping",
            "validation_status": "ok_asr",
            "metadata": {
                "content_type": "asr_transcript",
                "start_time": first.get("start_time"),
                "end_time": last.get("end_time"),
                "start_segment_index": first.get("index"),
                "end_segment_index": last.get("index"),
                "segment_count": len(segments),
            },
        }

    def _chunk_plain_transcript(self, *, text: str, job_id: str) -> list[dict[str, Any]]:
        """
        fallback برای زمانی که SRT segment بندی خوب ندارد یا فقط یک segment بزرگ داریم.
        متن را بر اساس طول و کلمه می‌برد تا یک chunk خیلی بزرگ ساخته نشود.
        """
        text = self._clean_text(text)

        if not text:
            return []

        target = max(800, settings.target_chunk_chars)
        min_chars = max(300, settings.min_chunk_chars)

        # اول اگر punctuation وجود داشت با جمله‌ها کار می‌کنیم.
        pieces = self._split_into_sentence_like_units(text)

        chunks_text: list[str] = []
        current = ""

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            candidate = (current + " " + piece).strip() if current else piece

            if current and len(candidate) > target and len(current) >= min_chars:
                chunks_text.append(current.strip())
                current = piece
            else:
                current = candidate

        if current.strip():
            chunks_text.append(current.strip())

        # اگر به خاطر نبود punctuation هنوز یک chunk خیلی بزرگ ماند، با word window تقسیم کن.
        final_texts: list[str] = []

        for c in chunks_text:
            if len(c) <= target * 1.35:
                final_texts.append(c)
            else:
                final_texts.extend(self._split_by_words(c, target_chars=target))

        result: list[dict[str, Any]] = []

        cursor = 0
        for idx, chunk_text in enumerate(final_texts, start=1):
            pos = text.find(chunk_text, cursor)
            if pos < 0:
                pos = cursor

            end = pos + len(chunk_text)
            cursor = end

            result.append(
                {
                    "chunk_id": f"{job_id}_asr_raw_{idx:05d}",
                    "order": idx,
                    "title": f"بخش {idx} متن گفتار",
                    "text": chunk_text,
                    "embedding_text": chunk_text,
                    "summary": "",
                    "keywords": [],
                    "source_start_char": pos,
                    "source_end_char": end,
                    "start_quote": chunk_text[:200],
                    "end_quote": chunk_text[-200:],
                    "extraction_method": "asr_plain_size_split",
                    "validation_status": "ok_asr",
                    "metadata": {
                        "content_type": "asr_transcript",
                        "start_time": None,
                        "end_time": None,
                        "segment_count": None,
                    },
                }
            )

        return result

    def _split_into_sentence_like_units(self, text: str) -> list[str]:
        # ASR فارسی معمولاً punctuation کم دارد، ولی اگر بود استفاده می‌کنیم.
        parts = re.split(r"(?<=[.!؟?؛])\s+", text)
        parts = [p.strip() for p in parts if p.strip()]

        if len(parts) <= 1:
            # تقسیم سبک بر اساس چند کلمه برای متن‌های بدون punctuation
            words = text.split()
            units = []
            step = 35

            for i in range(0, len(words), step):
                units.append(" ".join(words[i:i + step]))

            return units

        return parts

    def _split_by_words(self, text: str, *, target_chars: int) -> list[str]:
        words = text.split()
        chunks: list[str] = []
        current_words: list[str] = []
        current_len = 0

        for word in words:
            add_len = len(word) + 1

            if current_words and current_len + add_len > target_chars:
                chunks.append(" ".join(current_words).strip())
                current_words = [word]
                current_len = len(word)
            else:
                current_words.append(word)
                current_len += add_len

        if current_words:
            chunks.append(" ".join(current_words).strip())

        return chunks

    async def _generate_metadata_for_chunk(
        self,
        *,
        chunk_text: str,
        order: int,
        total: int,
        source_name: str | None,
        job_id: str,
    ) -> dict[str, Any]:
        prompt = f"""
You are a production-grade Persian metadata generator for ASR/video transcript chunks used in a RAG chatbot.

Task:
Generate retrieval-friendly metadata for this transcript chunk.

Important context:
ASR text may contain transcription errors, missing punctuation, repeated words, informal speech, and incomplete sentences.
Your job is to describe the chunk accurately, not to fix or rewrite it.

Hard rules:
- Do NOT rewrite the transcript.
- Do NOT correct ASR errors inside the transcript.
- Do NOT invent facts.
- Do NOT add details from outside the chunk.
- Do NOT infer product names, codes, dates, prices, or steps unless they are explicitly present.
- If the chunk is unclear, reflect uncertainty in summary and metadata.
- Return ONLY valid JSON.
- No markdown.
- No explanation.

Field rules:
- title: short Persian title, specific to this chunk.
- summary: concise summary of only this chunk.
- keywords: 5 to 10 useful Persian retrieval keywords. Include important entities if present.
- metadata.topic: main topic in 2 to 6 words.
- metadata.content_type must be "asr_transcript".
- metadata.chunk_role must be one of:
  intro, requirement, installation_step, troubleshooting, usage, warning, closing, question_answer, comparison, explanation, general.
- metadata.speech_style must be one of:
  formal, conversational, instructional, interview, presentation, unknown.
- metadata.has_actionable_steps must be true only if the chunk contains explicit steps/instructions.
- metadata.has_warning_or_risk must be true only if the chunk contains warnings, risks, limitations, or safety/policy concerns.
- metadata.split_confidence: number between 0 and 1 showing how coherent this chunk is as a standalone retrieval unit.

Output schema:
{{
  "title": "short Persian title",
  "summary": "short Persian summary",
  "keywords": ["keyword1", "keyword2"],
  "metadata": {{
    "topic": "main topic",
    "content_type": "asr_transcript",
    "chunk_role": "intro|requirement|installation_step|troubleshooting|usage|warning|closing|question_answer|comparison|explanation|general",
    "speech_style": "formal|conversational|instructional|interview|presentation|unknown",
    "has_actionable_steps": false,
    "has_warning_or_risk": false,
    "split_confidence": 0.0
  }}
}}

Source name:
{source_name}

Chunk order:
{order}/{total}

Transcript chunk:
<<<TEXT_START
{chunk_text}
TEXT_END>>>
""".strip()

        try:
            raw = await self.client.call_text_llm(prompt)
            data = self.client.parse_json_from_text(raw)

            title = str(data.get("title") or "").strip()
            summary = str(data.get("summary") or "").strip()
            keywords = data.get("keywords") or []
            metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}

            if not isinstance(keywords, list):
                keywords = [str(keywords)]

            return {
                "title": title or f"بخش {order} متن گفتار",
                "summary": summary,
                "keywords": [str(k).strip() for k in keywords if str(k).strip()],
                "metadata": metadata,
            }

        except Exception as e:
            self.jobs.log(
                job_id,
                "asr_chunk_metadata_failed",
                "Failed to generate metadata for ASR chunk; using fallback metadata",
                level="WARNING",
                metadata={
                    "chunk_order": order,
                    "error": repr(e),
                },
            )

            return {
                "title": f"بخش {order} متن گفتار",
                "summary": "",
                "keywords": [],
                "metadata": {
                    "topic": "",
                    "content_type": "asr_transcript",
                    "chunk_role": "general",
                    "split_confidence": 0.0,
                },
            }

    def _renumber_and_overlap(self, chunks: list[dict[str, Any]], job_id: str) -> list[dict[str, Any]]:
        final: list[dict[str, Any]] = []

        for order, chunk in enumerate(chunks, start=1):
            chunk = dict(chunk)
            chunk["order"] = order
            chunk["chunk_id"] = f"{job_id}_chunk_{order:05d}"

            if order == 1:
                chunk["embedding_text"] = chunk.get("text") or ""
                chunk.setdefault("metadata", {})["overlap_prefix_chars"] = 0
            else:
                prev_text = final[-1].get("text") or ""
                prefix = prev_text[-settings.overlap_chars:].strip()
                text = chunk.get("text") or ""

                if prefix:
                    chunk["embedding_text"] = prefix + "\n\n" + text
                    chunk.setdefault("metadata", {})["overlap_prefix_chars"] = len(prefix)
                else:
                    chunk["embedding_text"] = text
                    chunk.setdefault("metadata", {})["overlap_prefix_chars"] = 0

            final.append(chunk)

        return final

    def _clean_text(self, text: str) -> str:
        text = text or ""
        text = re.sub(r"\s+", " ", text).strip()
        return text
