from __future__ import annotations
from app.services.source_identity import build_revision_key

import asyncio
import json
import shutil
import traceback
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.services.embedding_client import EmbeddingClient
from app.services.qdrant_service import QdrantService
from app.services.chunk_normalizer import normalize_document_chunks, load_chunks_file
from app.services.internal_ocr import InternalOCR
from app.services.internal_chunker import InternalChunker
from app.services.document_converter import DocumentConverter
from app.services.job_store import JobStore
from app.services.asr_client import ASRClient
from app.services.asr_chunker import ASRTranscriptChunker
from app.services.faq_excel_reader import FAQExcelReader
from app.services.faq_expander import FAQExpander
from app.services.faq_normalizer import build_faq_items


DOCUMENT_SOURCE_TYPES = {"pdf", "txt", "doc", "docx"}
AUDIO_SOURCE_TYPES = {"audio", "wav", "mp3", "m4a", "ogg", "flac"}
VIDEO_SOURCE_TYPES = {"video", "mp4", "mov", "avi", "mkv", "webm"}
MEDIA_SOURCE_TYPES = AUDIO_SOURCE_TYPES | VIDEO_SOURCE_TYPES


class IngestService:
    def __init__(self) -> None:
        self.embedding_client = EmbeddingClient()
        self.qdrant = QdrantService()
        self.ocr = InternalOCR()
        self.chunker = InternalChunker()
        self.converter = DocumentConverter()
        self.jobs = JobStore()
        self.asr_client = ASRClient()
        self.asr_chunker = ASRTranscriptChunker()
        self.faq_excel_reader = FAQExcelReader()
        self.faq_expander = FAQExpander()

    async def _run_stage_with_retry(
        self,
        *,
        job_id: str,
        stage: str,
        operation_name: str,
        operation,
        max_attempts: int = 10,
        base_delay_seconds: float = 2.0,
        backoff_factor: float = 2.0,
        max_delay_seconds: float = 120.0,
    ):
        last_error = None
        last_traceback = None

        for attempt in range(1, max_attempts + 1):
            self.jobs.update(
                job_id,
                stage=stage,
                stage_status="processing",
            )

            self.jobs.log(
                job_id,
                f"{operation_name}_attempt_started",
                f"{operation_name} attempt started",
                metadata={
                    "stage": stage,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                },
            )

            try:
                result = await operation()

                self.jobs.update(
                    job_id,
                    stage=stage,
                    stage_status="completed",
                )

                self.jobs.log(
                    job_id,
                    f"{operation_name}_attempt_completed",
                    f"{operation_name} attempt completed",
                    metadata={
                        "stage": stage,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                    },
                )

                return result

            except Exception as e:
                last_error = repr(e)
                last_traceback = traceback.format_exc()
                is_final_attempt = attempt >= max_attempts

                self.jobs.log(
                    job_id,
                    f"{operation_name}_attempt_failed",
                    f"{operation_name} attempt failed",
                    level="ERROR" if is_final_attempt else "WARNING",
                    metadata={
                        "stage": stage,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "will_retry": not is_final_attempt,
                        "error": last_error,
                        "traceback": last_traceback,
                    },
                )

                if is_final_attempt:
                    self.jobs.update(
                        job_id,
                        stage=stage,
                        stage_status="failed",
                        error=last_error,
                        traceback_text=last_traceback,
                    )
                    raise

                delay = min(
                    max_delay_seconds,
                    base_delay_seconds * (backoff_factor ** (attempt - 1)),
                )

                self.jobs.log(
                    job_id,
                    f"{operation_name}_retry_scheduled",
                    f"{operation_name} retry scheduled",
                    metadata={
                        "stage": stage,
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "delay_seconds": delay,
                    },
                )

                await asyncio.sleep(delay)

        raise RuntimeError(
            f"{operation_name} failed after {max_attempts} attempts: {last_error}\n{last_traceback}"
        )

    def detect_source_type(self, *, filename: str, source_type: str | None) -> str:
        cleaned = (source_type or "").strip().lower()

        if cleaned in {"", "string", "null", "none"}:
            lowered = filename.lower()

            if lowered.endswith(".pdf"):
                return "pdf"
            if lowered.endswith(".txt"):
                return "txt"
            if lowered.endswith(".doc"):
                return "doc"
            if lowered.endswith(".docx"):
                return "docx"

            if lowered.endswith((".wav", ".mp3", ".m4a", ".ogg", ".flac")):
                return "audio"

            if lowered.endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
                return "video"

            raise ValueError("Cannot detect source_type. Supported: pdf, txt, doc, docx, audio, video")

        if cleaned in DOCUMENT_SOURCE_TYPES:
            return cleaned

        if cleaned in AUDIO_SOURCE_TYPES:
            return "audio"

        if cleaned in VIDEO_SOURCE_TYPES:
            return "video"

        raise ValueError(f"Unsupported source_type: {cleaned}. Supported: pdf, txt, doc, docx, audio, video")

    def create_document_job(
        self,
        *,
        customer_id: str,
        source_id: str,
        filename: str,
        content: bytes,
        source_type: str | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        final_source_type = self.detect_source_type(
            filename=filename,
            source_type=source_type,
        )

        job = self.jobs.create_job(
            customer_id=customer_id,
            source_id=source_id,
            source_type=final_source_type,
            source_name=filename,
            extra_payload=extra_payload or {},
        )

        job_id = job["job_id"]
        job_dir = self.jobs.get_job_dir(job_id)

        original_path = job_dir / "original" / filename
        original_path.parent.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(content)

        self.jobs.update(
            job_id,
            status="queued",
            stage="received",
            stage_status="completed",
            artifacts={"original_path": str(original_path)},
        )

        self.jobs.log(
            job_id,
            "file_received",
            "Original file saved and job queued",
            metadata={
                "original_path": str(original_path),
                "bytes": len(content),
                "customer_id": customer_id,
                "source_id": source_id,
                "source_type": final_source_type,
            },
        )

        return self.jobs.read_metadata(job_id)

    def create_faq_excel_job(
        self,
        *,
        customer_id: str,
        source_id: str,
        filename: str,
        content: bytes,
        expand_count: int = 25,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        expand_count = max(0, min(int(expand_count), 80))

        job = self.jobs.create_job(
            customer_id=customer_id,
            source_id=source_id,
            source_type="faq",
            source_name=filename,
            extra_payload={
                **(extra_payload or {}),
                "faq_expand_count": expand_count,
            },
        )

        job_id = job["job_id"]
        job_dir = self.jobs.get_job_dir(job_id)

        original_path = job_dir / "original" / filename
        original_path.parent.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(content)

        self.jobs.update(
            job_id,
            status="queued",
            stage="received",
            stage_status="completed",
            artifacts={"original_path": str(original_path)},
            stats={"faq_expand_count": expand_count},
        )

        self.jobs.log(
            job_id,
            "faq_excel_received",
            "FAQ Excel file saved and job queued",
            metadata={
                "original_path": str(original_path),
                "bytes": len(content),
                "customer_id": customer_id,
                "source_id": source_id,
                "expand_count": expand_count,
            },
        )

        return self.jobs.read_metadata(job_id)

    async def process_faq_excel_job(self, job_id: str) -> None:
        try:
            meta = self.jobs.read_metadata(job_id)

            customer_id = str(meta["customer_id"])
            source_id = str(meta["source_id"])
            source_name = str(meta["source_name"])
            original_path = Path(meta["artifacts"]["original_path"])

            extra_payload = meta.get("extra_payload") or {}
            if not isinstance(extra_payload, dict):
                extra_payload = {}
            revision_key = str(
                meta.get("revision_key")
                or extra_payload.get("revision_key")
                or build_revision_key(source_name)
                or ""
            ).strip() or None
            if revision_key:
                extra_payload["revision_key"] = revision_key
                extra_payload.setdefault("update_strategy", "source_id_or_source_name_or_revision_key")
            expand_count = int(extra_payload.get("faq_expand_count") or 25)

            self.jobs.log(
                job_id,
                "faq_job_processing_started",
                "Background FAQ Excel ingestion started",
                metadata={
                    "customer_id": customer_id,
                    "source_id": source_id,
                    "source_name": source_name,
                    "expand_count": expand_count,
                },
            )

            await self._run_stage_with_retry(
                job_id=job_id,
                stage="source_cleanup",
                operation_name="replace_existing_source",
                operation=lambda: self._replace_existing_source(
                    job_id=job_id,
                    customer_id=customer_id,
                    source_id=source_id,
                    source_name=source_name,
                    revision_key=revision_key,
                ),
            )

            self.jobs.update(job_id, status="faq_reading", stage="faq_reading", stage_status="processing")

            faq_rows = self.faq_excel_reader.read_faq_rows(file_path=original_path)

            self.jobs.update(
                job_id,
                status="faq_read_completed",
                stage="faq_reading",
                stage_status="completed",
                stats={
                    "faq_rows": len(faq_rows),
                    "faq_expand_count": expand_count,
                },
            )

            self.jobs.log(
                job_id,
                "faq_excel_read_completed",
                "FAQ Excel rows loaded",
                metadata={
                    "faq_rows": len(faq_rows),
                    "expand_count": expand_count,
                },
            )

            self.jobs.update(job_id, status="faq_expanding", stage="faq_expansion", stage_status="processing")

            all_items: list[dict[str, Any]] = []
            expansion_records: list[dict[str, Any]] = []

            for idx, row in enumerate(faq_rows, start=1):
                row_number = int(row["row_number"])
                question = str(row["question"])
                answer = str(row["answer"])

                self.jobs.log(
                    job_id,
                    "faq_row_expansion_started",
                    "Expanding FAQ question",
                    metadata={
                        "row_index": idx,
                        "row_number": row_number,
                        "question_preview": question[:200],
                    },
                )

                try:
                    faq_ai = await self.faq_expander.process_faq(
                        question=question,
                        answer=answer,
                        count=expand_count,
                        language=settings.language,
                    )
                    expanded_questions = faq_ai.get("questions") or []
                except Exception as e:
                    self.jobs.log(
                        job_id,
                        "faq_row_expansion_failed",
                        "FAQ expansion/metadata generation failed for row; using original question only",
                        level="WARNING",
                        metadata={
                            "row_index": idx,
                            "row_number": row_number,
                            "error": repr(e),
                        },
                    )
                    faq_ai = {
                        "title": question,
                        "summary": answer[:500],
                        "keywords": [],
                        "metadata": {
                            "topic": "",
                            "intent": "",
                            "faq_category": "",
                            "answer_type": "general",
                            "requires_human_support": False,
                        },
                        "questions": [],
                    }
                    expanded_questions = []

                faq_group_id, items = build_faq_items(
                    customer_id=customer_id,
                    source_id=source_id,
                    source_name=source_name,
                    row_number=row_number,
                    question=question,
                    answer=answer,
                    expanded_questions=expanded_questions,
                    embedding_model=settings.embedding_model,
                    title=faq_ai.get("title"),
                    summary=faq_ai.get("summary"),
                    keywords=faq_ai.get("keywords") or [],
                    faq_metadata=faq_ai.get("metadata") or {},
                    extra_payload={
                        "ingestion_job_id": job_id,
                        "faq_excel_row_number": row_number,
                        "faq_expand_count": expand_count,
                        "ingestion_pipeline": "faq_excel_expansion_job_based",
                    },
                )

                all_items.extend(items)

                expansion_records.append(
                    {
                        "row_number": row_number,
                        "faq_group_id": faq_group_id,
                        "question": question,
                        "answer": answer,
                        "expanded_questions": expanded_questions,
                        "total_points": len(items),
                    }
                )

                self.jobs.log(
                    job_id,
                    "faq_row_expansion_completed",
                    "FAQ question expanded",
                    metadata={
                        "row_index": idx,
                        "row_number": row_number,
                        "faq_group_id": faq_group_id,
                        "expanded_count": len(expanded_questions),
                        "points": len(items),
                    },
                )

            faq_dir = self.jobs.get_job_dir(job_id) / "faq"
            faq_dir.mkdir(parents=True, exist_ok=True)

            expanded_path = faq_dir / "expanded_faq.json"
            points_path = faq_dir / "faq_points_preview.json"

            expanded_path.write_text(
                json.dumps(
                    {
                        "job_id": job_id,
                        "customer_id": customer_id,
                        "source_id": source_id,
                        "source_name": source_name,
                        "expand_count": expand_count,
                        "total_rows": len(faq_rows),
                        "total_points": len(all_items),
                        "rows": expansion_records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            points_path.write_text(
                json.dumps(
                    {
                        "job_id": job_id,
                        "total_points": len(all_items),
                        "items": [
                            {
                                "id": item["id"],
                                "text_for_embedding": item["text_for_embedding"],
                                "payload": item["payload"],
                            }
                            for item in all_items
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            self.jobs.update(
                job_id,
                status="faq_expansion_completed",
                stage="faq_expansion",
                stage_status="completed",
                artifacts={
                    "faq_expanded_path": str(expanded_path),
                    "faq_points_path": str(points_path),
                },
                stats={
                    "faq_rows": len(faq_rows),
                    "faq_total_points": len(all_items),
                    "faq_expand_count": expand_count,
                },
            )

            self.jobs.log(
                job_id,
                "faq_expansion_completed",
                "FAQ expansion completed",
                metadata={
                    "faq_rows": len(faq_rows),
                    "total_points": len(all_items),
                    "expanded_path": str(expanded_path),
                    "points_path": str(points_path),
                },
            )

            self.jobs.update(job_id, status="embedding_processing", stage="embedding", stage_status="processing")

            result = await self._embed_and_upsert_items(all_items, job_id=job_id)

            qdrant_dir = self.jobs.get_job_dir(job_id) / "qdrant"
            qdrant_dir.mkdir(parents=True, exist_ok=True)

            upsert_result_path = qdrant_dir / "upsert_result.json"
            upsert_result_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            self.jobs.update(
                job_id,
                status="completed",
                stage="embedding",
                stage_status="completed",
                artifacts={
                    "qdrant_upsert_result_path": str(upsert_result_path),
                },
                stats={
                    "faq_rows": len(faq_rows),
                    "faq_total_points": len(all_items),
                    "total_chunks": len(all_items),
                    "upserted_points": result["upserted_points"],
                    "vector_size": result["vector_size"],
                },
            )
            self.jobs.update(job_id, stage="qdrant_upsert", stage_status="completed")

            self.jobs.log(
                job_id,
                "faq_job_completed",
                "FAQ Excel ingestion completed successfully",
                metadata={
                    "faq_rows": len(faq_rows),
                    "total_points": len(all_items),
                    "upserted_points": result["upserted_points"],
                    "vector_size": result["vector_size"],
                },
            )

        except Exception as e:
            tb = traceback.format_exc()

            self.jobs.log(
                job_id,
                "faq_job_failed",
                "FAQ Excel ingestion failed",
                level="ERROR",
                metadata={
                    "error": repr(e),
                    "traceback": tb,
                },
            )

            self.jobs.update(
                job_id,
                status="failed",
                error=repr(e),
                traceback_text=tb,
            )

    async def process_document_job(self, job_id: str) -> None:
        try:
            meta = self.jobs.read_metadata(job_id)

            customer_id = str(meta["customer_id"])
            source_id = str(meta["source_id"])
            source_type = str(meta["source_type"])
            source_name = str(meta["source_name"])
            revision_key = str(
                meta.get("revision_key")
                or (meta.get("extra_payload") or {}).get("revision_key")
                or build_revision_key(source_name)
                or ""
            ).strip() or None
            extra_payload = meta.get("extra_payload") or {}
            if not isinstance(extra_payload, dict):
                extra_payload = {}
            revision_key = str(
                meta.get("revision_key")
                or extra_payload.get("revision_key")
                or build_revision_key(source_name)
                or ""
            ).strip() or None
            if revision_key:
                extra_payload["revision_key"] = revision_key
                extra_payload.setdefault("update_strategy", "source_id_or_source_name_or_revision_key")

            original_path = Path(meta["artifacts"]["original_path"])
            content = original_path.read_bytes()

            self.jobs.log(
                job_id,
                "job_processing_started",
                "Background ingestion started",
                metadata={
                    "customer_id": customer_id,
                    "source_id": source_id,
                    "source_type": source_type,
                    "source_name": source_name,
                },
            )

            await self._run_stage_with_retry(
                job_id=job_id,
                stage="source_cleanup",
                operation_name="replace_existing_source",
                operation=lambda: self._replace_existing_source(
                    job_id=job_id,
                    customer_id=customer_id,
                    source_id=source_id,
                    source_name=source_name,
                    revision_key=revision_key,
                ),
            )

            if source_type in DOCUMENT_SOURCE_TYPES:
                await self._process_document_pipeline(
                    job_id=job_id,
                    content=content,
                    source_name=source_name,
                    source_type=source_type,
                    customer_id=customer_id,
                    source_id=source_id,
                    extra_payload=extra_payload,
                )

            elif source_type in {"audio", "video"}:
                await self._process_media_pipeline(
                    job_id=job_id,
                    original_path=original_path,
                    source_name=source_name,
                    source_type=source_type,
                    customer_id=customer_id,
                    source_id=source_id,
                    extra_payload=extra_payload,
                )

            else:
                raise ValueError(f"Unsupported source_type during processing: {source_type}")

            self.jobs.update(job_id, status="completed")
            self.jobs.log(job_id, "job_completed", "Ingestion completed successfully")

        except Exception as e:
            tb = traceback.format_exc()

            self.jobs.log(
                job_id,
                "job_failed",
                "Ingestion job failed",
                level="ERROR",
                metadata={
                    "error": repr(e),
                    "traceback": tb,
                },
            )

            self.jobs.update(
                job_id,
                status="failed",
                error=repr(e),
                traceback_text=tb,
            )

    async def _process_document_pipeline(
        self,
        *,
        job_id: str,
        content: bytes,
        source_name: str,
        source_type: str,
        customer_id: str,
        source_id: str,
        extra_payload: dict[str, Any],
    ) -> None:
        conversion = await self._run_stage_with_retry(
            job_id=job_id,
            stage="converted",
            operation_name="conversion",
            operation=lambda: self._run_conversion(
                job_id=job_id,
                content=content,
                filename=source_name,
                source_type=source_type,
            ),
        )

        ocr_result = await self._run_stage_with_retry(
            job_id=job_id,
            stage="ocr",
            operation_name="ocr",
            operation=lambda: self._run_ocr(
                job_id=job_id,
                content=conversion["pdf_content"],
                filename=conversion["pdf_filename"],
                pdf_path=conversion.get("pdf_path"),
            ),
        )

        chunks_json = await self._run_stage_with_retry(
            job_id=job_id,
            stage="chunking",
            operation_name="chunking",
            operation=lambda: self._run_chunking(
                job_id=job_id,
                text=ocr_result["text"],
                source_name=source_name,
            ),
        )

        await self._run_stage_with_retry(
            job_id=job_id,
            stage="qdrant_upsert",
            operation_name="embedding_and_qdrant_upsert",
            operation=lambda: self._run_embedding_and_qdrant(
                job_id=job_id,
                chunks_json=chunks_json,
                customer_id=customer_id,
                source_id=source_id,
                source_type=source_type,
                source_name=source_name,
                extra_payload={
                    **extra_payload,
                    "data_pipeline_job_id": job_id,
                    "ocr_job_id": job_id,
                    "chunking_job_id": job_id,
                    "conversion_job_id": conversion.get("conversion_job_id"),
                    "converted_to_pdf": conversion.get("converted"),
                    "converted_pdf_path": conversion.get("pdf_path"),
                    "total_pages": ocr_result.get("total_pages"),
                    "data_pipeline": "document_rendered_ocr_internal_job_based",
                    "ingestion_job_id": job_id,
                    "ingestion_pipeline": "document_rendered_ocr_internal_job_based",
                },
            ),
        )

        await self._run_stage_with_retry(
            job_id=job_id,
            stage="artifact_cleanup",
            operation_name="artifact_cleanup",
            operation=lambda: self._cleanup_successful_job_artifacts(job_id=job_id),
        )

    async def _process_media_pipeline(
        self,
        *,
        job_id: str,
        original_path: Path,
        source_name: str,
        source_type: str,
        customer_id: str,
        source_id: str,
        extra_payload: dict[str, Any],
    ) -> None:
        asr_result = await self._run_stage_with_retry(
            job_id=job_id,
            stage="asr",
            operation_name="asr",
            operation=lambda: self._run_asr(
                job_id=job_id,
                file_path=original_path,
                filename=source_name,
            ),
        )

        asr_text = asr_result["asr_result"]

        chunks_json = await self._run_stage_with_retry(
            job_id=job_id,
            stage="chunking",
            operation_name="asr_chunking",
            operation=lambda: self._run_asr_chunking(
                job_id=job_id,
                text=asr_text,
                srt_text=asr_result.get("srt_result"),
                source_name=source_name,
            ),
        )

        await self._run_stage_with_retry(
            job_id=job_id,
            stage="qdrant_upsert",
            operation_name="embedding_and_qdrant_upsert",
            operation=lambda: self._run_embedding_and_qdrant(
                job_id=job_id,
                chunks_json=chunks_json,
                customer_id=customer_id,
                source_id=source_id,
                source_type=source_type,
                source_name=source_name,
                extra_payload={
                    **extra_payload,
                    "data_pipeline_job_id": job_id,
                    "asr_job_id": job_id,
                    "chunking_job_id": job_id,
                    "vad_time_seconds": asr_result.get("vad_time_seconds"),
                    "asr_total_time_seconds": asr_result.get("asr_total_time_seconds"),
                    "data_pipeline": "media_asr_internal_job_based",
                    "ingestion_job_id": job_id,
                    "ingestion_pipeline": "media_asr_internal_job_based",
                },
            ),
        )

        await self._run_stage_with_retry(
            job_id=job_id,
            stage="artifact_cleanup",
            operation_name="artifact_cleanup",
            operation=lambda: self._cleanup_successful_job_artifacts(job_id=job_id),
        )

    async def _replace_existing_source(
        self,
        *,
        job_id: str,
        customer_id: str,
        source_id: str,
        source_name: str | None = None,
        revision_key: str | None = None,
    ) -> dict[str, int]:
        if not revision_key and source_name:
            revision_key = build_revision_key(source_name)

        self.jobs.log(
            job_id,
            "replace_existing_source_started",
            "Deleting previous Qdrant points by source_id, source_name, and revision_key",
            metadata={
                "customer_id": customer_id,
                "source_id": source_id,
                "source_name": source_name,
                "revision_key": revision_key,
            },
        )

        deleted_by_source_id = await self.qdrant.delete_source(
            customer_id=customer_id,
            source_id=source_id,
        )

        deleted_by_source_name = 0
        if source_name:
            deleted_by_source_name = await self.qdrant.delete_source_by_name(
                customer_id=customer_id,
                source_name=source_name,
            )

        deleted_by_revision_key = 0
        if revision_key:
            deleted_by_revision_key = await self.qdrant.delete_source_by_revision_key(
                customer_id=customer_id,
                revision_key=revision_key,
            )

        result = {
            "deleted_by_source_id": int(deleted_by_source_id or 0),
            "deleted_by_source_name": int(deleted_by_source_name or 0),
            "deleted_by_revision_key": int(deleted_by_revision_key or 0),
            "deleted_total": int(deleted_by_source_id or 0)
            + int(deleted_by_source_name or 0)
            + int(deleted_by_revision_key or 0),
        }

        self.jobs.log(
            job_id,
            "replace_existing_source_completed",
            "Previous Qdrant points deleted",
            metadata={
                **result,
                "source_id": source_id,
                "source_name": source_name,
                "revision_key": revision_key,
            },
        )

        return result

    async def _run_conversion(
        self,
        *,
        job_id: str,
        content: bytes,
        filename: str,
        source_type: str,
    ) -> dict[str, Any]:
        self.jobs.update(job_id, status="converting", stage="converted", stage_status="processing")
        self.jobs.log(job_id, "conversion_started", "Document conversion to PDF started")

        conversion = self.converter.to_pdf(
            content=content,
            filename=filename,
            source_type=source_type,
        )

        self.jobs.update(
            job_id,
            status="converted",
            stage="converted",
            stage_status="completed",
            artifacts={
                "converted_pdf_path": conversion.get("pdf_path"),
            },
        )

        self.jobs.log(
            job_id,
            "conversion_completed",
            "Document conversion completed",
            metadata={
                "converted": conversion.get("converted"),
                "pdf_path": conversion.get("pdf_path"),
                "pdf_filename": conversion.get("pdf_filename"),
            },
        )

        return conversion

    async def _run_ocr(
        self,
        *,
        job_id: str,
        content: bytes,
        filename: str,
        pdf_path: str | None,
    ) -> dict[str, Any]:
        self.jobs.update(job_id, status="ocr_processing", stage="ocr", stage_status="processing")

        ocr_result = await self.ocr.pdf_to_text(
            job_id=job_id,
            content=content,
            filename=filename,
            pdf_path=pdf_path,
        )

        text = ocr_result["text"]

        if not text or not text.strip():
            raise ValueError("OCR text is empty")

        self.jobs.update(
            job_id,
            status="ocr_completed",
            stage="ocr",
            stage_status="completed",
            artifacts={
                "ocr_text_path": ocr_result["final_text_path"],
            },
            stats={
                "total_pages": ocr_result.get("total_pages"),
                "ocr_text_chars": len(text),
            },
        )

        return ocr_result

    async def _run_asr(
        self,
        *,
        job_id: str,
        file_path: Path,
        filename: str,
    ) -> dict[str, Any]:
        self.jobs.update(job_id, status="asr_processing", stage="asr", stage_status="processing")

        self.jobs.log(
            job_id,
            "asr_started",
            "Sending media file to ASR service",
            metadata={
                "file_path": str(file_path),
                "filename": filename,
                "asr_service_base_url": settings.asr_service_base_url,
                "asr_process_endpoint": settings.asr_process_endpoint,
            },
        )

        payload = await self.asr_client.transcribe_file(
            file_path=file_path,
            filename=filename,
        )

        asr_text = payload.get("asr_result") or ""
        srt_text = payload.get("srt_result") or ""

        if not asr_text.strip():
            raise ValueError("ASR result is empty")

        job_dir = self.jobs.get_job_dir(job_id)
        asr_dir = job_dir / "asr"
        asr_dir.mkdir(parents=True, exist_ok=True)

        asr_text_path = asr_dir / "final_asr.txt"
        asr_response_path = asr_dir / "asr_response.json"
        srt_path = asr_dir / "result.srt"

        asr_text_path.write_text(asr_text, encoding="utf-8")
        asr_response_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if srt_text:
            srt_path.write_text(srt_text, encoding="utf-8")

        self.jobs.update(
            job_id,
            status="asr_completed",
            stage="asr",
            stage_status="completed",
            artifacts={
                "asr_text_path": str(asr_text_path),
                "asr_response_path": str(asr_response_path),
                "srt_path": str(srt_path) if srt_text else None,
            },
            stats={
                "asr_text_chars": len(asr_text),
                "vad_time_seconds": payload.get("vad_time_seconds"),
                "asr_total_time_seconds": payload.get("asr_total_time_seconds"),
            },
        )

        self.jobs.log(
            job_id,
            "asr_completed",
            "ASR completed",
            metadata={
                "asr_text_chars": len(asr_text),
                "asr_text_path": str(asr_text_path),
                "asr_response_path": str(asr_response_path),
                "srt_path": str(srt_path) if srt_text else None,
                "preview": asr_text[:500],
                "vad_time_seconds": payload.get("vad_time_seconds"),
                "asr_total_time_seconds": payload.get("asr_total_time_seconds"),
            },
        )

        return payload

    async def _run_chunking(
        self,
        *,
        job_id: str,
        text: str,
        source_name: str,
    ) -> dict[str, Any]:
        self.jobs.update(job_id, status="chunking_processing", stage="chunking", stage_status="processing")

        chunks_json = await self.chunker.chunk_text(
            text=text,
            source_name=source_name,
            job_id=job_id,
        )

        chunks_json_path = self.jobs.get_job_dir(job_id) / "chunks" / "final_chunks.json"

        self.jobs.update(
            job_id,
            status="chunking_completed",
            stage="chunking",
            stage_status="completed",
            artifacts={
                "chunks_json_path": str(chunks_json_path),
            },
            stats={
                "total_chunks": chunks_json.get("total_chunks", 0),
            },
        )

        return chunks_json

    async def _run_asr_chunking(
        self,
        *,
        job_id: str,
        text: str,
        srt_text: str | None,
        source_name: str,
    ) -> dict[str, Any]:
        self.jobs.update(job_id, status="chunking_processing", stage="chunking", stage_status="processing")

        chunks_json = await self.asr_chunker.chunk_transcript(
            text=text,
            srt_text=srt_text,
            source_name=source_name,
            job_id=job_id,
        )

        chunks_json_path = self.jobs.get_job_dir(job_id) / "chunks" / "final_chunks.json"

        self.jobs.update(
            job_id,
            status="chunking_completed",
            stage="chunking",
            stage_status="completed",
            artifacts={
                "chunks_json_path": str(chunks_json_path),
            },
            stats={
                "total_chunks": chunks_json.get("total_chunks", 0),
            },
        )

        return chunks_json

    async def _run_embedding_and_qdrant(
        self,
        *,
        job_id: str,
        chunks_json: dict[str, Any],
        customer_id: str,
        source_id: str,
        source_type: str,
        source_name: str,
        extra_payload: dict[str, Any],
    ) -> dict[str, Any]:
        self.jobs.update(job_id, status="embedding_processing", stage="embedding", stage_status="processing")

        items = normalize_document_chunks(
            chunks_json,
            customer_id=customer_id,
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            embedding_model=settings.embedding_model,
            extra_payload=extra_payload,
        )

        result = await self._embed_and_upsert_items(items, job_id=job_id)

        job_dir = self.jobs.get_job_dir(job_id)
        qdrant_dir = job_dir / "qdrant"
        qdrant_dir.mkdir(parents=True, exist_ok=True)

        upsert_result_path = qdrant_dir / "upsert_result.json"
        upsert_result_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self.jobs.update(
            job_id,
            status="qdrant_completed",
            stage="embedding",
            stage_status="completed",
            artifacts={
                "qdrant_upsert_result_path": str(upsert_result_path),
            },
            stats={
                "total_chunks": chunks_json.get("total_chunks", result["total_chunks"]),
                "total_context_units": chunks_json.get("total_context_units", 0),
                "total_relations": chunks_json.get("total_relations", 0),
                "total_points": result["total_chunks"],
                "upserted_points": result["upserted_points"],
                "vector_size": result["vector_size"],
            },
        )

        self.jobs.update(job_id, stage="qdrant_upsert", stage_status="completed")

        return result

    async def _embed_and_upsert_items(self, items: list[dict], job_id: str | None = None) -> dict:
        if not items:
            raise ValueError("No datapoints were produced for embedding/upsert")

        if job_id:
            self.jobs.log(job_id, "embedding_started", "Embedding started", metadata={"items": len(items)})

        first_vector = await self.embedding_client.embed_one(items[0]["text_for_embedding"])
        vector_size = len(first_vector)

        await self.qdrant.ensure_collection(vector_size=vector_size)

        vectors: list[list[float]] = [first_vector]
        remaining_items = items[1:]
        batch_size = max(1, settings.batch_size)

        for start in range(0, len(remaining_items), batch_size):
            batch = remaining_items[start:start + batch_size]
            texts = [item["text_for_embedding"] for item in batch]
            batch_vectors = await self.embedding_client.embed_batch(texts)
            vectors.extend(batch_vectors)

            if job_id:
                self.jobs.log(
                    job_id,
                    "embedding_batch_completed",
                    "Embedding batch completed",
                    metadata={
                        "start": start,
                        "batch_size": len(batch),
                        "total_vectors": len(vectors),
                    },
                )

        if job_id:
            self.jobs.update(job_id, stage="embedding", stage_status="completed")
            self.jobs.update(job_id, stage="qdrant_upsert", stage_status="processing")

            self.jobs.log(
                job_id,
                "qdrant_upsert_started",
                "Qdrant upsert started",
                metadata={
                    "points": len(items),
                    "vector_size": vector_size,
                },
            )

        upserted = await self.qdrant.upsert_points(items, vectors)

        if int(upserted) != len(items):
            raise RuntimeError(
                f"Qdrant upsert count mismatch: expected={len(items)} actual={upserted}"
            )

        if job_id:
            self.jobs.log(
                job_id,
                "qdrant_upsert_completed",
                "Qdrant upsert completed",
                metadata={
                    "upserted": upserted,
                    "vector_size": vector_size,
                },
            )

        return {
            "total_chunks": len(items),
            "upserted_points": upserted,
            "vector_size": vector_size,
        }

    async def resume_indexing_from_chunks(self, job_id: str) -> dict[str, Any]:
        meta = self.jobs.read_metadata(job_id)
        chunks_json = self.get_job_chunks(job_id)

        customer_id = str(meta["customer_id"])
        source_id = str(meta["source_id"])
        source_type = str(meta["source_type"])
        source_name = str(meta["source_name"])

        self.jobs.log(
            job_id,
            "resume_indexing_started",
            "Resuming embedding + Qdrant indexing from saved chunks",
        )

        await self._run_stage_with_retry(
            job_id=job_id,
            stage="source_cleanup",
            operation_name="replace_existing_source",
            operation=lambda: self._replace_existing_source(
                job_id=job_id,
                customer_id=customer_id,
                source_id=source_id,
            ),
        )

        result = await self._run_embedding_and_qdrant(
            job_id=job_id,
            chunks_json=chunks_json,
            customer_id=customer_id,
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            extra_payload={
                **(meta.get("extra_payload") or {}),
                "ingestion_job_id": job_id,
                "resumed_from_chunks": True,
            },
        )

        await self._run_stage_with_retry(
            job_id=job_id,
            stage="artifact_cleanup",
            operation_name="artifact_cleanup",
            operation=lambda: self._cleanup_successful_job_artifacts(job_id=job_id),
        )

        self.jobs.update(job_id, status="completed")
        self.jobs.log(job_id, "resume_indexing_completed", "Resume indexing completed")

        return result

    async def ingest_chunks_file(
        self,
        *,
        customer_id: str,
        source_id: str,
        source_type: str,
        source_name: str | None,
        chunks_json_path: str,
        extra_payload: dict | None = None,
    ) -> dict:
        raw = load_chunks_file(chunks_json_path)

        items = normalize_document_chunks(
            raw,
            customer_id=customer_id,
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            embedding_model=settings.embedding_model,
            extra_payload=extra_payload,
        )

        return await self._embed_and_upsert_items(items)

    async def delete_source(self, *, customer_id: str, source_id: str) -> dict:
        deleted_count = await self.qdrant.delete_source(
            customer_id=customer_id,
            source_id=source_id,
        )

        return {
            "customer_id": customer_id,
            "source_id": source_id,
            "deleted_points": deleted_count,
        }

    async def inspect_source(self, *, customer_id: str, source_id: str, limit: int = 20) -> dict:
        count = await self.qdrant.count_source(
            customer_id=customer_id,
            source_id=source_id,
        )

        points = await self.qdrant.scroll_source_points(
            customer_id=customer_id,
            source_id=source_id,
            limit=limit,
        )

        return {
            "customer_id": customer_id,
            "source_id": source_id,
            "count": count,
            "points": points,
        }

    async def _cleanup_successful_job_artifacts(self, *, job_id: str) -> dict[str, Any]:
        job_dir = self.jobs.get_job_dir(job_id)

        targets: list[Path] = [
            job_dir / "original",
            job_dir / "converted",
            job_dir / "ocr" / "images",
            job_dir / "ocr" / "pdf_chunks",
        ]

        targets.extend(sorted((job_dir / "ocr").glob("page_*.txt")))

        deleted_paths: list[str] = []
        missing_paths: list[str] = []
        failed_paths: list[dict[str, str]] = []
        freed_bytes = 0

        def path_size(path: Path) -> int:
            if not path.exists():
                return 0

            if path.is_file():
                try:
                    return path.stat().st_size
                except OSError:
                    return 0

            total = 0
            for child in path.rglob("*"):
                if child.is_file():
                    try:
                        total += child.stat().st_size
                    except OSError:
                        pass
            return total

        for target in targets:
            try:
                if not target.exists():
                    missing_paths.append(str(target))
                    continue

                freed_bytes += path_size(target)

                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()

                deleted_paths.append(str(target))

            except Exception as e:
                failed_paths.append(
                    {
                        "path": str(target),
                        "error": repr(e),
                    }
                )

        if failed_paths:
            raise RuntimeError(
                "Artifact cleanup failed for some paths: "
                + json.dumps(failed_paths, ensure_ascii=False)
            )

        result = {
            "deleted_paths": deleted_paths,
            "missing_paths": missing_paths,
            "freed_bytes": freed_bytes,
            "deleted_count": len(deleted_paths),
            "missing_count": len(missing_paths),
        }

        self.jobs.update(
            job_id,
            stage="artifact_cleanup",
            stage_status="completed",
            artifacts={
                "artifact_cleanup_result": result,
            },
            stats={
                "artifact_cleanup_deleted_count": len(deleted_paths),
                "artifact_cleanup_freed_bytes": freed_bytes,
            },
        )

        self.jobs.log(
            job_id,
            "artifact_cleanup_completed",
            "Temporary pipeline artifacts deleted",
            metadata=result,
        )

        return result

    def get_job_status(self, job_id: str) -> dict:
        return self.jobs.read_metadata(job_id)

    def get_job_logs(self, job_id: str, limit: int = 200) -> list[dict]:
        return self.jobs.read_logs(job_id, limit=limit)

    def get_job_ocr_text(self, job_id: str) -> str:
        meta = self.jobs.read_metadata(job_id)
        path = meta.get("artifacts", {}).get("ocr_text_path")
        if not path:
            raise FileNotFoundError("OCR text not available for this job")
        return Path(path).read_text(encoding="utf-8")

    def get_job_asr_text(self, job_id: str) -> str:
        meta = self.jobs.read_metadata(job_id)
        path = meta.get("artifacts", {}).get("asr_text_path")
        if not path:
            raise FileNotFoundError("ASR text not available for this job")
        return Path(path).read_text(encoding="utf-8")

    def get_job_chunks(self, job_id: str) -> dict:
        meta = self.jobs.read_metadata(job_id)
        artifacts = meta.get("artifacts", {}) or {}

        path = artifacts.get("chunks_json_path")

        # FAQ jobs do not create chunks/final_chunks.json.
        # They create FAQ point artifacts instead.
        if not path and meta.get("source_type") == "faq":
            path = artifacts.get("faq_points_path")

        if not path:
            raise FileNotFoundError("Chunks JSON not available for this job")

        return json.loads(Path(path).read_text(encoding="utf-8"))

    def get_job_faq_expanded(self, job_id: str) -> dict:
        meta = self.jobs.read_metadata(job_id)
        path = (meta.get("artifacts", {}) or {}).get("faq_expanded_path")

        if not path:
            raise FileNotFoundError("FAQ expanded artifact not available for this job")

        return json.loads(Path(path).read_text(encoding="utf-8"))

    def get_job_faq_points(self, job_id: str) -> dict:
        meta = self.jobs.read_metadata(job_id)
        path = (meta.get("artifacts", {}) or {}).get("faq_points_path")

        if not path:
            raise FileNotFoundError("FAQ points artifact not available for this job")

        return json.loads(Path(path).read_text(encoding="utf-8"))

    async def search(
        self,
        *,
        customer_id: str,
        query: str,
        limit: int,
        source_ids: list[str] | None = None,
        source_types: list[str] | None = None,
    ):
        query_vector = await self.embedding_client.embed_one(query)

        return await self.qdrant.search(
            query_vector=query_vector,
            customer_id=customer_id,
            limit=limit,
            source_ids=source_ids,
            source_types=source_types,
        )
