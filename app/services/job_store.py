from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JobStore:
    def __init__(self) -> None:
        self.root = Path("storage/jobs")
        self.root.mkdir(parents=True, exist_ok=True)

    def now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def build_initial_stages(self, source_type: str) -> dict[str, str]:
        """
        Build a production-safe stage map based on the pipeline type.

        Status meanings:
        - pending: this stage is expected to run but has not started yet.
        - processing: this stage is currently running.
        - completed: this stage finished successfully.
        - failed: this stage failed.
        - not_applicable: this stage does not belong to this source_type pipeline.
        """
        source_type = (source_type or "unknown").strip().lower()

        stages = {
            "received": "pending",
            "source_cleanup": "pending",
            "converted": "not_applicable",
            "ocr": "not_applicable",
            "asr": "not_applicable",
            "chunking": "not_applicable",
            "faq_reading": "not_applicable",
            "faq_expansion": "not_applicable",
            "embedding": "pending",
            "qdrant_upsert": "pending",
            "artifact_cleanup": "not_applicable",
        }

        if source_type in {"pdf", "txt", "doc", "docx"}:
            stages.update(
                {
                    "converted": "pending",
                    "ocr": "pending",
                    "chunking": "pending",
                    "artifact_cleanup": "pending",
                }
            )

        elif source_type in {"audio", "video", "wav", "mp3", "m4a", "ogg", "flac", "mp4", "mov", "avi", "mkv", "webm"}:
            stages.update(
                {
                    "asr": "pending",
                    "chunking": "pending",
                    "artifact_cleanup": "pending",
                }
            )

        elif source_type == "faq":
            stages.update(
                {
                    "faq_reading": "pending",
                    "faq_expansion": "pending",
                    "artifact_cleanup": "not_applicable",
                }
            )

        return stages

    def create_job(
        self,
        *,
        customer_id: str,
        source_id: str,
        source_type: str,
        source_name: str,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        job_dir = self.get_job_dir(job_id)

        for sub in ("original", "converted", "ocr", "asr", "chunks", "qdrant"):
            (job_dir / sub).mkdir(parents=True, exist_ok=True)

        metadata = {
            "job_id": job_id,
            "status": "created",
            "customer_id": str(customer_id),
            "source_id": str(source_id),
            "source_type": str(source_type),
            "source_name": str(source_name),
            "created_at": self.now(),
            "updated_at": self.now(),
            "stages": self.build_initial_stages(source_type),
            "artifacts": {
                "original_path": None,
                "converted_pdf_path": None,
                "ocr_text_path": None,
                "asr_text_path": None,
                "asr_response_path": None,
                "srt_path": None,
                "chunks_json_path": None,
                "qdrant_upsert_result_path": None,
                "faq_expanded_path": None,
                "faq_points_path": None,
            },
            "stats": {
                "total_pages": None,
                "ocr_text_chars": 0,
                "asr_text_chars": 0,
                "vad_time_seconds": None,
                "asr_total_time_seconds": None,
                "total_chunks": 0,
                "upserted_points": 0,
                "vector_size": 0,
            },
            "extra_payload": extra_payload or {},
            "error": None,
            "traceback": None,
        }

        self.write_metadata(job_id, metadata)
        self.log(
            job_id,
            "job_created",
            "Job created",
            metadata={
                "customer_id": customer_id,
                "source_id": source_id,
                "source_type": source_type,
                "source_name": source_name,
            },
        )

        return metadata

    def get_job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def get_metadata_path(self, job_id: str) -> Path:
        return self.get_job_dir(job_id) / "metadata.json"

    def get_logs_path(self, job_id: str) -> Path:
        return self.get_job_dir(job_id) / "logs.jsonl"

    def read_metadata(self, job_id: str) -> dict[str, Any]:
        path = self.get_metadata_path(job_id)
        if not path.exists():
            raise FileNotFoundError(f"Job not found: {job_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def write_metadata(self, job_id: str, metadata: dict[str, Any]) -> None:
        path = self.get_metadata_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata["updated_at"] = self.now()
        path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    def update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        stage_status: str | None = None,
        artifacts: dict[str, Any] | None = None,
        stats: dict[str, Any] | None = None,
        error: str | None = None,
        traceback_text: str | None = None,
    ) -> dict[str, Any]:
        metadata = self.read_metadata(job_id)

        if status is not None:
            metadata["status"] = status

        if stage is not None and stage_status is not None:
            metadata["stages"][stage] = stage_status

        if artifacts:
            metadata["artifacts"].update(artifacts)

        if stats:
            metadata["stats"].update(stats)

        if error is not None:
            metadata["error"] = error

        if traceback_text is not None:
            metadata["traceback"] = traceback_text

        self.write_metadata(job_id, metadata)
        return metadata

    def log(
        self,
        job_id: str,
        event: str,
        message: str,
        *,
        level: str = "INFO",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "ts": self.now(),
            "level": level,
            "event": event,
            "message": message,
            "metadata": metadata or {},
        }

        path = self.get_logs_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[Ingestion][{level}] job_id={job_id} event={event} - {message}", flush=True)

    def read_logs(self, job_id: str, limit: int = 200) -> list[dict[str, Any]]:
        path = self.get_logs_path(job_id)
        if not path.exists():
            return []

        lines = path.read_text(encoding="utf-8").splitlines()
        lines = lines[-limit:]

        result = []
        for line in lines:
            try:
                result.append(json.loads(line))
            except Exception:
                result.append({"raw": line})

        return result
