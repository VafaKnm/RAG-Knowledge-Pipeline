from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.source_identity import build_revision_key, normalize_source_name, source_stem
from app.services.ingest_service import IngestService


APP_TITLE = "IDRO Helper Data Ingest Service"

# ثابت‌های پروژه
CUSTOMER_ID = "idro"
INGESTION_API_BASE = "http://192.168.88.62:9074"

# همیشه واقعی اجرا شود؛ dry-run پارامتر بیرونی نیست.
DRY_RUN = False

# helper باید منتظر تمام شدن هر فایل بماند.
POLL = True

# اگر یک فایل fail شد، batch متوقف شود تا دیتای نیمه‌کاره کنترل شود.
STOP_ON_FAILURE = True

# طبق تصمیم شما، کدهای ۴ بخشی هم dakheli حساب شوند.
TREAT_4_PART_CODE_AS_DAKHELI = True

# فقط فاصله چک کردن status است؛ روی سرعت پردازش اثر مستقیم ندارد.
POLL_INTERVAL_SECONDS = 30

# هیچ timeout کلی نداریم؛ فایل‌های بزرگ می‌توانند ساعت‌ها طول بکشند.
POSITIVE_QUESTION_BATCH_SIZE = 32

VALID_EXTENSIONS = {
    ".doc": "doc",
    ".docx": "docx",
    ".pdf": "pdf",
}

ALLOWED_ROOTS = [
    "/home/n8n/idro/idro_files/original_files",
    "/home/n8n/idro/idro_files/processed_files",
]

JOB_ROOT = ROOT / "storage" / "helper_ingest_jobs"

CODE_5_RE = re.compile(r"^[A-Z]-[A-Z]{3}-[A-Z]{2}-\d{3}-\d+$", re.IGNORECASE)
CODE_4_RE = re.compile(r"^[A-Z]-[A-Z]{3}-[A-Z]{2}-\d{3}$", re.IGNORECASE)

app = FastAPI(title=APP_TITLE, version="0.2.0")


class FolderIngestRequest(BaseModel):
    folder_path: str = Field(..., description="Input folder path on the server")
    recursive: bool = Field(
        default=False,
        description="If true, include files inside subfolders too. Default false is safer.",
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_code_5(source_name: str) -> bool:
    return bool(CODE_5_RE.match(source_stem(source_name)))


def is_code_4(source_name: str) -> bool:
    return bool(CODE_4_RE.match(source_stem(source_name)))


def classify_priority(source_name: str) -> str:
    if is_code_5(source_name):
        return "dakheli"

    if TREAT_4_PART_CODE_AS_DAKHELI and is_code_4(source_name):
        return "dakheli"

    return "khareji"


def safe_source_id(source_name: str, priority: str) -> str:
    h = hashlib.sha1(source_name.encode("utf-8")).hexdigest()[:12]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_name).strip("_")
    safe = safe[:80] if safe else "file"
    return f"{CUSTOMER_ID}__helper__{priority}__{safe}__{h}"


def job_dir(job_id: str) -> Path:
    return JOB_ROOT / job_id


def manifest_path(job_id: str) -> Path:
    return job_dir(job_id) / "manifest.json"


def save_manifest(job_id: str, data: dict[str, Any]) -> None:
    job_dir(job_id).mkdir(parents=True, exist_ok=True)
    manifest_path(job_id).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_manifest(job_id: str) -> dict[str, Any]:
    path = manifest_path(job_id)

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Helper job not found: {job_id}")

    return json.loads(path.read_text(encoding="utf-8"))


def ensure_allowed_folder(folder_path: str) -> Path:
    folder = Path(folder_path).expanduser().resolve()

    if not folder.exists():
        raise HTTPException(status_code=400, detail=f"Folder does not exist: {folder}")

    if not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a folder: {folder}")

    allowed = [Path(p).expanduser().resolve() for p in ALLOWED_ROOTS]

    if not any(folder == root or root in folder.parents for root in allowed):
        raise HTTPException(
            status_code=403,
            detail={
                "message": "Folder path is outside allowed roots",
                "folder": str(folder),
                "allowed_roots": [str(p) for p in allowed],
            },
        )

    return folder


def scan_files(folder: Path, *, recursive: bool) -> list[Path]:
    iterator = folder.rglob("*") if recursive else folder.iterdir()

    files = [
        p for p in iterator
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]

    return sorted(files, key=lambda p: normalize_source_name(str(p.relative_to(folder))))


def build_record(*, folder: Path, file_path: Path) -> dict[str, Any]:
    source_name = normalize_source_name(file_path.name)
    source_type = VALID_EXTENSIONS[file_path.suffix.lower()]

    revision_key = build_revision_key(source_name)
    if not revision_key:
        revision_key = source_stem(source_name)

    priority = classify_priority(source_name)

    extra_payload = {
        "priority": priority,
        "revision_key": revision_key,
        "update_strategy": "source_id_or_source_name_or_revision_key",
    }

    return {
        "source_name": source_name,
        "source_type": source_type,
        "source_id": safe_source_id(source_name, priority),
        "file_path": str(file_path),
        "relative_path": str(file_path.relative_to(folder)),
        "revision_key": revision_key,
        "priority": priority,
        "is_code_5": is_code_5(source_name),
        "is_code_4": is_code_4(source_name),
        "extra_payload": extra_payload,
        "status": "pending",
        "ingestion_job_id": None,
        "submit_response": None,
        "final_response": None,
        "positive_question_response": None,
        "error": None,
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }


def check_duplicate_revision_keys(records: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    by_revision: dict[str, list[str]] = {}

    for rec in records.values():
        rk = str(rec.get("revision_key") or "").strip()
        if not rk:
            continue
        by_revision.setdefault(rk, []).append(rec["relative_path"])

    return {
        rk: names
        for rk, names in by_revision.items()
        if len(names) > 1
    }


def create_helper_manifest(req: FolderIngestRequest) -> dict[str, Any]:
    folder = ensure_allowed_folder(req.folder_path)
    files = scan_files(folder, recursive=req.recursive)

    records: dict[str, dict[str, Any]] = {}

    for p in files:
        rec = build_record(folder=folder, file_path=p)
        records[rec["relative_path"]] = rec

    duplicates = check_duplicate_revision_keys(records)

    priority_counts = Counter(rec["priority"] for rec in records.values())
    source_type_counts = Counter(rec["source_type"] for rec in records.values())

    return {
        "helper_job_id": str(uuid.uuid4()),
        "status": "planned",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "request": req.dict(),
        "constants": {
            "customer_id": CUSTOMER_ID,
            "ingestion_api_base": INGESTION_API_BASE,
            "dry_run": DRY_RUN,
            "poll": POLL,
            "stop_on_failure": STOP_ON_FAILURE,
            "treat_4_part_code_as_dakheli": TREAT_4_PART_CODE_AS_DAKHELI,
            "poll_interval_seconds": POLL_INTERVAL_SECONDS,
            "positive_question_batch_size": POSITIVE_QUESTION_BATCH_SIZE,
        },
        "folder_path": str(folder),
        "total_files": len(records),
        "priority_counts": dict(priority_counts),
        "source_type_counts": dict(source_type_counts),
        "duplicate_revision_keys": duplicates,
        "records": records,
        "logs": [],
    }


def append_log(
    manifest: dict[str, Any],
    event: str,
    message: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    manifest.setdefault("logs", []).append(
        {
            "time": utc_now(),
            "event": event,
            "message": message,
            "metadata": metadata or {},
        }
    )


def submit_to_ingestion(rec: dict[str, Any]) -> dict[str, Any]:
    url = INGESTION_API_BASE.rstrip("/") + "/api/v1/data-pipeline/document-jobs"

    extra_payload = dict(rec["extra_payload"])
    extra_payload["priority"] = rec["priority"]
    extra_payload["revision_key"] = rec["revision_key"]
    extra_payload.setdefault("update_strategy", "source_id_or_source_name_or_revision_key")

    data = {
        "customer_id": CUSTOMER_ID,
        "source_type": rec["source_type"],
        "source_id": rec["source_id"],
        "extra_payload_json": json.dumps(extra_payload, ensure_ascii=False),
    }

    file_path = Path(rec["file_path"])

    with file_path.open("rb") as f:
        files = {
            "file": (rec["source_name"], f, "application/octet-stream")
        }

        # بدون timeout، چون فایل‌ها/شبکه می‌توانند کند باشند.
        resp = requests.post(url, data=data, files=files)

    if resp.status_code >= 400:
        raise RuntimeError(f"submit failed HTTP {resp.status_code}: {resp.text[:3000]}")

    return resp.json()


def poll_ingestion_job(ingestion_job_id: str) -> dict[str, Any]:
    url = INGESTION_API_BASE.rstrip("/") + f"/api/v1/data-pipeline/jobs/{ingestion_job_id}"

    while True:
        # بدون timeout کلی
        resp = requests.get(url)

        if resp.status_code >= 400:
            raise RuntimeError(f"poll failed HTTP {resp.status_code}: {resp.text[:3000]}")

        data = resp.json()
        status = str(data.get("status") or "").lower()

        if status in {"completed", "done", "success"}:
            return data

        if status in {"failed", "error"}:
            raise RuntimeError(json.dumps(data, ensure_ascii=False)[:8000])

        time.sleep(POLL_INTERVAL_SECONDS)


def run_positive_questions_after_file() -> dict[str, Any]:
    """
    بعد از هر فایل اجرا می‌شود.
    ابزار backfill_positive_questions معمولاً فقط positive_questionهای missing را می‌سازد.
    بنابراین اجرای آن بعد از هر فایل باعث می‌شود همان فایل تازه-ingest‌شده هم قبل از فایل بعدی کامل شود.
    """
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "backfill_positive_questions.py"),
        "--customer-id",
        CUSTOMER_ID,
        "--apply",
        "--batch-size",
        str(POSITIVE_QUESTION_BATCH_SIZE),
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    started = time.time()

    # بدون timeout
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    duration = round(time.time() - started, 3)

    output = proc.stdout or ""

    result = {
        "command": cmd,
        "returncode": proc.returncode,
        "duration_seconds": duration,
        "output_tail": output[-8000:],
    }

    if proc.returncode != 0:
        raise RuntimeError(
            "positive_question backfill failed: "
            + json.dumps(result, ensure_ascii=False)[:10000]
        )

    return result


def run_helper_job(job_id: str) -> None:
    manifest = load_manifest(job_id)

    manifest["status"] = "running"
    manifest["updated_at"] = utc_now()
    append_log(manifest, "helper_started", "Helper ingest job started")
    save_manifest(job_id, manifest)

    try:
        if manifest.get("duplicate_revision_keys"):
            raise RuntimeError(
                "Duplicate revision_key values found inside this folder. "
                "This is unsafe because later files can delete earlier files."
            )

        records = manifest["records"]

        for relative_path, rec in records.items():
            if rec.get("status") not in {"pending", "failed", "undone"}:
                continue

            append_log(
                manifest,
                "file_started",
                f"Processing file: {relative_path}",
                {
                    "source_name": rec.get("source_name"),
                    "relative_path": relative_path,
                    "priority": rec.get("priority"),
                    "revision_key": rec.get("revision_key"),
                },
            )

            rec["status"] = "submitting"
            rec["updated_at"] = utc_now()
            rec["error"] = None
            save_manifest(job_id, manifest)

            try:
                submit_response = submit_to_ingestion(rec)

                ingestion_job_id = submit_response.get("job_id")
                if not ingestion_job_id:
                    raise RuntimeError(f"submit response has no job_id: {submit_response}")

                rec["ingestion_job_id"] = ingestion_job_id
                rec["submit_response"] = submit_response
                rec["status"] = "submitted"
                rec["updated_at"] = utc_now()
                save_manifest(job_id, manifest)

                rec["status"] = "polling_ingestion"
                rec["updated_at"] = utc_now()
                save_manifest(job_id, manifest)

                final_response = poll_ingestion_job(ingestion_job_id)

                rec["final_response"] = final_response
                rec["status"] = "ingestion_done"
                rec["updated_at"] = utc_now()
                save_manifest(job_id, manifest)

                append_log(
                    manifest,
                    "ingestion_completed",
                    f"Ingestion completed: {relative_path}",
                    {"ingestion_job_id": ingestion_job_id},
                )
                save_manifest(job_id, manifest)

                rec["status"] = "positive_questions_processing"
                rec["updated_at"] = utc_now()
                save_manifest(job_id, manifest)

                pq_result = run_positive_questions_after_file()

                rec["positive_question_response"] = pq_result
                rec["status"] = "done"
                rec["updated_at"] = utc_now()
                save_manifest(job_id, manifest)

                append_log(
                    manifest,
                    "file_completed",
                    f"File completed with positive questions: {relative_path}",
                    {
                        "ingestion_job_id": ingestion_job_id,
                        "positive_question_duration_seconds": pq_result.get("duration_seconds"),
                    },
                )
                save_manifest(job_id, manifest)

            except Exception as e:
                rec["status"] = "failed"
                rec["error"] = str(e)
                rec["updated_at"] = utc_now()

                append_log(
                    manifest,
                    "file_failed",
                    f"File failed: {relative_path}",
                    {
                        "source_name": rec.get("source_name"),
                        "relative_path": relative_path,
                        "error": str(e),
                        "ingestion_job_id": rec.get("ingestion_job_id"),
                    },
                )

                save_manifest(job_id, manifest)

                if STOP_ON_FAILURE:
                    raise

        final_counts = Counter(rec.get("status") for rec in records.values())
        manifest["status"] = "completed"
        manifest["status_counts"] = dict(final_counts)
        manifest["updated_at"] = utc_now()
        append_log(manifest, "helper_completed", "Helper ingest job completed", dict(final_counts))
        save_manifest(job_id, manifest)

    except Exception as e:
        records = manifest.get("records") or {}
        final_counts = Counter(rec.get("status") for rec in records.values())

        manifest["status"] = "failed"
        manifest["status_counts"] = dict(final_counts)
        manifest["error"] = str(e)
        manifest["updated_at"] = utc_now()
        append_log(manifest, "helper_failed", "Helper ingest job failed", {"error": str(e)})
        save_manifest(job_id, manifest)


@app.post("/api/v1/helper/folder-ingest")
def folder_ingest(req: FolderIngestRequest, background_tasks: BackgroundTasks):
    manifest = create_helper_manifest(req)
    job_id = manifest["helper_job_id"]

    JOB_ROOT.mkdir(parents=True, exist_ok=True)

    if manifest["total_files"] <= 0:
        manifest["status"] = "empty"
        manifest["updated_at"] = utc_now()
        save_manifest(job_id, manifest)

        return {
            "helper_job_id": job_id,
            "status": "empty",
            "message": "No .doc/.docx/.pdf files found",
            "manifest_path": str(manifest_path(job_id)),
        }

    if manifest.get("duplicate_revision_keys"):
        manifest["status"] = "blocked_duplicate_revision_keys"
        manifest["updated_at"] = utc_now()
        save_manifest(job_id, manifest)

        return {
            "helper_job_id": job_id,
            "status": manifest["status"],
            "message": "Duplicate revision_key values found. Review manifest before running.",
            "duplicate_revision_keys": manifest["duplicate_revision_keys"],
            "manifest_path": str(manifest_path(job_id)),
        }

    save_manifest(job_id, manifest)
    background_tasks.add_task(run_helper_job, job_id)

    return {
        "helper_job_id": job_id,
        "status": "started",
        "total_files": manifest["total_files"],
        "priority_counts": manifest["priority_counts"],
        "source_type_counts": manifest["source_type_counts"],
        "manifest_path": str(manifest_path(job_id)),
        "constants": manifest["constants"],
    }


@app.get("/api/v1/helper/jobs/{helper_job_id}")
def get_helper_job(helper_job_id: str):
    manifest = load_manifest(helper_job_id)
    records = manifest.get("records") or {}

    status_counts = Counter(rec.get("status") for rec in records.values())
    priority_counts = Counter(rec.get("priority") for rec in records.values())
    source_type_counts = Counter(rec.get("source_type") for rec in records.values())

    return {
        "helper_job_id": helper_job_id,
        "status": manifest.get("status"),
        "error": manifest.get("error"),
        "created_at": manifest.get("created_at"),
        "updated_at": manifest.get("updated_at"),
        "folder_path": manifest.get("folder_path"),
        "total_files": len(records),
        "status_counts": dict(status_counts),
        "priority_counts": dict(priority_counts),
        "source_type_counts": dict(source_type_counts),
        "duplicate_revision_keys": manifest.get("duplicate_revision_keys"),
        "manifest_path": str(manifest_path(helper_job_id)),
        "constants": manifest.get("constants"),
        "records": records,
        "logs": manifest.get("logs", [])[-80:],
    }


@app.post("/api/v1/helper/jobs/{helper_job_id}/resume")
def resume_helper_job(helper_job_id: str, background_tasks: BackgroundTasks):
    manifest = load_manifest(helper_job_id)

    if manifest.get("duplicate_revision_keys"):
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Cannot resume while duplicate revision_key values exist",
                "duplicate_revision_keys": manifest["duplicate_revision_keys"],
            },
        )

    manifest["status"] = "resume_scheduled"
    manifest["updated_at"] = utc_now()
    save_manifest(helper_job_id, manifest)

    background_tasks.add_task(run_helper_job, helper_job_id)

    return {
        "helper_job_id": helper_job_id,
        "status": "resume_scheduled",
        "manifest_path": str(manifest_path(helper_job_id)),
    }


@app.get("/api/v1/helper/jobs")
def list_helper_jobs():
    JOB_ROOT.mkdir(parents=True, exist_ok=True)

    items = []

    for path in sorted(JOB_ROOT.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            records = data.get("records") or {}

            items.append(
                {
                    "helper_job_id": data.get("helper_job_id") or path.parent.name,
                    "status": data.get("status"),
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "folder_path": data.get("folder_path"),
                    "total_files": len(records),
                    "status_counts": dict(Counter(r.get("status") for r in records.values())),
                    "manifest_path": str(path),
                }
            )
        except Exception:
            continue

    return {
        "count": len(items),
        "items": items,
    }


@app.post("/api/v1/helper/ingestion-jobs/{ingestion_job_id}/resume-indexing-from-chunks")
async def resume_indexing_from_chunks(ingestion_job_id: str):
    svc = IngestService()
    result = await svc.resume_indexing_from_chunks(ingestion_job_id)

    return {
        "ingestion_job_id": ingestion_job_id,
        "result": result,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": APP_TITLE,
        "version": "0.2.0",
        "time": utc_now(),
        "constants": {
            "customer_id": CUSTOMER_ID,
            "ingestion_api_base": INGESTION_API_BASE,
            "dry_run": DRY_RUN,
            "poll": POLL,
            "stop_on_failure": STOP_ON_FAILURE,
            "treat_4_part_code_as_dakheli": TREAT_4_PART_CODE_AS_DAKHELI,
            "poll_interval_seconds": POLL_INTERVAL_SECONDS,
            "positive_question_batch_size": POSITIVE_QUESTION_BATCH_SIZE,
        },
    }
