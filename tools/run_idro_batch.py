from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def load_json(path: pathlib.Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        backup = path.with_suffix(path.suffix + f".broken.{int(time.time())}")
        path.rename(backup)
        return default


def save_json_atomic(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def safe_source_id(scope: str, rel_path: str) -> str:
    base = rel_path.replace(os.sep, "__")
    base = re.sub(r"[^A-Za-z0-9_\-.]+", "_", base)
    base = re.sub(r"_+", "_", base).strip("_")
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:12]
    return f"idro__{scope}__{base}__{digest}"[:180]


def discover_files(root: pathlib.Path) -> list[dict[str, str]]:
    out = []
    for scope in ("dakheli", "khareji"):
        scope_dir = root / scope
        if not scope_dir.exists():
            continue

        for path in sorted(scope_dir.rglob("*")):
            if not path.is_file():
                continue

            suffix = path.suffix.lower()
            if suffix not in {".doc", ".docx"}:
                continue

            rel_path = str(path.relative_to(root))
            out.append(
                {
                    "scope": scope,
                    "path": str(path),
                    "rel_path": rel_path,
                    "source_type": suffix.lstrip("."),
                    "source_id": safe_source_id(scope, rel_path),
                }
            )
    return out


def http_get_json(url: str, timeout: int = 0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    if timeout and timeout > 0:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def curl_post_file(
    *,
    api_base: str,
    file_path: str,
    customer_id: str,
    source_id: str,
    source_type: str,
    extra_payload: dict[str, Any],
    timeout_seconds: int,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/api/v1/data-pipeline/document-jobs"

    cmd = [
        "curl",
        "-sS",
        "-X",
        "POST",
        url,
        "-F",
        f"file=@{file_path}",
        "-F",
        f"customer_id={customer_id}",
        "-F",
        f"source_id={source_id}",
        "-F",
        f"source_type={source_type}",
        "-F",
        "extra_payload_json=" + json.dumps(extra_payload, ensure_ascii=False),
    ]

    if timeout_seconds and timeout_seconds > 0:
        cmd[2:2] = ["--max-time", str(timeout_seconds)]

    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if proc.returncode != 0:
        raise RuntimeError(f"curl failed rc={proc.returncode}: {proc.stderr.strip()}")

    try:
        data = json.loads(proc.stdout)
    except Exception as e:
        raise RuntimeError(f"invalid JSON response: {proc.stdout[:1000]}") from e

    if "job_id" not in data:
        raise RuntimeError(f"submit failed: {data}")

    return data


def is_successful_job(status: dict[str, Any]) -> tuple[bool, str]:
    if status.get("status") != "completed":
        return False, "status is not completed"

    stages = status.get("stages") or {}
    stats = status.get("stats") or {}

    if stages.get("qdrant_upsert") != "completed":
        return False, "qdrant_upsert is not completed"

    if int(stats.get("upserted_points") or 0) <= 0:
        return False, "upserted_points is zero"

    return True, "ok"


def process_record(
    *,
    record: dict[str, Any],
    api_base: str,
    customer_id: str,
    poll_interval: int,
    job_timeout: int,
    submit_timeout: int,
    dry_run: bool,
) -> dict[str, Any]:
    if record.get("status") not in {"pending", "undone"}:
        return record

    file_path = record["path"]

    if not pathlib.Path(file_path).exists():
        record.update(
            {
                "status": "undone",
                "last_error": "file_not_found",
                "updated_at": now(),
            }
        )
        return record

    job_id = record.get("job_id")

    if not job_id:
        if dry_run:
            record.update(
                {
                    "status": "dry_run",
                    "updated_at": now(),
                }
            )
            return record

        record["attempts"] = int(record.get("attempts") or 0) + 1
        record["submitted_at"] = now()
        record["status"] = "submitted"
        record["last_error"] = None

        extra_payload = {
            "idro_scope": record["scope"],
            "idro_original_rel_path": record["rel_path"],
            "idro_original_filename": pathlib.Path(file_path).name,
            "idro_batch_runner": "idro_batch_v1",
        }

        submit_response = curl_post_file(
            api_base=api_base,
            file_path=file_path,
            customer_id=customer_id,
            source_id=record["source_id"],
            source_type=record["source_type"],
            extra_payload=extra_payload,
            timeout_seconds=submit_timeout,
        )

        record["job_id"] = submit_response["job_id"]
        record["submit_response"] = submit_response
        record["updated_at"] = now()
        job_id = record["job_id"]

    deadline = None if job_timeout <= 0 else time.time() + job_timeout
    status_url = api_base.rstrip("/") + f"/api/v1/data-pipeline/jobs/{job_id}"

    while deadline is None or time.time() < deadline:
        try:
            status = http_get_json(status_url, timeout=0)
        except urllib.error.HTTPError as e:
            record.update(
                {
                    "status": "undone",
                    "last_error": f"http_error_status_check: {e.code}",
                    "updated_at": now(),
                }
            )
            return record
        except Exception as e:
            record.update(
                {
                    "status": "undone",
                    "last_error": f"status_check_error: {repr(e)}",
                    "updated_at": now(),
                }
            )
            return record

        record["last_job_status"] = status
        record["updated_at"] = now()

        if status.get("status") == "completed":
            ok, reason = is_successful_job(status)
            if ok:
                record["status"] = "done"
                record["done_at"] = now()
                record["last_error"] = None
            else:
                record["status"] = "undone"
                record["last_error"] = reason
            return record

        if status.get("status") == "failed":
            record["status"] = "undone"
            record["last_error"] = status.get("error") or "job_failed"
            return record

        record["status"] = "running"
        time.sleep(poll_interval)

    record["status"] = "undone"
    record["last_error"] = f"job_timeout_after_{job_timeout}_seconds"
    record["updated_at"] = now()
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/n8n/idro/idro_files/original_files")
    parser.add_argument("--manifest", default="/home/n8n/idro/idro_pipeline_manifest.json")
    parser.add_argument("--api-base", default="http://192.168.88.62:9074")
    parser.add_argument("--customer-id", default="idro")
    parser.add_argument("--poll-interval", type=int, default=10)
    parser.add_argument("--job-timeout", type=int, default=0)
    parser.add_argument("--submit-timeout", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = pathlib.Path(args.root)
    manifest_path = pathlib.Path(args.manifest)

    manifest = load_json(
        manifest_path,
        {
            "version": 1,
            "created_at": now(),
            "updated_at": now(),
            "api_base": args.api_base,
            "customer_id": args.customer_id,
            "records": {},
        },
    )

    records = manifest.setdefault("records", {})
    discovered = discover_files(root)

    for item in discovered:
        key = item["rel_path"]
        existing = records.get(key) or {}
        existing.update(
            {
                "scope": item["scope"],
                "path": item["path"],
                "rel_path": item["rel_path"],
                "source_type": item["source_type"],
                "source_id": item["source_id"],
            }
        )
        existing.setdefault("status", "pending")
        existing.setdefault("attempts", 0)
        records[key] = existing

    manifest["updated_at"] = now()
    manifest["total_discovered"] = len(discovered)
    save_json_atomic(manifest_path, manifest)

    candidates = [
        records[item["rel_path"]]
        for item in discovered
        if records[item["rel_path"]].get("status") in {"pending", "undone"}
    ]

    def _record_file_size(record: dict[str, Any]) -> int:
        try:
            return pathlib.Path(record["path"]).stat().st_size
        except Exception:
            return 10**18

    candidates.sort(key=lambda record: (_record_file_size(record), record.get("rel_path") or ""))

    if args.limit and args.limit > 0:
        candidates = candidates[: args.limit]

    print(f"discovered={len(discovered)} pending_or_undone={len(candidates)} manifest={manifest_path}", flush=True)

    for idx, record in enumerate(candidates, start=1):
        print(
            f"[{idx}/{len(candidates)}] {record['status']} {record['scope']} {record['rel_path']}",
            flush=True,
        )

        try:
            updated = process_record(
                record=record,
                api_base=args.api_base,
                customer_id=args.customer_id,
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
                submit_timeout=args.submit_timeout,
                dry_run=args.dry_run,
            )
            records[record["rel_path"]] = updated
        except Exception as e:
            record["status"] = "undone"
            record["last_error"] = repr(e)
            record["updated_at"] = now()
            records[record["rel_path"]] = record

        manifest["updated_at"] = now()
        manifest["done_count"] = sum(1 for r in records.values() if r.get("status") == "done")
        manifest["undone_count"] = sum(1 for r in records.values() if r.get("status") == "undone")
        manifest["running_count"] = sum(1 for r in records.values() if r.get("status") == "running")
        manifest["pending_count"] = sum(1 for r in records.values() if r.get("status") == "pending")
        manifest["dry_run_count"] = sum(1 for r in records.values() if r.get("status") == "dry_run")
        save_json_atomic(manifest_path, manifest)

        print(
            f" -> {records[record['rel_path']].get('status')} "
            f"job_id={records[record['rel_path']].get('job_id')} "
            f"error={records[record['rel_path']].get('last_error')}",
            flush=True,
        )

    print("summary:")
    print(f"done={manifest.get('done_count', 0)}")
    print(f"undone={manifest.get('undone_count', 0)}")
    print(f"running={manifest.get('running_count', 0)}")
    print(f"pending={manifest.get('pending_count', 0)}")
    print(f"dry_run={manifest.get('dry_run_count', 0)}")
    print(f"manifest={manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
