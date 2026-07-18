from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------
# Make project imports work when running directly:
# python tools/export_docx_ocr_chunks.py ...
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from app.services.document_converter import DocumentConverter  # noqa: E402
from app.services.internal_ocr import InternalOCR  # noqa: E402
from app.services.internal_chunker import InternalChunker  # noqa: E402
from app.services.job_store import JobStore  # noqa: E402


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_dir_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"[\\/:\*\?\"<>\|]+", "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name or "unnamed_docx"


def write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_json_if_exists(path: Path) -> Any | None:
    if not path.exists():
        return None

    return json.loads(path.read_text(encoding="utf-8"))


def find_docx_files(input_dir: Path, recursive: bool) -> list[Path]:
    pattern = "**/*.docx" if recursive else "*.docx"

    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file()
        and path.suffix.lower() == ".docx"
        and not path.name.startswith("~$")
    )


def prepare_file_output_dir(
    *,
    base_output_dir: Path,
    docx_path: Path,
    overwrite: bool,
) -> Path:
    file_output_dir = base_output_dir / safe_dir_name(docx_path.stem)

    if file_output_dir.exists() and overwrite:
        shutil.rmtree(file_output_dir)

    file_output_dir.mkdir(parents=True, exist_ok=True)
    return file_output_dir


def remove_dir_if_exists(path: Path | None) -> None:
    if path and path.exists() and path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def get_conversion_job_dir(conversion_job_id: str | None) -> Path | None:
    if not conversion_job_id:
        return None

    return Path("storage/jobs") / f"convert_{conversion_job_id}"


def normalize_chunk_for_export(
    *,
    chunk: dict[str, Any],
    source_path: Path,
    source_name: str,
    job_id: str,
) -> dict[str, Any]:
    """
    Keep the chunk structure returned by InternalChunker.
    Add export-friendly fields.
    Do not call embedding.
    Do not call Qdrant.
    """
    exported = dict(chunk)

    text = exported.get("text") or ""

    # content is an alias for downstream datasets/tools that expect this name.
    exported["content"] = text

    exported["source_name"] = source_name
    exported["source_path"] = str(source_path)
    exported["offline_job_id"] = job_id

    # references is deterministic and source-based, not LLM-based.
    exported["references"] = [source_name] if source_name else []

    # Make sure new metadata fields always exist even if fallback happens.
    exported.setdefault("positive_questions", [])
    exported.setdefault("negative_questions", [])
    exported.setdefault("topics", [])
    exported.setdefault("entities", [])
    exported.setdefault("references", [source_name] if source_name else [])

    return exported


def copy_if_exists(src: Path | None, dst: Path) -> None:
    if not src:
        return

    if src.exists() and src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def copy_tree_if_exists(src: Path | None, dst: Path) -> None:
    if not src:
        return

    if src.exists() and src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


# ---------------------------------------------------------
# Main per-file pipeline
# ---------------------------------------------------------

async def process_one_docx(
    *,
    docx_path: Path,
    output_dir: Path,
    overwrite: bool,
    keep_service_artifacts: bool,
    copy_ocr_artifacts: bool,
    copy_converted_pdf: bool,
) -> dict[str, Any]:
    source_name = docx_path.name
    job_id = f"offline_docx_export_{uuid.uuid4()}"

    file_output_dir = prepare_file_output_dir(
        base_output_dir=output_dir,
        docx_path=docx_path,
        overwrite=overwrite,
    )

    chunks_output_dir = file_output_dir / "chunks"
    ocr_output_dir = file_output_dir / "ocr"
    converted_output_dir = file_output_dir / "converted"

    chunks_output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "source_name": source_name,
        "source_path": str(docx_path),
        "output_dir": str(file_output_dir),
        "job_id": job_id,
        "status": "started",
        "created_at": now_iso(),
        "pipeline": "DocumentConverter.to_pdf -> InternalOCR.pdf_to_text -> InternalChunker.chunk_text -> JSON export",
        "total_chunks": 0,
        "chunk_files": [],
        "conversion": None,
        "ocr": None,
        "chunking": None,
        "error": None,
    }

    conversion_job_dir: Path | None = None
    service_job_dir: Path | None = None

    try:
        content = docx_path.read_bytes()

        converter = DocumentConverter()
        conversion_result = converter.to_pdf(
            content=content,
            filename=source_name,
            source_type="docx",
        )

        conversion_job_id = conversion_result.get("conversion_job_id")
        conversion_job_dir = get_conversion_job_dir(conversion_job_id)

        manifest["conversion"] = {
            "conversion_job_id": conversion_job_id,
            "converted": conversion_result.get("converted"),
            "input_path": conversion_result.get("input_path"),
            "pdf_filename": conversion_result.get("pdf_filename"),
            "pdf_path": conversion_result.get("pdf_path"),
        }

        pdf_content = conversion_result["pdf_content"]
        pdf_filename = conversion_result["pdf_filename"]
        pdf_path = conversion_result.get("pdf_path")

        if copy_converted_pdf:
            copy_if_exists(
                Path(pdf_path) if pdf_path else None,
                converted_output_dir / str(pdf_filename),
            )

        ocr = InternalOCR()
        ocr_result = await ocr.pdf_to_text(
            job_id=job_id,
            content=pdf_content,
            filename=source_name,
            pdf_path=pdf_path,
        )

        service_job_dir = JobStore().get_job_dir(job_id)

        manifest["ocr"] = {
            "ocr_job_id": ocr_result.get("ocr_job_id"),
            "total_pages": ocr_result.get("total_pages"),
            "final_text_path": ocr_result.get("final_text_path"),
            "text_chars": len(ocr_result.get("text") or ""),
        }

        ocr_text = ocr_result.get("text") or ""

        if not ocr_text.strip():
            raise RuntimeError("OCR returned empty text")

        # Copy OCR text/artifacts to the user-facing output folder before optional cleanup.
        if copy_ocr_artifacts:
            final_ocr_path = Path(ocr_result.get("final_text_path") or "")
            copy_if_exists(final_ocr_path, ocr_output_dir / "final_ocr.txt")

            service_ocr_dir = service_job_dir / "ocr" if service_job_dir else None
            if service_ocr_dir and service_ocr_dir.exists():
                # Copy only useful text/json/pdf split artifacts, not necessarily all rendered images.
                ocr_output_dir.mkdir(parents=True, exist_ok=True)

                for item in service_ocr_dir.glob("*.txt"):
                    copy_if_exists(item, ocr_output_dir / item.name)

                for item in service_ocr_dir.glob("*.json"):
                    copy_if_exists(item, ocr_output_dir / item.name)

                pdf_chunks_dir = service_ocr_dir / "pdf_chunks"
                copy_tree_if_exists(pdf_chunks_dir, ocr_output_dir / "pdf_chunks")

        chunker = InternalChunker()
        chunk_result = await chunker.chunk_text(
            text=ocr_text,
            source_name=source_name,
            job_id=job_id,
        )

        chunks = chunk_result.get("chunks") or []

        if not chunks:
            raise RuntimeError("InternalChunker returned no chunks")

        for index, chunk in enumerate(chunks, start=1):
            exported_chunk = normalize_chunk_for_export(
                chunk=chunk,
                source_path=docx_path,
                source_name=source_name,
                job_id=job_id,
            )

            chunk_path = chunks_output_dir / f"chunk_{index:05d}.json"
            write_json(chunk_path, exported_chunk)

            manifest["chunk_files"].append(str(chunk_path.relative_to(file_output_dir)))

        final_chunks_path = file_output_dir / "final_chunks.json"
        write_json(final_chunks_path, chunk_result)

        manifest["chunking"] = {
            "chunking_strategy": chunk_result.get("chunking_strategy"),
            "total_chunks": len(chunks),
            "final_chunks_path": str(final_chunks_path),
        }

        manifest["status"] = "completed"
        manifest["total_chunks"] = len(chunks)
        manifest["completed_at"] = now_iso()

    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        manifest["failed_at"] = now_iso()

    finally:
        write_json(file_output_dir / "_manifest.json", manifest)

        if not keep_service_artifacts:
            remove_dir_if_exists(service_job_dir)
            remove_dir_if_exists(conversion_job_dir)

    return manifest


# ---------------------------------------------------------
# Batch runner
# ---------------------------------------------------------

async def async_main(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist or is not a directory: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    docx_files = find_docx_files(input_dir, recursive=args.recursive)

    if not docx_files:
        print(f"No .docx files found in: {input_dir}")
        return 0

    print(f"Input dir: {input_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Found DOCX files: {len(docx_files)}")
    print("-" * 80)

    manifests: list[dict[str, Any]] = []

    for index, docx_path in enumerate(docx_files, start=1):
        print(f"[{index}/{len(docx_files)}] Processing: {docx_path.name}")

        manifest = await process_one_docx(
            docx_path=docx_path,
            output_dir=output_dir,
            overwrite=args.overwrite,
            keep_service_artifacts=args.keep_service_artifacts,
            copy_ocr_artifacts=not args.no_copy_ocr_artifacts,
            copy_converted_pdf=not args.no_copy_converted_pdf,
        )

        manifests.append(manifest)

        if manifest["status"] == "completed":
            print(f"  OK: {manifest['total_chunks']} chunks -> {manifest['output_dir']}")
        else:
            print(f"  FAILED: {manifest['error']}")

    batch_manifest = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "created_at": now_iso(),
        "pipeline": "docx_to_pdf_to_ocr_to_chunk_json_export",
        "total_files": len(manifests),
        "completed": sum(1 for item in manifests if item["status"] == "completed"),
        "failed": sum(1 for item in manifests if item["status"] == "failed"),
        "files": manifests,
    }

    write_json(output_dir / "_batch_manifest.json", batch_manifest)

    print("-" * 80)
    print(f"Completed: {batch_manifest['completed']}")
    print(f"Failed: {batch_manifest['failed']}")
    print(f"Batch manifest: {output_dir / '_batch_manifest.json'}")

    return 0 if batch_manifest["failed"] == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export per-chunk JSON files from DOCX files using the existing service pipeline. "
            "This tool uses DocumentConverter + InternalOCR + InternalChunker, but does not "
            "generate embeddings and does not write to Qdrant."
        )
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        help="Folder containing .docx files.",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Folder where output folders and chunk JSON files will be saved.",
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Find .docx files recursively.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing per-file output folders.",
    )

    parser.add_argument(
        "--keep-service-artifacts",
        action="store_true",
        help=(
            "Keep temporary service artifacts under storage/jobs/<job_id> and "
            "storage/jobs/convert_<id>. By default they are deleted after export."
        ),
    )

    parser.add_argument(
        "--no-copy-ocr-artifacts",
        action="store_true",
        help="Do not copy OCR text/pdf-chunk artifacts to the output folder.",
    )

    parser.add_argument(
        "--no-copy-converted-pdf",
        action="store_true",
        help="Do not copy the converted PDF to the output folder.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise SystemExit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
