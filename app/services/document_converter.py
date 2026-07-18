from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path


class DocumentConversionError(Exception):
    pass


class DocumentConverter:
    def __init__(self) -> None:
        self.jobs_root = Path("storage/jobs")
        self.jobs_root.mkdir(parents=True, exist_ok=True)

    def to_pdf(
        self,
        *,
        content: bytes,
        filename: str,
        source_type: str,
    ) -> dict:
        source_type = source_type.lower().strip()
        job_id = str(uuid.uuid4())

        job_dir = self.jobs_root / f"convert_{job_id}"
        input_dir = job_dir / "input"
        output_dir = job_dir / "output"

        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        safe_name = self._safe_filename(filename)
        input_path = input_dir / safe_name
        input_path.write_bytes(content)

        if source_type == "pdf":
            return {
                "conversion_job_id": job_id,
                "pdf_content": content,
                "pdf_filename": filename,
                "input_path": str(input_path),
                "pdf_path": str(input_path),
                "converted": False,
            }

        if source_type not in {"txt", "doc", "docx"}:
            raise DocumentConversionError(
                f"Unsupported source_type for PDF conversion: {source_type}"
            )

        self._convert_with_libreoffice(
            input_path=input_path,
            output_dir=output_dir,
        )

        pdf_files = list(output_dir.glob("*.pdf"))

        if not pdf_files:
            raise DocumentConversionError(
                f"LibreOffice did not generate PDF for file={input_path}"
            )

        pdf_path = pdf_files[0]
        pdf_content = pdf_path.read_bytes()

        return {
            "conversion_job_id": job_id,
            "pdf_content": pdf_content,
            "pdf_filename": pdf_path.name,
            "input_path": str(input_path),
            "pdf_path": str(pdf_path),
            "converted": True,
        }

    def _convert_with_libreoffice(self, *, input_path: Path, output_dir: Path) -> None:
        libreoffice = shutil.which("libreoffice") or shutil.which("soffice")

        if not libreoffice:
            raise DocumentConversionError(
                "libreoffice/soffice not found. Install it with: sudo apt install -y libreoffice"
            )

        cmd = [
            libreoffice,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(output_dir),
            str(input_path),
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=180,
        )

        if result.returncode != 0:
            raise DocumentConversionError(
                "LibreOffice conversion failed.\n"
                f"cmd={' '.join(cmd)}\n"
                f"stdout={result.stdout[:2000]}\n"
                f"stderr={result.stderr[:2000]}"
            )

    def _safe_filename(self, filename: str) -> str:
        filename = filename.strip() or "document"
        filename = filename.replace("/", "_").replace("\\", "_")
        return filename
