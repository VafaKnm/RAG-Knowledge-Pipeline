from __future__ import annotations

import asyncio
from pathlib import Path

from pdf2image import convert_from_path
from pypdf import PdfReader, PdfWriter

from app.core.config import settings
from app.services.botengine_llm_client import BotEngineClient
from app.services.job_store import JobStore


OCR_PROMPT = """
You are a production-grade multilingual OCR engine specialized in Persian (Farsi), Arabic, and English documents.

Your only task:
Extract ALL readable text from the provided page image with maximum fidelity.

Critical fidelity rules:
1. Output ONLY the extracted text from the image.
2. Do NOT summarize.
3. Do NOT explain.
4. Do NOT translate.
5. Do NOT rewrite.
6. Do NOT correct grammar, spelling, punctuation, numbers, or wording.
7. Do NOT complete missing or cut-off text.
8. Do NOT infer hidden values.
9. Do NOT hallucinate headers, rows, labels, signatures, dates, or numbers.
10. Preserve Persian/Arabic RTL text correctly.
11. Preserve mixed Persian-English text correctly.
12. Preserve original reading order as accurately as possible.
13. Preserve paragraph breaks, line breaks, headings, bullets, numbering, and visible structure.
14. Preserve numbers, dates, IDs, phone numbers, URLs, emails, prices, percentages, units, and codes exactly.
15. Never wrap output in markdown code blocks.
16. If no readable text exists, return an empty response.

Table extraction rules:
1. If the page contains a table, preserve the table structure.
2. Prefer Markdown tables when the table has clear rows and columns.
3. Keep the original row order exactly.
4. Keep the original column order exactly as visually shown.
5. For Persian/Arabic RTL tables, preserve the right-to-left column order.
6. Do NOT merge separate columns into a sentence.
7. Do NOT drop empty cells. Keep empty cells as empty table cells when possible.
8. Preserve table headers exactly.
9. Preserve numeric values, dates, prices, percentages, units, and codes exactly.
10. Do NOT calculate, normalize, or complete missing values.
11. If a table is too complex for Markdown, write each row on a separate line using ` | ` between cells.

Form and document layout rules:
1. Preserve field labels and their values.
2. If a checkbox is visibly checked/unchecked, represent it as [x] or [ ].
3. Preserve stamps, signatures, and seals only as text if readable.
4. Do not describe visual elements unless they contain readable text.

The response must contain only raw extracted text from the image.
""".strip()


class InternalOCR:
    def __init__(self) -> None:
        self.client = BotEngineClient()
        self.jobs = JobStore()

    async def pdf_to_text(
        self,
        *,
        job_id: str,
        content: bytes,
        filename: str,
        pdf_path: str | None = None,
    ) -> dict:
        job_dir = self.jobs.get_job_dir(job_id)
        ocr_dir = job_dir / "ocr"
        images_dir = job_dir / "ocr" / "images"
        chunks_dir = job_dir / "ocr" / "pdf_chunks"

        ocr_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(parents=True, exist_ok=True)
        chunks_dir.mkdir(parents=True, exist_ok=True)

        original_pdf_path = Path(pdf_path) if pdf_path else ocr_dir / "input.pdf"

        if not original_pdf_path.exists():
            original_pdf_path.write_bytes(content)

        self.jobs.log(
            job_id,
            "ocr_started",
            "OCR started",
            metadata={
                "filename": filename,
                "pdf_path": str(original_pdf_path),
                "dpi": settings.pdf_ocr_dpi,
                "chunk_pages": settings.pdf_chunk_pages,
                "page_max_retries": settings.ocr_page_max_retries,
                "retry_backoff_seconds": settings.ocr_page_retry_backoff_seconds,
                "retry_backoff_multiplier": settings.ocr_page_retry_backoff_multiplier,
            },
        )

        total_pages, chunk_paths = self._split_pdf(
            pdf_path=original_pdf_path,
            output_dir=chunks_dir,
            chunk_size=settings.pdf_chunk_pages,
        )

        self.jobs.log(
            job_id,
            "ocr_pdf_split",
            "PDF split completed",
            metadata={
                "total_pages": total_pages,
                "total_pdf_chunks": len(chunk_paths),
            },
        )

        final_parts: list[str] = []
        absolute_page = 0

        for chunk_index, chunk_path in enumerate(chunk_paths, start=1):
            self.jobs.log(
                job_id,
                "ocr_render_chunk_started",
                "Rendering PDF chunk to images",
                metadata={
                    "chunk_index": chunk_index,
                    "chunk_path": str(chunk_path),
                },
            )

            pages = convert_from_path(
                pdf_path=str(chunk_path),
                dpi=settings.pdf_ocr_dpi,
                fmt="png",
            )

            self.jobs.log(
                job_id,
                "ocr_render_chunk_completed",
                "PDF chunk rendered to images in memory",
                metadata={
                    "chunk_index": chunk_index,
                    "rendered_pages": len(pages),
                },
            )

            for page in pages:
                absolute_page += 1

                page_image_dir = images_dir / f"chunk_{chunk_index:04d}"
                page_image_dir.mkdir(parents=True, exist_ok=True)

                image_path = page_image_dir / f"page_{absolute_page:04d}.png"
                page_text_path = ocr_dir / f"page_{absolute_page:04d}.txt"

                page.save(image_path, "PNG")

                if page_text_path.exists():
                    page_text = page_text_path.read_text(encoding="utf-8")

                    self.jobs.log(
                        job_id,
                        "ocr_page_skipped_existing",
                        "OCR page text already exists; skipping OCR model call",
                        metadata={
                            "page": absolute_page,
                            "image_path": str(image_path),
                            "page_text_path": str(page_text_path),
                            "chars": len(page_text),
                            "preview": page_text[:300],
                        },
                    )
                else:
                    page_text = await self._ocr_page_with_retry(
                        job_id=job_id,
                        page_number=absolute_page,
                        image_path=image_path,
                        page_text_path=page_text_path,
                    )

                final_parts.append(
                    f"\n\n===== PAGE {absolute_page:04d} START =====\n\n"
                    f"{page_text.strip()}"
                    f"\n\n===== PAGE {absolute_page:04d} END =====\n\n"
                )

        final_text = (
            f"===== DOCUMENT {filename} START =====\n"
            + "".join(final_parts).strip()
            + f"\n===== DOCUMENT {filename} END ====="
        )

        final_path = ocr_dir / "final_ocr.txt"
        final_path.write_text(final_text, encoding="utf-8")

        self.jobs.log(
            job_id,
            "ocr_completed",
            "OCR completed",
            metadata={
                "total_pages": total_pages,
                "ocr_text_chars": len(final_text),
                "final_text_path": str(final_path),
                "preview": final_text[:500],
            },
        )

        return {
            "ocr_job_id": job_id,
            "text": final_text,
            "total_pages": total_pages,
            "final_text_path": str(final_path),
        }

    async def _ocr_page_with_retry(
        self,
        *,
        job_id: str,
        page_number: int,
        image_path: Path,
        page_text_path: Path,
    ) -> str:
        max_retries = max(1, int(settings.ocr_page_max_retries))
        base_backoff = max(0, int(settings.ocr_page_retry_backoff_seconds))
        multiplier = max(1, int(settings.ocr_page_retry_backoff_multiplier))

        last_error: Exception | None = None

        for attempt in range(1, max_retries + 1):
            self.jobs.log(
                job_id,
                "ocr_page_started",
                "Sending page image to OCR model",
                metadata={
                    "page": page_number,
                    "attempt": attempt,
                    "max_retries": max_retries,
                    "image_path": str(image_path),
                },
            )

            try:
                page_text = await self.client.call_vision_ocr(
                    image_path=image_path,
                    prompt=OCR_PROMPT,
                )

                page_text_path.write_text(page_text, encoding="utf-8")

                self.jobs.log(
                    job_id,
                    "ocr_page_completed",
                    "OCR page completed",
                    metadata={
                        "page": page_number,
                        "attempt": attempt,
                        "chars": len(page_text),
                        "page_text_path": str(page_text_path),
                        "preview": page_text[:300],
                    },
                )

                return page_text

            except Exception as e:
                last_error = e

                self.jobs.log(
                    job_id,
                    "ocr_page_attempt_failed",
                    "OCR page attempt failed",
                    level="WARNING",
                    metadata={
                        "page": page_number,
                        "attempt": attempt,
                        "max_retries": max_retries,
                        "error": repr(e),
                    },
                )

                if attempt >= max_retries:
                    break

                sleep_seconds = base_backoff * (multiplier ** (attempt - 1))

                self.jobs.log(
                    job_id,
                    "ocr_page_retry_wait",
                    "Waiting before retrying OCR page",
                    level="WARNING",
                    metadata={
                        "page": page_number,
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "sleep_seconds": sleep_seconds,
                    },
                )

                if sleep_seconds > 0:
                    await asyncio.sleep(sleep_seconds)

        self.jobs.log(
            job_id,
            "ocr_page_failed",
            "OCR page failed after all retry attempts",
            level="ERROR",
            metadata={
                "page": page_number,
                "max_retries": max_retries,
                "error": repr(last_error),
                "image_path": str(image_path),
            },
        )

        raise RuntimeError(
            f"OCR failed for page={page_number} after {max_retries} attempts. "
            f"Last error: {repr(last_error)}"
        )

    def _split_pdf(self, *, pdf_path: Path, output_dir: Path, chunk_size: int) -> tuple[int, list[Path]]:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        chunk_paths: list[Path] = []

        chunk_index = 1

        for start in range(0, total_pages, chunk_size):
            end = min(start + chunk_size, total_pages)
            writer = PdfWriter()

            for page_index in range(start, end):
                writer.add_page(reader.pages[page_index])

            chunk_path = output_dir / f"chunk_{chunk_index:04d}_pages_{start + 1}_to_{end}.pdf"

            with open(chunk_path, "wb") as f:
                writer.write(f)

            chunk_paths.append(chunk_path)
            chunk_index += 1

        return total_pages, chunk_paths
