from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings


class ASRError(Exception):
    pass


class ASRClient:
    def __init__(self) -> None:
        self.base_url = settings.asr_service_base_url.rstrip("/")
        self.endpoint = settings.asr_process_endpoint
        if not self.endpoint.startswith("/"):
            self.endpoint = "/" + self.endpoint

        self.timeout = settings.asr_timeout_seconds

    async def transcribe_file(
        self,
        *,
        file_path: str | Path,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"ASR input file not found: {file_path}")

        final_filename = filename or file_path.name

        guessed_type, _ = mimetypes.guess_type(final_filename)
        final_content_type = content_type or guessed_type or "application/octet-stream"

        url = f"{self.base_url}{self.endpoint}"

        with file_path.open("rb") as f:
            files = {
                "file": (
                    final_filename,
                    f,
                    final_content_type,
                )
            }

            async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
                response = await client.post(
                    url,
                    files=files,
                    headers={"accept": "application/json"},
                )

        if response.status_code >= 400:
            raise ASRError(
                f"ASR service error: status={response.status_code}, body={response.text[:3000]}"
            )

        try:
            payload = response.json()
        except Exception as e:
            raise ASRError(
                f"ASR service returned non-JSON response: {response.text[:3000]}"
            ) from e

        asr_text = payload.get("asr_result")

        if not isinstance(asr_text, str) or not asr_text.strip():
            raise ASRError(
                f"ASR response does not contain non-empty asr_result. payload={payload}"
            )

        return payload
