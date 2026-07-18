from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings


class BotEngineError(Exception):
    pass


class BotEngineClient:
    def __init__(self) -> None:
        self.botengine_base_url = settings.botengine_base_url.rstrip("/")
        self.botengine_api_key = settings.botengine_api_key
        self.botengine_timeout = settings.botengine_timeout_seconds
        self.text_provider = self._normalize_provider(settings.text_llm_provider)
        self.ocr_provider = self._normalize_provider(settings.ocr_provider)

    def _normalize_provider(self, provider: str | None) -> str:
        value = (provider or "botengine").strip().lower()
        if value not in {"botengine", "local"}:
            raise ValueError(f"Unsupported LLM provider: {provider}. Supported providers: botengine, local")
        return value

    def _clean_optional(self, value: str | None) -> str | None:
        if value is None:
            return None
        value = str(value).strip()
        return value or None

    def _chat_completions_url(self, base_url: str) -> str:
        base = (base_url or "").rstrip("/")
        if not base:
            raise ValueError("LLM base_url is empty")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _headers(self, api_key: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key and str(api_key).strip():
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _botengine_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.botengine_api_key}",
            "Content-Type": "application/json",
        }

    async def call_text_llm(
        self,
        prompt: str,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> str:
        selected_provider = self._normalize_provider(provider or self.text_provider)
        selected_model = self._clean_optional(model)

        if selected_provider == "local":
            return await self._call_local_text_llm(prompt, model=selected_model)

        return await self._call_botengine_text_llm(prompt, model=selected_model)

    async def call_vision_ocr(self, image_path: Path, prompt: str) -> str:
        if self.ocr_provider == "local":
            return await self._call_local_vision_ocr(image_path=image_path, prompt=prompt)
        return await self._call_botengine_vision_ocr(image_path=image_path, prompt=prompt)

    async def _call_botengine_text_llm(self, prompt: str, *, model: str | None = None) -> str:
        url = f"{self.botengine_base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": model or settings.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "none",
            "reasoning": {"enabled": False},
        }

        async with httpx.AsyncClient(
            timeout=self.botengine_timeout,
            headers=self._botengine_headers(),
            trust_env=True,
        ) as client:
            response = await client.post(url, json=body)

        if response.status_code >= 400:
            raise BotEngineError(
                f"BotEngine text LLM error: model={body.get('model')}, "
                f"status={response.status_code}, body={response.text[:3000]}"
            )

        payload = response.json()
        return self._extract_chat_text(payload).strip()

    async def _call_botengine_vision_ocr(self, image_path: Path, prompt: str) -> str:
        url = f"{self.botengine_base_url}/chat/completions"
        image_base64 = self._image_to_base64(image_path)
        image_data_url = f"data:image/png;base64,{image_base64}"

        body: dict[str, Any] = {
            "model": settings.ocr_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
            "reasoning_effort": "none",
            "reasoning": {"enabled": False},
        }

        async with httpx.AsyncClient(
            timeout=self.botengine_timeout,
            headers=self._botengine_headers(),
            trust_env=True,
        ) as client:
            response = await client.post(url, json=body)

        if response.status_code >= 400:
            raise BotEngineError(
                f"BotEngine vision OCR error: status={response.status_code}, body={response.text[:3000]}"
            )

        payload = response.json()
        return self._extract_chat_text(payload).strip()

    async def _call_local_text_llm(self, prompt: str, *, model: str | None = None) -> str:
        url = self._chat_completions_url(settings.local_llm_base_url)
        body: dict[str, Any] = {
            "model": model or settings.local_llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }

        async with httpx.AsyncClient(
            timeout=settings.local_llm_timeout_seconds,
            headers=self._headers(settings.local_llm_api_key),
            trust_env=True,
        ) as client:
            response = await client.post(url, json=body)

        if response.status_code >= 400:
            raise BotEngineError(
                f"Local text LLM error: url={url}, model={body.get('model')}, "
                f"status={response.status_code}, body={response.text[:3000]}"
            )

        payload = response.json()
        return self._extract_chat_text(payload).strip()

    async def _call_local_vision_ocr(self, *, image_path: Path, prompt: str) -> str:
        url = self._chat_completions_url(settings.local_ocr_base_url)
        image_base64 = self._image_to_base64(image_path)
        image_data_url = f"data:image/png;base64,{image_base64}"

        body: dict[str, Any] = {
            "model": settings.local_ocr_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
            "temperature": 0,
        }

        async with httpx.AsyncClient(
            timeout=settings.local_ocr_timeout_seconds,
            headers=self._headers(settings.local_ocr_api_key),
            trust_env=True,
        ) as client:
            response = await client.post(url, json=body)

        if response.status_code >= 400:
            raise BotEngineError(
                f"Local vision OCR error: url={url}, status={response.status_code}, body={response.text[:3000]}"
            )

        payload = response.json()
        return self._extract_chat_text(payload).strip()

    def parse_json_from_text(self, text: str) -> dict[str, Any]:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                raise BotEngineError(f"No JSON object found. preview={cleaned[:2000]}")
            data = json.loads(match.group(0))

        if isinstance(data, list):
            data = {"chunks": data}

        if not isinstance(data, dict):
            raise BotEngineError("Parsed JSON root is not object")

        return data

    def _extract_chat_text(self, payload: dict[str, Any]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""

        message = choices[0].get("message", {})
        content = message.get("content")

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    if isinstance(item.get("text"), str):
                        parts.append(item["text"])
                    elif isinstance(item.get("value"), str):
                        parts.append(item["value"])
            return "\n".join(parts)

        reasoning_content = message.get("reasoning_content")
        if isinstance(reasoning_content, str):
            return reasoning_content

        if isinstance(message.get("content_text"), str):
            return message["content_text"]

        return ""

    def _image_to_base64(self, image_path: Path) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")


# ---------------------------------------------------------------------
# v3 step2.1 - LLM usage tracking wrapper
# ---------------------------------------------------------------------
try:
    import time as _llm_usage_time

    from app.core.config import settings as _llm_usage_settings
    from app.services.llm_usage_tracker import llm_usage_tracker as _llm_usage_tracker

    if not getattr(BotEngineClient, "_llm_usage_tracking_wrapped", False):
        _original_call_text_llm = BotEngineClient.call_text_llm

        async def _call_text_llm_with_usage_tracking(
            self,
            prompt: str,
            *,
            provider: str | None = None,
            model: str | None = None,
        ) -> str:
            active_provider = provider or getattr(_llm_usage_settings, "text_llm_provider", None)

            if active_provider == "local":
                active_model = model or getattr(_llm_usage_settings, "local_llm_model", None)
            else:
                active_model = model or getattr(_llm_usage_settings, "llm_model", None)

            started = _llm_usage_time.perf_counter()

            try:
                response = await _original_call_text_llm(
                    self,
                    prompt,
                    provider=provider,
                    model=model,
                )
                elapsed = _llm_usage_time.perf_counter() - started

                _llm_usage_tracker.record_call(
                    prompt=prompt,
                    response=response,
                    provider=active_provider,
                    model=active_model,
                    elapsed_seconds=elapsed,
                    success=True,
                )

                return response

            except Exception as exc:
                elapsed = _llm_usage_time.perf_counter() - started

                _llm_usage_tracker.record_call(
                    prompt=prompt,
                    response="",
                    provider=active_provider,
                    model=active_model,
                    elapsed_seconds=elapsed,
                    success=False,
                    error=str(exc),
                )

                raise

        BotEngineClient.call_text_llm = _call_text_llm_with_usage_tracking
        BotEngineClient._llm_usage_tracking_wrapped = True

except Exception:
    # Usage tracking must never break the ingestion pipeline.
    pass
