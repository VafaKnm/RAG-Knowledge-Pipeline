from __future__ import annotations

from typing import Any
import httpx

from app.core.config import settings


class EmbeddingClient:
    def __init__(self) -> None:
        base_url = settings.embedding_base_url.rstrip("/")
        endpoint = settings.embedding_endpoint

        if not endpoint.startswith("/"):
            endpoint = "/" + endpoint

        self.url = f"{base_url}{endpoint}"
        self.model = settings.embedding_model
        self.timeout = settings.embedding_timeout_seconds

    async def embed_one(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")

        vectors = await self.embed_batch([text])
        if not vectors:
            raise RuntimeError("Embedding API returned no vectors")

        return vectors[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        clean_texts = [t.strip() for t in texts if t and t.strip()]

        if not clean_texts:
            return []

        payload: dict[str, Any] = {
            "model": self.model,
            "input": clean_texts,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
                response = await client.post(self.url, json=payload)

            if response.status_code >= 400:
                raise RuntimeError(
                    f"Embedding HTTP error: status={response.status_code}, body={response.text[:1000]}"
                )

            resp_json = response.json()

            if "data" not in resp_json or not isinstance(resp_json["data"], list):
                raise RuntimeError(f"Invalid embedding response: missing data list. body={str(resp_json)[:1000]}")

            vectors: list[list[float]] = []

            for item in resp_json["data"]:
                if not isinstance(item, dict):
                    raise RuntimeError(f"Invalid embedding item: {item}")

                embedding = item.get("embedding")

                if embedding is None or not isinstance(embedding, list):
                    raise RuntimeError(f"Invalid embedding item, missing embedding: {item}")

                vectors.append([float(x) for x in embedding])

            if len(vectors) != len(clean_texts):
                raise RuntimeError(
                    f"Embedding count mismatch: input={len(clean_texts)}, output={len(vectors)}"
                )

            return vectors

        except httpx.ConnectError as e:
            raise RuntimeError(f"Cannot connect to embedding API: {self.url}") from e

        except httpx.TimeoutException as e:
            raise RuntimeError(f"Embedding request timed out: {self.url}") from e

        except httpx.HTTPError as e:
            raise RuntimeError(f"Embedding request failed: {e}") from e
