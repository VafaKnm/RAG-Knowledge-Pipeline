from __future__ import annotations

from typing import Any

from app.core.config import settings
from app.services.chunking_v2 import HybridSemanticChunker
from app.services.chunking_v2.line_builder import normalize_for_compare as normalize_for_match
from app.services.chunking_v2.line_builder import normalize_text


class InternalChunker:
    """
    Compatibility wrapper for the document chunker.

    v3:
      legacy HybridSemanticChunker

    v4:
      atomic-outline parent-aware chunker
    """

    def __init__(self) -> None:
        self.architecture = self._get_architecture()

        if self.architecture == "v4":
            from app.services.chunking_v4 import HybridSemanticChunkerV4

            self.hybrid_chunker = HybridSemanticChunkerV4()
        else:
            self.hybrid_chunker = HybridSemanticChunker()

    def _get_architecture(self) -> str:
        value = str(
            getattr(settings, "hybrid_chunking_architecture", "v3") or "v3"
        ).strip().lower()

        if value in {"v4", "hybrid_v4", "atomic_outline_v4", "parent_aware_v4"}:
            return "v4"

        return "v3"

    async def chunk_text(
        self,
        *,
        text: str,
        source_name: str | None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        if not bool(getattr(settings, "hybrid_chunking_enabled", True)):
            pass

        return await self.hybrid_chunker.chunk_text(
            text=text,
            source_name=source_name,
            job_id=job_id,
        )
