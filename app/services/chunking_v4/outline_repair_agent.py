from __future__ import annotations

from typing import Any

from app.services.botengine_llm_client import BotEngineClient

from .outline_timeline_agent import OutlineTimelineAgentV4
from .outline_timeline_validator import OutlineTimelineValidator


class OutlineRepairAgentV4:
    """
    Repair policy for invalid parent timeline.

    First repair is deterministic and evidence-based. This is intentional:
    formal parent heading evidence is a hard contract, not a suggestion.
    """

    def __init__(self, client: BotEngineClient) -> None:
        self.client = client
        self.validator = OutlineTimelineValidator()
        self.timeline_agent = OutlineTimelineAgentV4(client)

    async def repair_if_needed(self, *, timeline: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
        validation = timeline.get("validation") or self.validator.validate(timeline=timeline, manifest=manifest)
        if validation.get("valid"):
            return timeline

        repaired = self.timeline_agent._fallback_from_formal_evidence(manifest)
        repaired["repair_mode"] = "deterministic_formal_evidence_rebuild"
        repaired["previous_validation"] = validation
        repaired["validation"] = self.validator.validate(timeline=repaired, manifest=manifest)
        return repaired
