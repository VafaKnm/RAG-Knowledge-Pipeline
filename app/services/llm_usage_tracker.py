from __future__ import annotations

import inspect
import math
import time
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from app.core.config import settings


_current_llm_agent: ContextVar[str | None] = ContextVar(
    "current_llm_agent",
    default=None,
)


@contextmanager
def llm_call_agent(agent_name: str):
    token = _current_llm_agent.set(agent_name)
    try:
        yield
    finally:
        _current_llm_agent.reset(token)


class LLMUsageTracker:
    """
    Lightweight per-process LLM usage tracker.

    This is monitoring data, not chunk metadata.
    It should be attached to job-level stats, e.g. stats.llm_usage.
    """

    DEFAULT_MODEL = "Qwen3-Next-80B-A3B-Instruct"
    DEFAULT_INPUT_PRICE_PER_1M = 0.09
    DEFAULT_OUTPUT_PRICE_PER_1M = 1.10

    def __init__(self) -> None:
        self.reset()

    def reset(self, *, job_id: str | None = None) -> None:
        self.job_id = job_id
        self.started_at = time.time()
        self.records: list[dict[str, Any]] = []

    def infer_agent_name(self) -> str:
        explicit = _current_llm_agent.get()
        if explicit:
            return explicit

        for frame in inspect.stack()[2:12]:
            filename = str(frame.filename)

            if filename.endswith("llm_layout_parser.py"):
                return "layout_structure_agent"

            if filename.endswith("metadata_agent.py"):
                return "chunk_metadata_agent"

            if filename.endswith("section_tree_agent.py"):
                return "section_tree_agent"

            if filename.endswith("relation_judge_agent.py"):
                return "relation_judge_agent"

        return "unknown_text_llm"

    def estimate_tokens(self, text: str | None) -> int:
        """
        Cheap fallback token estimation.

        This is intentionally conservative and approximate.
        For Persian/English mixed OCR, char/4 is usually acceptable for monitoring.
        """
        text = text or ""
        if not text:
            return 0
        return max(1, math.ceil(len(text) / 4))

    def _usage_tokens(
        self,
        *,
        prompt: str,
        response: str,
        usage: dict[str, Any] | None,
    ) -> tuple[int, int, int, bool]:
        if usage:
            input_tokens = (
                usage.get("prompt_tokens")
                or usage.get("input_tokens")
                or usage.get("prompt")
                or 0
            )
            output_tokens = (
                usage.get("completion_tokens")
                or usage.get("output_tokens")
                or usage.get("completion")
                or 0
            )
            total_tokens = (
                usage.get("total_tokens")
                or usage.get("total")
                or (int(input_tokens or 0) + int(output_tokens or 0))
            )

            try:
                input_tokens = int(input_tokens or 0)
                output_tokens = int(output_tokens or 0)
                total_tokens = int(total_tokens or (input_tokens + output_tokens))
                if input_tokens > 0 or output_tokens > 0:
                    return input_tokens, output_tokens, total_tokens, False
            except Exception:
                pass

        input_tokens = self.estimate_tokens(prompt)
        output_tokens = self.estimate_tokens(response)
        return input_tokens, output_tokens, input_tokens + output_tokens, True

    def _pricing(self, model: str | None) -> tuple[float, float]:
        """
        Current project pricing:
          Qwen3-Next-80B-A3B-Instruct
          input  = $0.09 / 1M tokens
          output = $1.10 / 1M tokens
        """
        return (
            float(getattr(settings, "llm_pricing_input_per_1m", self.DEFAULT_INPUT_PRICE_PER_1M)),
            float(getattr(settings, "llm_pricing_output_per_1m", self.DEFAULT_OUTPUT_PRICE_PER_1M)),
        )

    def record_call(
        self,
        *,
        prompt: str,
        response: str,
        provider: str | None,
        model: str | None,
        agent_name: str | None = None,
        usage: dict[str, Any] | None = None,
        elapsed_seconds: float | None = None,
        success: bool = True,
        error: str | None = None,
    ) -> dict[str, Any]:
        agent = agent_name or self.infer_agent_name()
        model_name = model or self.DEFAULT_MODEL

        input_tokens, output_tokens, total_tokens, estimated = self._usage_tokens(
            prompt=prompt,
            response=response,
            usage=usage,
        )

        input_price, output_price = self._pricing(model_name)
        input_cost = (input_tokens / 1_000_000) * input_price
        output_cost = (output_tokens / 1_000_000) * output_price
        total_cost = input_cost + output_cost

        record = {
            "agent": agent,
            "provider": provider,
            "model": model_name,
            "success": bool(success),
            "estimated_tokens": bool(estimated),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "input_cost_usd": round(input_cost, 8),
            "output_cost_usd": round(output_cost, 8),
            "total_cost_usd": round(total_cost, 8),
            "elapsed_seconds": round(float(elapsed_seconds or 0.0), 4),
        }

        if error:
            record["error"] = str(error)[:500]

        self.records.append(record)
        return record

    def summary(self) -> dict[str, Any]:
        by_agent: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "success_calls": 0,
                "failed_calls": 0,
                "estimated_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_cost_usd": 0.0,
                "output_cost_usd": 0.0,
                "total_cost_usd": 0.0,
                "elapsed_seconds": 0.0,
            }
        )

        total = {
            "calls": 0,
            "success_calls": 0,
            "failed_calls": 0,
            "estimated_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "input_cost_usd": 0.0,
            "output_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "elapsed_seconds": 0.0,
        }

        for r in self.records:
            agent = r.get("agent") or "unknown_text_llm"
            bucket = by_agent[agent]

            for target in (bucket, total):
                target["calls"] += 1
                target["success_calls"] += 1 if r.get("success") else 0
                target["failed_calls"] += 0 if r.get("success") else 1
                target["estimated_calls"] += 1 if r.get("estimated_tokens") else 0
                target["input_tokens"] += int(r.get("input_tokens") or 0)
                target["output_tokens"] += int(r.get("output_tokens") or 0)
                target["total_tokens"] += int(r.get("total_tokens") or 0)
                target["input_cost_usd"] += float(r.get("input_cost_usd") or 0.0)
                target["output_cost_usd"] += float(r.get("output_cost_usd") or 0.0)
                target["total_cost_usd"] += float(r.get("total_cost_usd") or 0.0)
                target["elapsed_seconds"] += float(r.get("elapsed_seconds") or 0.0)

        def rounded(x: dict[str, Any]) -> dict[str, Any]:
            y = dict(x)
            y["input_cost_usd"] = round(float(y["input_cost_usd"]), 8)
            y["output_cost_usd"] = round(float(y["output_cost_usd"]), 8)
            y["total_cost_usd"] = round(float(y["total_cost_usd"]), 8)
            y["elapsed_seconds"] = round(float(y["elapsed_seconds"]), 4)
            return y

        return {
            "job_id": self.job_id,
            "model_pricing": {
                "model": self.DEFAULT_MODEL,
                "input_usd_per_1m_tokens": self.DEFAULT_INPUT_PRICE_PER_1M,
                "output_usd_per_1m_tokens": self.DEFAULT_OUTPUT_PRICE_PER_1M,
                "currency": "USD",
            },
            "total": rounded(total),
            "by_agent": {
                agent: rounded(values)
                for agent, values in sorted(by_agent.items())
            },
            "records": self.records,
        }


llm_usage_tracker = LLMUsageTracker()
