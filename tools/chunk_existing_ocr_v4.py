from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.chunking_v4 import HybridSemanticChunkerV4


async def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk existing OCR text with v4 parent-aware architecture.")
    parser.add_argument("--ocr-text-path", required=True)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    text = Path(args.ocr_text_path).read_text(encoding="utf-8")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chunker = HybridSemanticChunkerV4()
    result = await chunker.chunk_text(text=text, source_name=args.source_name, job_id=args.job_id)

    out = output_dir / "final_chunks.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "job_id": result.get("job_id"),
        "source_name": result.get("source_name"),
        "chunking_strategy": result.get("chunking_strategy"),
        "total_chunks": result.get("total_chunks"),
        "total_context_units": result.get("total_context_units"),
        "total_relations": result.get("total_relations"),
        "stats": result.get("stats"),
        "output_path": str(out),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
