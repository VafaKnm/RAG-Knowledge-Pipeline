from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.source_identity import build_revision_key
from app.core.config import settings


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def scroll_sources(*, qdrant_url: str, collection: str, customer_id: str) -> dict[str, Counter]:
    next_offset = None
    sources: dict[str, Counter] = {}

    while True:
        payload = {
            "limit": 1000,
            "with_payload": True,
            "with_vector": False,
            "filter": {
                "must": [
                    {"key": "customer_id", "match": {"value": customer_id}},
                ]
            },
        }

        if next_offset is not None:
            payload["offset"] = next_offset

        resp = post_json(f"{qdrant_url}/collections/{collection}/points/scroll", payload)
        result = resp.get("result") or {}
        points = result.get("points") or []

        for p in points:
            pl = p.get("payload") or {}
            source_name = pl.get("source_name")
            if not source_name:
                continue

            sources.setdefault(str(source_name), Counter())
            sources[str(source_name)][str(pl.get("revision_key"))] += 1

        next_offset = result.get("next_page_offset")
        if next_offset is None:
            break

    return sources


def set_revision_key(*, qdrant_url: str, collection: str, customer_id: str, source_name: str, revision_key: str) -> dict:
    payload = {
        "payload": {
            "revision_key": revision_key,
        },
        "filter": {
            "must": [
                {"key": "customer_id", "match": {"value": customer_id}},
                {"key": "source_name", "match": {"value": source_name}},
            ]
        },
    }

    return post_json(f"{qdrant_url}/collections/{collection}/points/payload?wait=true", payload)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--customer-id", required=True)
    ap.add_argument("--qdrant-url", default=settings.qdrant_url)
    ap.add_argument("--collection", default=settings.qdrant_collection)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    qdrant_url = args.qdrant_url.rstrip("/")
    sources = scroll_sources(
        qdrant_url=qdrant_url,
        collection=args.collection,
        customer_id=args.customer_id,
    )

    print("collection:", args.collection)
    print("customer_id:", args.customer_id)
    print("unique source_names:", len(sources))
    print("apply:", args.apply)
    print()

    changed = 0

    for source_name in sorted(sources):
        revision_key = build_revision_key(source_name)
        current = sources[source_name]

        needs_update = not (
            len(current) == 1
            and str(revision_key) in current
        )

        print(
            source_name,
            "| revision_key:",
            revision_key,
            "| current:",
            dict(current),
            "| update:",
            needs_update,
        )

        if revision_key and needs_update:
            changed += 1
            if args.apply:
                set_revision_key(
                    qdrant_url=qdrant_url,
                    collection=args.collection,
                    customer_id=args.customer_id,
                    source_name=source_name,
                    revision_key=revision_key,
                )

    print()
    print("sources needing update:", changed)

    if not args.apply:
        print("dry-run only. Re-run with --apply to write revision_key payloads.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
