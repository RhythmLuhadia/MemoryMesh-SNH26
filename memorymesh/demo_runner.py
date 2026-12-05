"""Shared, fixture-aware runner for the fixed synthetic D01-D11 storyline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .demo_data import DEMO_STORYLINE


def run_demo_storyline(
    engine,
    *,
    mode: str,
    fixed_now: str,
    metadata_path: str | Path,
    on_progress: Callable[[int, int, str], None] | None = None,
):
    """Run all fixed scenarios, using labelled fixtures only after cache/quota loss.

    The fixture path is restricted to the authored D01-D11 storyline. Ordinary
    user ingestion never calls this runner and never receives these fixtures.
    """
    fixture_ids: list[str] = []
    fixture_only_after_unavailable = False
    summary: list[dict] = []
    total = len(DEMO_STORYLINE)
    recorded_at = f"{fixed_now}T10:00:00+00:00"

    for index, item in enumerate(DEMO_STORYLINE, start=1):
        results = engine.ingest(
            item["text"], item["source_type"], recorded_at=recorded_at,
            fallback_facts=item.get("fallback_facts"),
            force_curated_fixture=fixture_only_after_unavailable,
        )
        if any(result.get("reason_code") == "EXTRACTION_FAILED" for result in results):
            raise RuntimeError(
                f"Demo scenario {item['id']} failed extraction. The staging demo was not published."
            )
        if any(result.get("extraction_mode") == "curated_demo_fixture" for result in results):
            fixture_ids.append(item["id"])
            fixture_only_after_unavailable = True
        summary.append({"id": item["id"], "results": results})
        if on_progress:
            on_progress(index, total, item["id"])

    metadata = {
        "run_mode": mode.lower(),
        "fixture_fallback_ids": fixture_ids,
        "fixture_fallback_note": (
            "The listed fixed synthetic demo statements used explicitly authored extraction fixtures "
            "after a Gemini quota error or replay cache miss. These are not represented as live LLM extractions."
            if fixture_ids else None
        ),
        "gemini_or_cache_statement_ids": [
            item["id"] for item in DEMO_STORYLINE if item["id"] not in fixture_ids
        ],
        "quota_or_cache_fallback_activated": bool(fixture_ids),
    }
    output = Path(metadata_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary, metadata
