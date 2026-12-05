"""Command-line runner for smoke tests and deterministic demo replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import CACHE_PATH, DB_PATH, load_settings
from .database import connect, init_db
from .demo_data import DEMO_STORYLINE
from .engine import MemoryMeshEngine
from .evaluation import score_answers
from .llm import LLMClient


def _client(mode: str):
    settings = load_settings()
    return LLMClient(settings.api_key, settings.model, mode, CACHE_PATH, DB_PATH)


def _reset_db():
    if DB_PATH.exists():
        DB_PATH.unlink()
    for suffix in ("-wal", "-shm"):
        extra = Path(str(DB_PATH) + suffix)
        if extra.exists():
            extra.unlink()
    init_db(DB_PATH)


def _run_storyline(mode: str, reset: bool = True):
    if reset:
        _reset_db()
    llm = _client(mode)
    engine = MemoryMeshEngine(DB_PATH, llm, fixed_now="2026-12-06")
    fixture_fallback_ids = []
    fixture_only_after_unavailable = False
    for item in DEMO_STORYLINE:
        results = engine.ingest(
            item["text"], item["source_type"],
            recorded_at="2026-12-06T10:00:00+00:00",
            fallback_facts=item.get("fallback_facts"),
            # Once a fixed demo statement has proved that the API/cache is
            # unavailable, use the remaining explicitly authored fixtures. This
            # avoids repeatedly hitting a known-exhausted free-tier quota.
            force_curated_fixture=fixture_only_after_unavailable,
        )
        if any(result.get("extraction_mode") == "curated_demo_fixture" for result in results):
            fixture_fallback_ids.append(item["id"])
            fixture_only_after_unavailable = True
            print(item["id"], "[CURATED SYNTHETIC FIXTURE: model extraction unavailable]",
                  json.dumps(results, ensure_ascii=False))
        else:
            print(item["id"], json.dumps(results, ensure_ascii=False))
    questions = [
        "What Python version does Server A run in production now?",
        "What Python version did Server A run in production in February 2026?",
        "What Python version does Server A run in staging?",
        "What Python version does Server B run?",
        "Where is Server A located?",
        "How much disk space does Server A have?",
        "What Python version did Server A run in production in 2025?",
        "Which memories need review?",
        "What Python version did Server A run in production in 2024?",
    ]
    for question in questions:
        print("Q:", question)
        # The benchmark parser is deterministic and uses the predicates in SQLite;
        # this avoids spending rate-limited Gemini calls on the fixed demo questions.
        print("A:", engine.ask(question, use_llm=False).model_dump_json())
    metadata = {
        "run_mode": mode,
        "fixture_fallback_ids": fixture_fallback_ids,
        "fixture_fallback_note": (
            "The listed fixed synthetic demo statements used explicitly authored extraction fixtures "
            "after a Gemini quota error or replay cache miss. These are not represented as live LLM extractions."
            if fixture_fallback_ids else None
        ),
        "gemini_or_cache_statement_ids": [
            item["id"] for item in DEMO_STORYLINE if item["id"] not in fixture_fallback_ids
        ],
        "quota_or_cache_fallback_activated": bool(fixture_fallback_ids),
    }
    metadata_path = Path("data/demo_run_metadata.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("DEMO METADATA:", json.dumps(metadata, ensure_ascii=False))
    return engine


def main():
    parser = argparse.ArgumentParser(prog="memorymesh")
    parser.add_argument("command", choices=["smoke", "record-demo", "demo", "eval", "init"])
    args = parser.parse_args()
    if args.command == "init":
        init_db(DB_PATH)
        print(f"Initialized database at {DB_PATH}")
        return
    if args.command == "smoke":
        init_db(DB_PATH)
        settings = load_settings()
        client = LLMClient(settings.api_key, settings.model, "live", CACHE_PATH, DB_PATH)
        response = client.generate_json(
            "smoke", "Return a brief health check as JSON.", "Return {\"status\": \"ok\"}.",
            {"type": "OBJECT", "properties": {"status": {"type": "STRING"}}, "required": ["status"]},
        )
        print(json.dumps(response))
        return
    if args.command == "eval":
        # Preserve the llm_calls telemetry produced by record-demo. If no DB exists,
        # reconstruct the demo from the replay cache without making network calls.
        if DB_PATH.exists():
            engine = MemoryMeshEngine(DB_PATH, _client("replay"), fixed_now="2026-12-06")
        else:
            engine = _run_storyline("replay", reset=True)
        results = score_answers(engine)
        out = Path("data/eval_results.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Evaluation written to {out}")
        print(json.dumps({k: v for k, v in results.items() if k not in {"details", "demo_decision_details"}}, indent=2))
        return
    mode = "live" if args.command == "record-demo" else "replay"
    _run_storyline(mode, reset=True)


if __name__ == "__main__":
    main()
