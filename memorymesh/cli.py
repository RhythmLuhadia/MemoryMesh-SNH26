"""Command-line runner for smoke tests and deterministic demo replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import CACHE_PATH, DB_PATH, load_settings
from .database import connect, init_db
from .demo_data import DEMO_STORYLINE
from .demo_runner import run_demo_storyline
from .engine import MemoryMeshEngine
from .evaluation import score_answers
from .llm import LLMClient


def _client(mode: str):
    settings = load_settings()
    return LLMClient(settings.api_key, settings.model, mode, CACHE_PATH, DB_PATH)


def _demo_metadata_path() -> Path:
    """Store demo metadata beside the configured database, not the process CWD."""
    return DB_PATH.parent / "demo_run_metadata.json"


def _evaluation_output_path() -> Path:
    """Store evaluation output beside the configured database."""
    return DB_PATH.parent / "eval_results.json"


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
    summary, metadata = run_demo_storyline(
        engine, mode=mode, fixed_now="2026-12-06",
        metadata_path=_demo_metadata_path(),
    )
    for item in summary:
        for result in item["results"]:
            if result.get("extraction_mode") == "curated_demo_fixture":
                print(item["id"], "[CURATED SYNTHETIC FIXTURE: model extraction unavailable]", json.dumps(result, ensure_ascii=False))
            else:
                print(item["id"], json.dumps(result, ensure_ascii=False))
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
        out = _evaluation_output_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Evaluation written to {out}")
        print(json.dumps({k: v for k, v in results.items() if k not in {"details", "demo_decision_details"}}, indent=2))
        return
    mode = "live" if args.command == "record-demo" else "replay"
    _run_storyline(mode, reset=True)


if __name__ == "__main__":
    main()
