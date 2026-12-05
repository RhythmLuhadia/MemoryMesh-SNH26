"""Small hand-labelled prototype evaluation helpers."""
from __future__ import annotations

from statistics import median
from time import perf_counter

from .baseline import AppendOnlyMemory
from .schemas import ExtractedFact


DEMO_QUESTIONS = [
    ("What Python version does Server A run in production now?", "Python 3.12", "CURRENT"),
    ("What Python version did Server A run in production in February 2026?", "Python 3.10", "HISTORICAL"),
    ("What Python version does Server A run in staging?", "Python 3.11", "CURRENT"),
    ("What Python version does Server B run?", None, "DISPUTED"),
    ("Where is Server A located?", "Mumbai Data Centre 2", "CURRENT"),
    ("How much disk space does Server A have?", None, "UNKNOWN"),
    ("What Python version did Server A run in production in 2025?", "Python 3.9", "HISTORICAL"),
    ("Which memories need review?", "M002", "NEEDS_REVIEW"),
    ("What Python version did Server A run in production in 2024?", None, "UNKNOWN"),
]


def score_answers(engine, baseline: AppendOnlyMemory | None = None) -> dict:
    """Score structured MemoryMesh answers and simple append-only baseline answers."""
    from .database import connect
    from .qa import parse_question
    import json

    if baseline is None:
        baseline = AppendOnlyMemory()
        with connect(engine.db_path) as source_conn:
            event_rows = source_conn.execute(
                "SELECT e.fact_json,e.created_at,e.source_id FROM resolution_events e ORDER BY e.rowid"
            ).fetchall()
            for row in event_rows:
                try:
                    item = json.loads(row["fact_json"])
                    if {"subject", "predicate", "value"}.issubset(item):
                        fact = type("BaselineFact", (), item)()
                        baseline.ingest_fact(fact, row["created_at"], row["source_id"])
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue

    mesh_correct = 0
    baseline_correct = 0
    mesh_latencies = []
    details = []
    expected_demo_ops = [
        ("ADD", "NO_RELATED_MEMORY"), ("ADD", "NO_RELATED_MEMORY"),
        ("REPLACE", "EXPLICIT_TEMPORAL_UPDATE"), ("COEXIST", "DIFFERENT_CONTEXT"),
        ("ADD", "NO_RELATED_MEMORY"), ("MODIFY", "EXPLICIT_CORRECTION"),
        ("ADD", "NO_RELATED_MEMORY"), ("COEXIST", "CONFLICTING_CLAIMS"),
        ("REJECT", "UNSUPPORTED_HEDGED"), ("REJECT", "DUPLICATE"),
        ("COEXIST", "HISTORICAL_BACKFILL"),
    ]
    llm_token_usage = {"prompt_tokens": 0, "output_tokens": 0, "live_call_count": 0,
                       "live_latency_median_ms": None, "live_latency_p95_ms": None}
    with connect(engine.db_path) as conn:
        telemetry = conn.execute(
            "SELECT prompt_tokens,output_tokens,latency_ms FROM llm_calls WHERE cached=0 ORDER BY call_id"
        ).fetchall()
        llm_token_usage["prompt_tokens"] = sum(r["prompt_tokens"] or 0 for r in telemetry)
        llm_token_usage["output_tokens"] = sum(r["output_tokens"] or 0 for r in telemetry)
        llm_token_usage["live_call_count"] = len(telemetry)
        live_latencies = [r["latency_ms"] for r in telemetry]
        if live_latencies:
            llm_token_usage["live_latency_median_ms"] = median(live_latencies)
            llm_token_usage["live_latency_p95_ms"] = sorted(live_latencies)[max(0, int(0.95 * len(live_latencies)) - 1)]
        event_rows = conn.execute(
            "SELECT operation,reason_code FROM resolution_events ORDER BY rowid"
        ).fetchall()
        actual_demo_ops = [(r["operation"], r["reason_code"]) for r in event_rows]
        demo_decision_count = min(len(expected_demo_ops), len(actual_demo_ops))
        demo_decision_correct = sum(
            expected_demo_ops[i] == actual_demo_ops[i] for i in range(demo_decision_count)
        )
        baseline_predicates = list(dict.fromkeys(record.predicate for record in baseline.records)) if baseline else []
        for question, expected_value, expected_status in DEMO_QUESTIONS:
            start = perf_counter()
            answer = engine.ask(question, use_llm=False)
            mesh_latencies.append((perf_counter() - start) * 1000)
            if expected_status == "DISPUTED":
                correct = answer.status == "DISPUTED"
            elif expected_status == "UNKNOWN":
                correct = answer.status == "UNKNOWN"
            elif expected_status == "NEEDS_REVIEW":
                correct = answer.status == "NEEDS_REVIEW" and "M002" in answer.text
            else:
                correct = any(m.value == expected_value for m in answer.memories)
            mesh_correct += int(correct)
            details.append({"question": question, "expected": expected_value or expected_status,
                            "actual_status": answer.status, "actual": [m.value for m in answer.memories],
                            "correct": correct})
            if baseline is not None:
                query = parse_question(question, known_predicates=baseline_predicates)
                actual = baseline.ask(query.entity, query.predicate)
                baseline_ok = actual == expected_value if expected_value is not None else actual is None
                baseline_correct += int(baseline_ok)
    n = len(DEMO_QUESTIONS)
    fixture_metadata_path = engine.db_path.parent / "demo_run_metadata.json"
    fixture_metadata = {}
    if fixture_metadata_path.exists():
        try:
            fixture_metadata = json.loads(fixture_metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            fixture_metadata = {}
    return {
        "evaluation_type": "small_hand_labelled_prototype_evaluation",
        "curated_demo_fixture_ids": fixture_metadata.get("fixture_fallback_ids", []),
        "demo_decision_expected_count": len(expected_demo_ops),
        "demo_decision_actual_count": len(actual_demo_ops),
        "demo_decision_correct": demo_decision_correct,
        "demo_decision_accuracy": demo_decision_correct / len(expected_demo_ops) if len(actual_demo_ops) == len(expected_demo_ops) else None,
        "demo_decision_details": [
            {"index": i + 1, "expected": expected_demo_ops[i],
             "actual": actual_demo_ops[i] if i < len(actual_demo_ops) else None,
             "correct": i < len(actual_demo_ops) and expected_demo_ops[i] == actual_demo_ops[i]}
            for i in range(len(expected_demo_ops))
        ],
        "question_count": n,
        "memorymesh_correct": mesh_correct,
        "memorymesh_question_accuracy": mesh_correct / n,
        "baseline_correct": baseline_correct if baseline is not None else None,
        "baseline_question_accuracy": baseline_correct / n if baseline is not None else None,
        "memorymesh_answer_latency_median_ms": median(mesh_latencies) if mesh_latencies else None,
        "memorymesh_answer_latency_p95_ms": sorted(mesh_latencies)[max(0, int(0.95 * len(mesh_latencies)) - 1)] if mesh_latencies else None,
        "llm_live_telemetry": llm_token_usage,
        "details": details,
    }
