"""Small hand-labelled prototype evaluation helpers with strict structured scoring."""
from __future__ import annotations

import json
import math
from statistics import median
from time import perf_counter

from .baseline import AppendOnlyMemory
from .temporal import valid_at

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

EXPECTED_QUESTION_MEMORIES = {
    0: ["M003"], 1: ["M001"], 2: ["M004"], 3: ["M006", "M007"],
    4: ["M005"], 5: [], 6: ["M008"], 7: ["M002"], 8: [],
}
EXPECTED_QUESTION_CONTEXTS = {
    0: {"environment": "production"}, 1: {"environment": "production"},
    2: {"environment": "staging"}, 6: {"environment": "production"},
}
EXPECTED_AS_OF = {1: "2026-02", 6: "2025"}

EXPECTED_DEMO_EVENTS = [
    {"operation": "ADD", "reason": "NO_RELATED_MEMORY", "targets": [], "created": ["M001"]},
    {"operation": "ADD", "reason": "NO_RELATED_MEMORY", "targets": [], "created": ["M002"]},
    {"operation": "REPLACE", "reason": "EXPLICIT_TEMPORAL_UPDATE", "targets": ["M001"], "created": ["M003"]},
    {"operation": "COEXIST", "reason": "DIFFERENT_CONTEXT", "targets": ["M001", "M003"], "created": ["M004"]},
    {"operation": "ADD", "reason": "NO_RELATED_MEMORY", "targets": [], "created": ["M005"]},
    {"operation": "MODIFY", "reason": "EXPLICIT_CORRECTION", "targets": ["M005"], "created": ["M005"]},
    {"operation": "ADD", "reason": "NO_RELATED_MEMORY", "targets": [], "created": ["M006"]},
    {"operation": "COEXIST", "reason": "CONFLICTING_CLAIMS", "targets": ["M006"], "created": ["M007"]},
    {"operation": "REJECT", "reason": "UNSUPPORTED_HEDGED", "targets": [], "created": []},
    {"operation": "REJECT", "reason": "DUPLICATE", "targets": ["M003"], "created": []},
    {"operation": "COEXIST", "reason": "HISTORICAL_BACKFILL", "targets": ["M001", "M003"], "created": ["M008"]},
]


def nearest_rank_percentile(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile (rank=ceil(p*n)); robust for small samples."""
    if not values:
        return None
    if not 0 < percentile <= 1:
        raise ValueError("percentile must be in (0, 1]")
    ordered = sorted(float(value) for value in values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def _snapshot_memory_ids(after_json: str) -> list[str]:
    try:
        values = json.loads(after_json or "[]")
    except json.JSONDecodeError:
        return []
    return sorted(item.get("memory_id") for item in values if item.get("memory_id"))


def _demo_state_checks(conn) -> list[dict]:
    checks: list[dict] = []

    def check(name: str, condition: bool, detail):
        checks.append({"check": name, "passed": bool(condition), "detail": detail})

    rows = {row["memory_id"]: row for row in conn.execute("SELECT * FROM memories").fetchall()}

    def memory_detail(row):
        if row is None:
            return None
        context = row["context"]
        try:
            context = json.loads(context or "{}")
        except (TypeError, json.JSONDecodeError):
            context = {"unparseable": str(context)}
        return {
            "memory_id": row["memory_id"],
            "value": row["value"],
            "status": row["status"],
            "valid_from": row["valid_from"],
            "valid_to": row["valid_to"],
            "context": context,
            "needs_review": bool(row["needs_review"]),
            "review_reason": row["review_reason"],
        }
    check("M001 historical boundary", "M001" in rows and rows["M001"]["status"] == "HISTORICAL"
          and rows["M001"]["valid_to"] == "2026-03", memory_detail(rows.get("M001")))
    check("M002 dependent review flag", "M002" in rows and bool(rows["M002"]["needs_review"]), memory_detail(rows.get("M002")))
    check("M003 current production runtime", "M003" in rows and rows["M003"]["value"] == "Python 3.12"
          and rows["M003"]["status"] == "ACTIVE" and json.loads(rows["M003"]["context"]).get("environment", "").casefold() == "production",
          memory_detail(rows.get("M003")))
    check("M004 staging runtime", "M004" in rows and rows["M004"]["value"] == "Python 3.11"
          and json.loads(rows["M004"]["context"]).get("environment", "").casefold() == "staging", memory_detail(rows.get("M004")))
    check("M005 explicit correction and version", "M005" in rows and rows["M005"]["value"] == "Mumbai Data Centre 2"
          and conn.execute("SELECT COUNT(*) FROM memory_versions WHERE memory_id='M005'").fetchone()[0] >= 1,
          memory_detail(rows.get("M005")))
    check("M006 and M007 disputed", "M006" in rows and "M007" in rows
          and rows["M006"]["status"] == "DISPUTED" and rows["M007"]["status"] == "DISPUTED",
          {"M006": memory_detail(rows.get("M006")), "M007": memory_detail(rows.get("M007"))})
    check("M008 historical backfill", "M008" in rows and rows["M008"]["status"] == "HISTORICAL"
          and rows["M008"]["valid_from"] == "2025" and rows["M008"]["valid_to"] == "2026-01",
          memory_detail(rows.get("M008")))
    dependency = conn.execute(
        "SELECT 1 FROM relations WHERE from_memory='M002' AND to_memory='M001' AND rel_type='DEPENDS_ON'"
    ).fetchone()
    check("Payment Service dependency", dependency is not None, "M002 -> M001 DEPENDS_ON" if dependency else "edge missing")
    support = conn.execute(
        "SELECT 1 FROM memory_sources WHERE memory_id='M003' AND role='SUPPORT'"
    ).fetchone()
    check("Duplicate provenance merged", support is not None, "D10 support source attached to M003" if support else "support source missing")
    return checks


def score_answers(engine, baseline: AppendOnlyMemory | None = None) -> dict:
    """Score decisions, persisted demo state, and fully structured expected answers."""
    from .database import connect
    from .qa import parse_question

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
    mesh_latencies: list[float] = []
    details: list[dict] = []
    telemetry = {"prompt_tokens": 0, "output_tokens": 0, "live_call_count": 0,
                 "live_latency_median_ms": None, "live_latency_p95_ms": None,
                 "live_latency_sample_count": 0}

    with connect(engine.db_path) as conn:
        calls = conn.execute(
            "SELECT prompt_tokens,output_tokens,latency_ms FROM llm_calls WHERE cached=0 ORDER BY call_id"
        ).fetchall()
        telemetry["prompt_tokens"] = sum(row["prompt_tokens"] or 0 for row in calls)
        telemetry["output_tokens"] = sum(row["output_tokens"] or 0 for row in calls)
        telemetry["live_call_count"] = len(calls)
        live_latencies = [float(row["latency_ms"]) for row in calls]
        telemetry["live_latency_sample_count"] = len(live_latencies)
        if live_latencies:
            telemetry["live_latency_median_ms"] = median(live_latencies)
            telemetry["live_latency_p95_ms"] = nearest_rank_percentile(live_latencies, 0.95)

        event_rows = conn.execute(
            "SELECT operation,reason_code,target_memory_ids,after_json FROM resolution_events ORDER BY rowid"
        ).fetchall()
        decision_details = []
        for index, expected in enumerate(EXPECTED_DEMO_EVENTS):
            actual = event_rows[index] if index < len(event_rows) else None
            actual_targets = sorted(json.loads(actual["target_memory_ids"] or "[]")) if actual else []
            actual_created = _snapshot_memory_ids(actual["after_json"]) if actual else []
            operation_match = bool(actual and actual["operation"] == expected["operation"]
                                   and actual["reason_code"] == expected["reason"])
            targets_match = bool(actual and actual_targets == sorted(expected["targets"]))
            created_match = bool(actual and actual_created == sorted(expected["created"]))
            decision_details.append({
                "index": index + 1,
                "expected": f"{expected['operation']} / {expected['reason']}",
                "actual": f"{actual['operation']} / {actual['reason_code']}" if actual else None,
                "expected_targets": expected["targets"], "actual_targets": actual_targets,
                "expected_created_memory_ids": expected["created"], "actual_created_memory_ids": actual_created,
                "operation_reason_match": operation_match, "targets_match": targets_match,
                "created_ids_match": created_match,
                "correct": operation_match and targets_match and created_match,
            })
        decision_correct = sum(int(item["correct"]) for item in decision_details)
        decision_count = len(event_rows)
        state_checks = _demo_state_checks(conn)
        baseline_predicates = list(dict.fromkeys(record.predicate for record in baseline.records)) if baseline else []

        for index, (question, expected_value, expected_status) in enumerate(DEMO_QUESTIONS):
            started = perf_counter()
            answer = engine.ask(question, use_llm=False)
            mesh_latencies.append((perf_counter() - started) * 1000)
            expected_ids = EXPECTED_QUESTION_MEMORIES[index]
            actual_ids = sorted(answer.cited_ids)
            answer_by_id = {memory.id: memory for memory in answer.memories if "-v" not in memory.id}
            correct = answer.status == expected_status and actual_ids == sorted(expected_ids)

            if expected_status in {"CURRENT", "HISTORICAL"}:
                memory_id = expected_ids[0]
                memory = answer_by_id.get(memory_id)
                correct = correct and memory is not None and memory.value == expected_value
                required_context = EXPECTED_QUESTION_CONTEXTS.get(index, {})
                if memory is not None:
                    got_context = {str(k).casefold(): str(v).casefold() for k, v in memory.context.items()}
                    correct = correct and all(got_context.get(k) == v for k, v in required_context.items())
                    if index in EXPECTED_AS_OF:
                        correct = correct and valid_at(memory, EXPECTED_AS_OF[index])
            elif expected_status == "DISPUTED":
                actual_values = {memory.value for memory in answer.memories if "DISPUTED" in memory.labels}
                correct = correct and actual_values == {"Python 3.9", "Python 3.11"}
            elif expected_status == "UNKNOWN":
                correct = correct and not answer.memories and not answer.cited_ids
            elif expected_status == "NEEDS_REVIEW":
                memory = answer_by_id.get("M002")
                correct = correct and memory is not None and "NEEDS_REVIEW" in memory.labels

            mesh_correct += int(bool(correct))
            details.append({
                "question": question,
                "expected": expected_value or expected_status,
                "expected_status": expected_status,
                "expected_memory_ids": expected_ids,
                "actual_status": answer.status,
                "actual": [memory.value for memory in answer.memories],
                "actual_memory_ids": actual_ids,
                "status_match": answer.status == expected_status,
                "memory_ids_match": actual_ids == sorted(expected_ids),
                "correct": bool(correct),
            })
            if baseline is not None:
                query = parse_question(question, known_predicates=baseline_predicates)
                actual = baseline.ask(query.entity, query.predicate)
                baseline_ok = actual == expected_value if expected_value is not None else actual is None
                baseline_correct += int(baseline_ok)

    n = len(DEMO_QUESTIONS)
    metadata_path = engine.db_path.parent / "demo_run_metadata.json"
    fixture_metadata = {}
    if metadata_path.exists():
        try:
            fixture_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            fixture_metadata = {}
    return {
        "evaluation_type": "small_hand_labelled_prototype_evaluation",
        "curated_demo_fixture_ids": fixture_metadata.get("fixture_fallback_ids", []),
        "demo_decision_expected_count": len(EXPECTED_DEMO_EVENTS),
        "demo_decision_actual_count": decision_count,
        "demo_decision_correct": decision_correct,
        "demo_decision_accuracy": decision_correct / len(EXPECTED_DEMO_EVENTS) if decision_count == len(EXPECTED_DEMO_EVENTS) else None,
        "demo_decision_metric_definition": "Exact match on operation, reason code, target memory IDs, and created memory IDs for the fixed 11-scenario synthetic storyline.",
        "demo_decision_details": decision_details,
        "demo_state_check_count": len(state_checks),
        "demo_state_checks_passed": sum(int(item["passed"]) for item in state_checks),
        "demo_state_accuracy": sum(int(item["passed"]) for item in state_checks) / len(state_checks) if state_checks else None,
        "demo_state_checks": state_checks,
        "question_count": n,
        "memorymesh_correct": mesh_correct,
        "memorymesh_question_accuracy": mesh_correct / n,
        "question_metric_definition": "Exact match on expected answer status, memory ID(s), expected value(s), required context, and as-of validity for this nine-question hand-labelled set.",
        "baseline_correct": baseline_correct if baseline is not None else None,
        "baseline_question_accuracy": baseline_correct / n if baseline is not None else None,
        "baseline_metric_definition": (
            "Value-only exact-match comparator on the same nine question prompts. The append-only baseline returns one fuzzy-matched value and has no structured status, temporal validity, context filtering, or explicit abstention semantics; interpret this as a simple reference, not an equivalent structured-answer score."
            if baseline is not None else None
        ),
        "memorymesh_answer_latency_median_ms": median(mesh_latencies) if mesh_latencies else None,
        "memorymesh_answer_latency_p95_ms": nearest_rank_percentile(mesh_latencies, 0.95),
        "memorymesh_answer_latency_max_ms": max(mesh_latencies) if mesh_latencies else None,
        "memorymesh_answer_latency_sample_count": len(mesh_latencies),
        "latency_percentile_method": "nearest_rank; for n=9 p95 equals the maximum observed sample and is not a stable population-tail estimate",
        "llm_live_telemetry": telemetry,
        "details": details,
    }
