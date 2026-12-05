"""Regression tests from independent adversarial/hidden-case stress testing."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import ValidationError

from memorymesh.database import connect
from memorymesh.engine import MemoryMeshEngine
from memorymesh.evaluation import nearest_rank_percentile, score_answers
from memorymesh.llm import FakeLLM
from memorymesh.predicate_utils import canonical_predicate
from memorymesh.qa import _entity_row, parse_question
from memorymesh.resolver import decide
from memorymesh.schemas import Decision, ExtractedFact, FactBatch, Source
from memorymesh.store import apply, fetch_candidates, resolve_pending_dependencies
from tests.helpers import fact, source


def test_schema_rejects_invalid_and_reversed_partial_dates():
    payload = fact(value="v", subject="Asset", predicate="status").model_dump()
    payload["valid_from"] = "2026-99"
    with pytest.raises(ValidationError):
        ExtractedFact.model_validate(payload)

    payload = fact(value="v", subject="Asset", predicate="status").model_dump()
    payload["valid_from"] = "2025-06"
    payload["valid_from_precision"] = "day"
    with pytest.raises(ValidationError):
        ExtractedFact.model_validate(payload)

    payload = fact(value="v", subject="Asset", predicate="status").model_dump()
    payload["valid_from"] = "2025-06"
    payload["valid_from_precision"] = "month"
    payload["valid_to"] = "2025-01"
    with pytest.raises(ValidationError):
        ExtractedFact.model_validate(payload)


def test_source_rejects_blank_text_and_invalid_recorded_at():
    with pytest.raises(ValidationError):
        Source(source_type="user_statement", raw_text="", reliability=0.85,
               recorded_at="2026-12-06T10:00:00+00:00")
    with pytest.raises(ValidationError):
        Source(source_type="user_statement", raw_text="claim", reliability=0.85,
               recorded_at="not-a-date")


def test_fact_batch_rejects_unknown_provider_fields():
    with pytest.raises(ValidationError):
        FactBatch.model_validate({"facts": [], "unexpected": "must not be ignored"})


def test_incoming_valid_to_is_persisted(conn):
    incoming = fact(value="valid interval", subject="Asset Z", predicate="status",
                    valid_from="2025-01")
    incoming = incoming.model_copy(update={"valid_to": "2025-06"})
    src = source(recorded_at="2025-01-01T00:00:00+00:00")
    result = apply(conn, decide(incoming, [], src), incoming, src)
    row = conn.execute("SELECT valid_from,valid_to FROM memories WHERE memory_id=?",
                       (result.memory_ids[0],)).fetchone()
    assert row["valid_from"] == "2025-01"
    assert row["valid_to"] == "2025-06"


def test_backdated_same_boundary_does_not_invert_current_interval(conn):
    first = fact(value="v1", subject="Temporal Asset", predicate="version", valid_from="2024-01")
    src1 = source(recorded_at="2024-01-01T00:00:00+00:00")
    id1 = apply(conn, decide(first, [], src1), first, src1).memory_ids[0]

    second = fact(value="v2", subject="Temporal Asset", predicate="version", valid_from="2024-05")
    src2 = source(recorded_at="2024-05-01T00:00:00+00:00")
    decision2 = decide(second, fetch_candidates(conn, "Temporal Asset", "version"), src2)
    assert decision2.operation == "REPLACE"
    id2 = apply(conn, decision2, second, src2).memory_ids[0]

    backdated = fact(value="different v1", subject="Temporal Asset", predicate="version", valid_from="2024-01")
    src3 = source(recorded_at="2024-06-01T00:00:00+00:00")
    decision3 = decide(backdated, fetch_candidates(conn, "Temporal Asset", "version"), src3)
    assert decision3.operation == "COEXIST"
    assert decision3.reason_code == "OVERLAPPING_CONFLICT"
    apply(conn, decision3, backdated, src3)

    current = conn.execute("SELECT valid_from,valid_to,status FROM memories WHERE memory_id=?", (id2,)).fetchone()
    assert current["valid_from"] == "2024-05"
    assert current["valid_to"] is None
    assert current["status"] == "ACTIVE"
    assert current["valid_to"] is None or current["valid_to"] > current["valid_from"]
    old = conn.execute("SELECT valid_to FROM memories WHERE memory_id=?", (id1,)).fetchone()
    assert old["valid_to"] == "2024-05"


def test_store_guard_rejects_manual_inverted_replace(conn):
    original = fact(value="v1", subject="Guarded Asset", predicate="version", valid_from="2024-05")
    src = source(recorded_at="2024-05-01T00:00:00+00:00")
    memory_id = apply(conn, decide(original, [], src), original, src).memory_ids[0]
    incoming = fact(value="v0", subject="Guarded Asset", predicate="version", valid_from="2024-01")
    bad = Decision(operation="REPLACE", reason_code="EXPLICIT_TEMPORAL_UPDATE", explanation="unsafe",
                   target_memory_ids=[memory_id], resolution_confidence=0.9, new_memory_status="ACTIVE")
    with pytest.raises(ValueError, match="inverted interval"):
        apply(conn, bad, incoming, source(recorded_at="2024-06-01T00:00:00+00:00"))


def test_query_does_not_add_fuzzy_entity_aliases(conn):
    stored = fact(value="green", subject="Server A", predicate="status", valid_from=None)
    src = source()
    apply(conn, decide(stored, [], src), stored, src)
    before = conn.execute("SELECT aliases FROM entities WHERE canonical_name='Server A'").fetchone()[0]

    answer = MemoryMeshEngine.__new__(MemoryMeshEngine)
    # Ask through the same retrieval function using this connection.
    from memorymesh.qa import ask
    result = ask(conn, "What is Server Aa owner?", llm=None)
    after = conn.execute("SELECT aliases FROM entities WHERE canonical_name='Server A'").fetchone()[0]
    assert result.status == "UNKNOWN"
    assert before == after == "[]"


def test_unknown_predicate_abstains_instead_of_returning_every_attribute(db_path):
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    with connect(db_path) as conn:
        for pred, value in [("owner_team", "Ops"), ("status", "Green")]:
            item = fact(value=value, subject="Server Z", predicate=pred, valid_from=None)
            src = source()
            apply(conn, decide(item, [], src), item, src)
    answer = engine.ask("What is Server Z deployment?", use_llm=False)
    assert answer.status == "UNKNOWN"
    assert answer.memories == []


def test_known_entity_and_arbitrary_known_predicate_are_parsed_exactly(db_path):
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    with connect(db_path) as conn:
        item = fact(value="Platform Team", subject="Project Atlas", predicate="owner_team", valid_from=None)
        src = source()
        apply(conn, decide(item, [], src), item, src)
    answer = engine.ask("Who owns Project Atlas?", use_llm=False)
    assert answer.status == "CURRENT"
    assert answer.memories[0].value == "Platform Team"


def test_context_key_case_is_normalized_for_retrieval(db_path):
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    item = fact(value="Firmware 8.2", subject="CaseServer", predicate="runs",
                context={"Environment": "Production"}, valid_from="2026-01")
    src = source()
    with connect(db_path) as conn:
        apply(conn, decide(item, [], src), item, src)
    answer = engine.ask("What Python version does CaseServer run in production?", use_llm=False)
    assert answer.status == "CURRENT"
    assert answer.memories[0].context == {"environment": "Production"}


def test_generic_predicate_alias_uses_is_not_mapped_to_runtime():
    assert canonical_predicate("uses", ["runs"]) == "uses"
    assert canonical_predicate("runtime_version", ["runs"]) == "runs"


def test_question_parser_supports_arbitrary_entities_predicates_and_dates():
    known_entities = ["Entity-007", "Project Atlas", "Server X", "Payment Service"]
    known_predicates = ["node_count", "owner_team", "status", "firmware_release", "runs"]
    q1 = parse_question("How many nodes does Entity-007 have?", known_entities=known_entities,
                        known_predicates=known_predicates)
    assert q1.entity == "Entity-007" and q1.predicate == "node_count"
    q2 = parse_question("Who owns Project Atlas?", known_entities=known_entities,
                        known_predicates=known_predicates)
    assert q2.entity == "Project Atlas" and q2.predicate == "owner_team"
    q3 = parse_question("What was Server X status in 2034?", known_entities=known_entities,
                        known_predicates=known_predicates)
    assert q3.entity == "Server X" and q3.predicate == "status" and q3.as_of == "2034"
    q4 = parse_question("What was Server X status in 1999?", known_entities=known_entities,
                        known_predicates=known_predicates)
    assert q4.as_of == "1999"
    q5 = parse_question("What is Payment Service deployment?", known_entities=known_entities,
                        known_predicates=["deployment"])
    assert q5.entity == "Payment Service" and q5.predicate == "deployment"
    q6 = parse_question("Show Server X firmware release history", known_entities=known_entities,
                        known_predicates=known_predicates)
    assert q6.entity == "Server X" and q6.predicate == "firmware_release" and q6.mode == "history"


def test_dependency_before_target_in_same_batch_is_resolved(db_path):
    dependent = {
        "subject": "Consumer Beta", "predicate": "depends_on", "value": "Node Delta",
        "context": {}, "valid_from": None, "valid_from_precision": "unknown", "valid_to": None,
        "certainty": "asserted", "intent": "statement", "change_signal": False,
        "depends_on": [{"subject": "Node Delta", "predicate": "runs", "context": {}}],
        "source_excerpt": "Consumer Beta depends on Node Delta", "extraction_confidence": 0.95,
    }
    target = {
        "subject": "Node Delta", "predicate": "runs", "value": "v1", "context": {},
        "valid_from": None, "valid_from_precision": "unknown", "valid_to": None,
        "certainty": "asserted", "intent": "statement", "change_signal": False,
        "depends_on": [], "source_excerpt": "Node Delta runs v1", "extraction_confidence": 0.95,
    }
    engine = MemoryMeshEngine(db_path, FakeLLM({"extract_facts": {"facts": [dependent, target]}}), fixed_now="2026-12-06")
    engine.ingest("Consumer Beta depends on Node Delta; Node Delta runs v1.")
    with connect(db_path) as conn:
        edge = conn.execute(
            "SELECT to_memory FROM relations WHERE from_memory='M001' AND rel_type='DEPENDS_ON'"
        ).fetchone()
        target_row = conn.execute("SELECT memory_id FROM memories WHERE entity_id='E002'").fetchone()
        assert edge is not None
        assert edge["to_memory"] == target_row["memory_id"]


def test_unscoped_dependency_does_not_choose_between_production_and_staging(conn):
    for context, value in [({"environment": "production"}, "vprod"), ({"environment": "staging"}, "vstage")]:
        target = fact(value=value, subject="Node Gamma", predicate="version", context=context, valid_from=None)
        src = source()
        apply(conn, decide(target, fetch_candidates(conn, "Node Gamma", "version"), src), target, src)
    dependent = fact(value="deployed on Node Gamma", subject="Consumer Alpha", predicate="deployment",
                     valid_from=None, depends_on=[{"subject": "Node Gamma", "predicate": "version", "context": {}}])
    src = source()
    result = apply(conn, decide(dependent, [], src), dependent, src)
    edges = conn.execute("SELECT * FROM relations WHERE from_memory=? AND rel_type='DEPENDS_ON'",
                         (result.memory_ids[0],)).fetchall()
    row = conn.execute("SELECT needs_review FROM memories WHERE memory_id=?", (result.memory_ids[0],)).fetchone()
    assert edges == []
    assert row["needs_review"] == 1


def test_dependency_can_resolve_when_target_arrives_in_later_ingest(db_path):
    dependency = {"subject": "Node Omega", "predicate": "runs", "context": {}}
    dep_payload = {
        "subject": "Consumer Omega", "predicate": "depends_on", "value": "Node Omega", "context": {},
        "valid_from": None, "valid_from_precision": "unknown", "valid_to": None,
        "certainty": "asserted", "intent": "statement", "change_signal": False,
        "depends_on": [dependency], "source_excerpt": "Consumer Omega depends on Node Omega", "extraction_confidence": 0.95,
    }
    target_payload = {
        "subject": "Node Omega", "predicate": "runs", "value": "v2", "context": {},
        "valid_from": None, "valid_from_precision": "unknown", "valid_to": None,
        "certainty": "asserted", "intent": "statement", "change_signal": False,
        "depends_on": [], "source_excerpt": "Node Omega runs v2", "extraction_confidence": 0.95,
    }
    engine = MemoryMeshEngine(db_path, FakeLLM({"extract_facts": [{"facts": [dep_payload]}, {"facts": [target_payload]}]}), fixed_now="2026-12-06")
    engine.ingest("Consumer Omega depends on Node Omega.")
    with connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM relations WHERE rel_type='DEPENDS_ON'").fetchone()[0] == 0
    engine.ingest("Node Omega runs v2.")
    with connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM relations WHERE rel_type='DEPENDS_ON'").fetchone()[0] == 1


def test_dependency_is_not_repointed_to_new_target_version(db_path):
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    with connect(db_path) as conn:
        target = fact(value="v1", subject="Node Sigma", predicate="runs", context={"environment": "production"}, valid_from="2026-01")
        src = source(recorded_at="2026-01-01T00:00:00+00:00")
        target_id = apply(conn, decide(target, [], src), target, src).memory_ids[0]
        dependent = fact(value="uses Node Sigma", subject="Consumer Sigma", predicate="depends_on", valid_from=None,
                         depends_on=[{"subject": "Node Sigma", "predicate": "runs", "context": {"environment": "production"}}])
        dep_src = source(recorded_at="2026-01-02T00:00:00+00:00")
        dep_id = apply(conn, decide(dependent, [], dep_src), dependent, dep_src).memory_ids[0]
        new_target = fact(value="v2", subject="Node Sigma", predicate="runs", context={"environment": "production"}, valid_from="2026-03")
        new_src = source(recorded_at="2026-03-01T00:00:00+00:00")
        apply(conn, decide(new_target, fetch_candidates(conn, "Node Sigma", "runs"), new_src), new_target, new_src)
        targets = [r[0] for r in conn.execute("SELECT to_memory FROM relations WHERE from_memory=? AND rel_type='DEPENDS_ON'", (dep_id,))]
        needs_review = conn.execute("SELECT needs_review FROM memories WHERE memory_id=?", (dep_id,)).fetchone()[0]
    assert targets == [target_id]
    assert needs_review == 1


def test_concurrent_ingest_serializes_candidate_read_and_write(db_path):
    workers = 12
    barrier = Barrier(workers)

    class BarrierLLM:
        def generate_json(self, purpose, system, prompt, schema, generation_config=None):
            match = re.search(r"Concurrent value (V\d+)", prompt)
            value = match.group(1) if match else "V0"
            barrier.wait(timeout=10)
            payload = {
                "subject": "Concurrent Asset", "predicate": "status", "value": value,
                "context": {}, "valid_from": "2026-03", "valid_from_precision": "month",
                "valid_to": None, "certainty": "asserted", "intent": "statement", "change_signal": True,
                "depends_on": [], "source_excerpt": value, "extraction_confidence": 0.95,
            }
            return {"facts": [payload]}

    engine = MemoryMeshEngine(db_path, BarrierLLM(), fixed_now="2026-12-06")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda i: engine.ingest(f"Concurrent value V{i}"), range(workers)))
    with connect(db_path) as conn:
        active_count = conn.execute("SELECT COUNT(*) FROM memories WHERE status='ACTIVE' AND valid_to IS NULL").fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    assert total == workers
    assert active_count == 0 or active_count == 1


def test_strict_evaluator_rejects_matching_value_with_wrong_status(db_path):
    from memorymesh.demo_runner import run_demo_storyline
    from memorymesh.llm import CacheMiss

    class MissingCache:
        def generate_json(self, *args, **kwargs):
            raise CacheMiss("expected fixture fallback in this offline test")

    engine = MemoryMeshEngine(db_path, MissingCache(), fixed_now="2026-12-06")
    run_demo_storyline(engine, mode="replay", fixed_now="2026-12-06",
                       metadata_path=Path(db_path).parent / "demo_run_metadata.json")
    original_ask = engine.ask

    def altered_ask(question, as_of=None, use_llm=True):
        answer = original_ask(question, as_of=as_of, use_llm=use_llm)
        if question == "What Python version does Server A run in production now?":
            return answer.model_copy(update={"status": "HISTORICAL"})
        return answer

    engine.ask = altered_ask
    results = score_answers(engine)
    assert results["memorymesh_correct"] == 8
    assert results["memorymesh_question_accuracy"] < 1.0
    assert results["details"][0]["status_match"] is False


def test_strict_evaluator_checks_disputed_values_and_demo_state(db_path):
    from memorymesh.demo_runner import run_demo_storyline
    from memorymesh.llm import CacheMiss

    class MissingCache:
        def generate_json(self, *args, **kwargs):
            raise CacheMiss("fixture path")

    engine = MemoryMeshEngine(db_path, MissingCache(), fixed_now="2026-12-06")
    run_demo_storyline(engine, mode="replay", fixed_now="2026-12-06",
                       metadata_path=Path(db_path).parent / "demo_run_metadata.json")
    original_ask = engine.ask

    def altered_ask(question, as_of=None, use_llm=True):
        answer = original_ask(question, as_of=as_of, use_llm=use_llm)
        if question == "What Python version does Server B run?":
            return answer.model_copy(update={"memories": answer.memories[:1], "cited_ids": answer.cited_ids[:1]})
        return answer

    engine.ask = altered_ask
    results = score_answers(engine)
    assert results["details"][3]["correct"] is False
    assert results["demo_state_accuracy"] == 1.0


def test_nearest_rank_p95_uses_max_for_nine_samples():
    assert nearest_rank_percentile([9, 1, 8, 2, 7, 3, 6, 4, 5], 0.95) == 9
    assert nearest_rank_percentile([10, 20], 0.95) == 20
    assert nearest_rank_percentile([], 0.95) is None


def test_demo_runner_uses_explicit_fixture_fallback_after_replay_cache_miss(db_path):
    from memorymesh.demo_runner import run_demo_storyline
    from memorymesh.llm import CacheMiss

    class MissingCache:
        def __init__(self):
            self.calls = 0
        def generate_json(self, *args, **kwargs):
            self.calls += 1
            raise CacheMiss("no cached extraction")

    fake = MissingCache()
    engine = MemoryMeshEngine(db_path, fake, fixed_now="2026-12-06")
    summary, metadata = run_demo_storyline(
        engine, mode="replay", fixed_now="2026-12-06",
        metadata_path=Path(db_path).parent / "demo_run_metadata.json",
    )
    assert fake.calls == 1
    assert [item["id"] for item in summary] == [f"D{i:02d}" for i in range(1, 12)]
    assert metadata["fixture_fallback_ids"] == [f"D{i:02d}" for i in range(1, 12)]
    assert metadata["quota_or_cache_fallback_activated"] is True


def test_source_requires_timezone_aware_recorded_at():
    with pytest.raises(ValidationError, match="timezone offset"):
        Source(source_type="user_statement", raw_text="claim", reliability=0.85,
               recorded_at="2026-12-06T10:00:00")
    assert Source(source_type="user_statement", raw_text="claim", reliability=0.85,
                  recorded_at="2026-12-06T10:00:00Z").recorded_at.endswith("Z")


def test_decision_rejects_inverted_new_interval():
    with pytest.raises(ValidationError, match="new_valid_to"):
        Decision(operation="ADD", reason_code="test", explanation="test",
                 resolution_confidence=0.9, new_valid_from="2025-06", new_valid_to="2025-01")


def test_engine_rejects_empty_input_before_extraction(db_path):
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    with pytest.raises(ValueError, match="non-empty"):
        engine.ingest("   ")
    with connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM resolution_events").fetchone()[0] == 0


def test_modify_cannot_create_inverted_validity_interval(conn):
    original = fact(value="healthy", subject="Pump Omega", predicate="status", valid_from="2025-06")
    src = source(recorded_at="2025-06-01T00:00:00+00:00")
    memory_id = apply(conn, decide(original, [], src), original, src).memory_ids[0]
    correction = fact(value="faulty", subject="Pump Omega", predicate="status", valid_from=None,
                      intent="correction", change_signal=False)
    correction = ExtractedFact.model_validate({**correction.model_dump(), "valid_to": "2025-01"})
    decision = decide(correction, fetch_candidates(conn, "Pump Omega", "status"), source())
    assert decision.operation == "MODIFY"
    with pytest.raises(ValueError, match="inverted validity interval"):
        apply(conn, decision, correction, source())
    row = conn.execute("SELECT value,valid_to FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
    assert row["value"] == "healthy" and row["valid_to"] is None


def test_backfill_conflicts_with_any_closed_interval_not_only_historical_status(conn):
    original = fact(value="v1", subject="Archive Node", predicate="version", valid_from="2024-01")
    src = source(recorded_at="2024-01-01T00:00:00+00:00")
    memory_id = apply(conn, decide(original, [], src), original, src).memory_ids[0]
    conn.execute("UPDATE memories SET status='ACTIVE', valid_to='2024-06' WHERE memory_id=?", (memory_id,))
    incoming = fact(value="v2", subject="Archive Node", predicate="version", valid_from="2024-03")
    decision = decide(incoming, fetch_candidates(conn, "Archive Node", "version"), source())
    assert decision.operation == "COEXIST"
    assert decision.reason_code == "OVERLAPPING_CONFLICT"


def test_unscoped_dependency_does_not_guess_single_scoped_target(conn):
    target = fact(value="v5", subject="Runtime Node", predicate="version",
                  context={"environment": "production"}, valid_from=None)
    src = source()
    apply(conn, decide(target, [], src), target, src)
    dependent = fact(value="uses Runtime Node", subject="Analytics Worker", predicate="deployment",
                     valid_from=None,
                     depends_on=[{"subject": "Runtime Node", "predicate": "version", "context": {}}])
    result = apply(conn, decide(dependent, [], source()), dependent, source())
    edge = conn.execute("SELECT 1 FROM relations WHERE from_memory=? AND rel_type='DEPENDS_ON'",
                        (result.memory_ids[0],)).fetchone()
    memory_row = conn.execute("SELECT needs_review,review_reason FROM memories WHERE memory_id=?",
                              (result.memory_ids[0],)).fetchone()
    assert edge is None
    assert memory_row["needs_review"] == 1
    assert "ambiguous" in memory_row["review_reason"].casefold()


def test_conflicting_target_marks_its_dependents_for_review(conn):
    target = fact(value="v1", subject="Compute Node", predicate="version", valid_from=None)
    src = source()
    target_id = apply(conn, decide(target, [], src), target, src).memory_ids[0]
    dependent = fact(value="uses Compute Node", subject="Worker Group", predicate="deployment",
                     valid_from=None,
                     depends_on=[{"subject": "Compute Node", "predicate": "version", "context": {}}])
    dependent_result = apply(conn, decide(dependent, fetch_candidates(conn, "Worker Group", "deployment"), source()),
                             dependent, source())
    edge = conn.execute("SELECT to_memory FROM relations WHERE from_memory=? AND rel_type='DEPENDS_ON'",
                        (dependent_result.memory_ids[0],)).fetchone()
    assert edge["to_memory"] == target_id
    conflicting = fact(value="v2", subject="Compute Node", predicate="version", valid_from=None,
                       change_signal=False)
    conflict_decision = decide(conflicting, fetch_candidates(conn, "Compute Node", "version"), source())
    assert conflict_decision.operation == "COEXIST"
    apply(conn, conflict_decision, conflicting, source())
    row = conn.execute("SELECT needs_review FROM memories WHERE memory_id=?",
                       (dependent_result.memory_ids[0],)).fetchone()
    assert row["needs_review"] == 1


def test_source_timezone_offsets_normalize_to_same_utc_instant():
    utc = Source(source_type="user_statement", raw_text="claim", reliability=0.85,
                 recorded_at="2026-12-06T10:00:00Z")
    india = Source(source_type="user_statement", raw_text="claim", reliability=0.85,
                   recorded_at="2026-12-06T15:30:00+05:30")
    assert utc.recorded_at == india.recorded_at == "2026-12-06T10:00:00Z"


def test_decision_rejects_precision_mismatch_and_unknown_fields():
    with pytest.raises(ValidationError, match="does not match"):
        Decision(operation="ADD", reason_code="test", explanation="test",
                 resolution_confidence=0.9, new_valid_from="2025-06",
                 new_valid_from_precision="day")
    with pytest.raises(ValidationError):
        Decision(operation="ADD", reason_code="test", explanation="test",
                 resolution_confidence=0.9, unexpected="ignored fields are unsafe")


def test_undated_update_recorded_before_current_start_is_not_replacement(conn):
    original = fact(value="active", subject="Older Source Asset", predicate="status", valid_from="2026-06")
    original_source = source(recorded_at="2026-06-01T00:00:00+00:00")
    apply(conn, decide(original, [], original_source), original, original_source)

    incoming = fact(value="changed", subject="Older Source Asset", predicate="status",
                    valid_from=None, change_signal=True)
    older_source = source(recorded_at="2026-05-01T00:00:00+00:00")
    decision = decide(incoming, fetch_candidates(conn, "Older Source Asset", "status"), older_source)
    assert decision.operation == "COEXIST"
    assert decision.reason_code == "UNDATED_UPDATE_PRECEDES_CURRENT_START"
    assert decision.requires_clarification is True
    result = apply(conn, decision, incoming, older_source)
    assert result.memory_ids
    rows = conn.execute(
        "SELECT valid_from, valid_to, status FROM memories WHERE entity_id=(SELECT entity_id FROM entities WHERE canonical_name='Older Source Asset')"
    ).fetchall()
    assert all(row["valid_to"] is None or row["valid_to"] > row["valid_from"] for row in rows)
    assert sum(row["status"] == "DISPUTED" for row in rows) == 2


def test_missing_dependency_is_flagged_then_cleared_when_target_arrives(db_path):
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    dependent = fact(value="uses Node Missing", subject="Worker Missing", predicate="deployment",
                     valid_from=None,
                     depends_on=[{"subject": "Node Missing", "predicate": "runs", "context": {}}])
    dep_source = source()
    with connect(db_path) as conn:
        dependent_id = apply(conn, decide(dependent, [], dep_source), dependent, dep_source).memory_ids[0]
        resolve_pending_dependencies(conn)
        row = conn.execute("SELECT needs_review,review_reason FROM memories WHERE memory_id=?",
                           (dependent_id,)).fetchone()
        assert row["needs_review"] == 1
        assert "not stored yet" in row["review_reason"]

    target = fact(value="v1", subject="Node Missing", predicate="runs", valid_from=None)
    target_source = source()
    with connect(db_path) as conn:
        apply(conn, decide(target, [], target_source), target, target_source)
        resolve_pending_dependencies(conn)
        row = conn.execute("SELECT needs_review,review_reason FROM memories WHERE memory_id=?",
                           (dependent_id,)).fetchone()
        edge = conn.execute("SELECT to_memory FROM relations WHERE from_memory=? AND rel_type='DEPENDS_ON'",
                            (dependent_id,)).fetchone()
        assert edge is not None
        assert row["needs_review"] == 0
        assert row["review_reason"] is None


def test_history_question_without_attribute_returns_all_facts(db_path):
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    for predicate, value in [("owner_team", "Ops"), ("status", "Green")]:
        item = fact(value=value, subject="Project Atlas", predicate=predicate, valid_from=None)
        src = source()
        with connect(db_path) as conn:
            apply(conn, decide(item, fetch_candidates(conn, item.subject, predicate), src), item, src)
    answer = engine.ask("Show Project Atlas history", use_llm=False)
    assert answer.status == "HISTORICAL"
    assert {memory.value for memory in answer.memories} == {"Ops", "Green"}


def test_ambiguous_legacy_alias_does_not_choose_an_entity(conn):
    conn.execute("INSERT INTO entities(entity_id,canonical_name,aliases) VALUES ('E901','Asset North','[\"Shared Alias\"]')")
    conn.execute("INSERT INTO entities(entity_id,canonical_name,aliases) VALUES ('E902','Asset South','[\"Shared Alias\"]')")
    with pytest.raises(ValueError, match="maps to multiple"):
        fetch_candidates(conn, "Shared Alias", "status")


def test_decision_rejects_duplicate_or_blank_target_memory_ids():
    common = dict(operation="COEXIST", reason_code="test", explanation="test", resolution_confidence=0.5)
    with pytest.raises(ValidationError, match="must be unique"):
        Decision(**common, target_memory_ids=["M001", "M001"])
    with pytest.raises(ValidationError, match="blank IDs"):
        Decision(**common, target_memory_ids=["M001", " "])


def test_manual_modify_without_exactly_one_target_rolls_back(conn):
    incoming = fact(value="x", subject="Guarded Worker", predicate="status", valid_from=None)
    bad = Decision(operation="MODIFY", reason_code="EXPLICIT_CORRECTION", explanation="bad target",
                   resolution_confidence=0.85, target_memory_ids=[])
    with pytest.raises(ValueError, match="exactly one"):
        apply(conn, bad, incoming, source())
    assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM resolution_events").fetchone()[0] == 0


def test_resolve_pending_dependencies_returns_number_of_edges_created(conn):
    target = fact(value="v1", subject="Return Count Node", predicate="runs", valid_from=None)
    target_source = source()
    apply(conn, decide(target, [], target_source), target, target_source)
    dependent = fact(value="uses Return Count Node", subject="Return Count Worker", predicate="deployment",
                     valid_from=None,
                     depends_on=[{"subject": "Return Count Node", "predicate": "runs", "context": {}}])
    dep_source = source()
    apply(conn, decide(dependent, [], dep_source), dependent, dep_source)
    # The edge is created during apply's first resolver pass; repeated passes are idempotent.
    assert resolve_pending_dependencies(conn) == 0
    assert conn.execute("SELECT COUNT(*) FROM relations WHERE rel_type='DEPENDS_ON'").fetchone()[0] == 1


def test_engine_normalizes_same_batch_predicate_aliases_after_first_write(db_path):
    first = fact(value="v1", subject="Alias Node A", predicate="runs", valid_from=None).model_dump()
    second = fact(value="v2", subject="Alias Node B", predicate="runtime_version", valid_from=None).model_dump()
    engine = MemoryMeshEngine(db_path, FakeLLM({"extract_facts": {"facts": [first, second]}}), fixed_now="2026-12-06")
    results = engine.ingest("Alias Node A runs v1; Alias Node B runtime version v2.")
    assert len(results) == 2
    with connect(db_path) as conn:
        predicates = [row[0] for row in conn.execute("SELECT DISTINCT predicate FROM memories").fetchall()]
    assert predicates == ["runs"]


def test_cli_output_paths_follow_custom_database_location(monkeypatch, tmp_path):
    from memorymesh import cli

    custom_db = tmp_path / "custom-data" / "memorymesh.db"
    monkeypatch.setattr(cli, "DB_PATH", custom_db)

    assert cli._demo_metadata_path() == custom_db.parent / "demo_run_metadata.json"
    assert cli._evaluation_output_path() == custom_db.parent / "eval_results.json"


def test_cli_storyline_writes_metadata_next_to_custom_database(monkeypatch, tmp_path, capsys):
    from memorymesh import cli
    from memorymesh.llm import FakeLLM

    custom_db = tmp_path / "custom-data" / "memorymesh.db"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "DB_PATH", custom_db)
    monkeypatch.setattr(cli, "CACHE_PATH", tmp_path / "cache.jsonl")
    monkeypatch.setattr(cli, "_client", lambda mode: FakeLLM({}))

    def fake_runner(engine, *, mode, fixed_now, metadata_path, on_progress=None):
        metadata_path = Path(metadata_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text('{"run_mode":"replay"}', encoding="utf-8")
        return [], {"run_mode": "replay"}

    from pathlib import Path
    monkeypatch.setattr(cli, "run_demo_storyline", fake_runner)

    cli._run_storyline("replay", reset=True)

    assert (custom_db.parent / "demo_run_metadata.json").is_file()
    assert not (tmp_path / "data" / "demo_run_metadata.json").exists()
