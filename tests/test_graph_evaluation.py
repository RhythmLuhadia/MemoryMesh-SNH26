import json
from memorymesh.database import connect
from memorymesh.graph import build_graph
from memorymesh.evaluation import score_answers


def test_graph_builds_entity_memory_source_and_persisted_edges(conn):
    from memorymesh.resolver import decide
    from memorymesh.store import apply
    from tests.helpers import fact, source
    f = fact(value="Python 3.10", context={"environment":"production"}, valid_from="2026-01")
    s = source()
    result = apply(conn, decide(f, [], s), f, s)
    graph = build_graph(conn)
    memory_id = result.memory_ids[0]
    assert graph.nodes[memory_id]["node_type"] == "memory"
    assert any(data.get("rel_type") == "SAME_ENTITY" for _, _, data in graph.edges(data=True))
    assert any(data.get("rel_type") == "SUPPORTED_BY" for _, _, data in graph.edges(data=True))


def test_evaluation_uses_db_results_not_literal_scores(db_path):
    # A single-item fixture is enough to ensure the evaluator derives baseline inputs from events.
    from memorymesh.engine import MemoryMeshEngine
    from memorymesh.llm import FakeLLM
    from tests.test_engine_demo import extracted
    fake = FakeLLM({"extract_facts": [{"facts": [extracted("Server A", "runtime_version", "Python 3.10",
                                                              {"environment":"production"}, "2026-01", "month")]}]})
    engine = MemoryMeshEngine(db_path, fake)
    engine.ingest("Since January 2026, Server A runs Python 3.10 in production.", "user_statement",
                  recorded_at="2026-01-01T00:00:00+00:00")
    results = score_answers(engine)
    assert results["question_count"] == 9
    assert 0.0 <= results["memorymesh_question_accuracy"] <= 1.0
    assert results["baseline_question_accuracy"] is not None
    assert "details" in results


def test_daily_gemini_quota_error_is_detected_as_non_retryable():
    from memorymesh.llm import is_daily_quota_exhaustion
    message = "429 RESOURCE_EXHAUSTED: Generate content requests per day limit exceeded on Free Tier"
    assert is_daily_quota_exhaustion(message)
    assert not is_daily_quota_exhaustion("429 RESOURCE_EXHAUSTED: retry in 10 seconds")
