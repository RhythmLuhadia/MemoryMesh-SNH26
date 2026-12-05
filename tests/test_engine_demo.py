from memorymesh.demo_data import DEMO_STORYLINE
from memorymesh.engine import MemoryMeshEngine
from memorymesh.llm import FakeLLM


def extracted(subject, predicate, value, context=None, valid_from=None, precision="unknown",
              certainty="asserted", intent="statement", change_signal=False, depends_on=None,
              excerpt=None, confidence=0.95):
    return {
        "subject": subject, "predicate": predicate, "value": value,
        "context": context or {}, "valid_from": valid_from,
        "valid_from_precision": precision, "valid_to": None,
        "certainty": certainty, "intent": intent, "change_signal": change_signal,
        "depends_on": depends_on or [],
        "source_excerpt": excerpt or f"{subject}: {value}",
        "extraction_confidence": confidence,
    }


def test_demo_storyline_and_nine_questions(db_path):
    responses = [
        {"facts": [extracted("Server A", "runtime_version", "Python 3.10", {"environment":"production"}, "2026-01", "month")]},
        {"facts": [extracted("Payment Service", "deployment", "deployed on Server A", depends_on=[
            {"subject":"Server A", "predicate":"runtime_version", "context":{"environment":"production"}}
        ])]},
        {"facts": [extracted("Server A", "runtime_version", "Python 3.12", {"environment":"production"}, "2026-03", "month", change_signal=True)]},
        {"facts": [extracted("Server A", "runtime_version", "Python 3.11", {"environment":"staging"})]},
        {"facts": [extracted("Server A", "location", "Mumbai")]},
        {"facts": [extracted("Server A", "location", "Mumbai Data Centre 2", intent="correction")]},
        {"facts": [extracted("Server B", "runtime_version", "Python 3.9")]},
        {"facts": [extracted("Server B", "runtime_version", "Python 3.11")]},
        {"facts": [extracted("Server A", "runtime_version", "Python 3.14", certainty="hearsay", change_signal=True)]},
        {"facts": [extracted("Server A", "runtime_version", "Python 3.12", {"environment":"production"}, "2026-03", "month")]},
        {"facts": [extracted("Server A", "runtime_version", "Python 3.9", {"environment":"production"}, "2025", "year")]},
    ]
    fake = FakeLLM({"extract_facts": responses})
    engine = MemoryMeshEngine(db_path, fake, fixed_now="2026-12-06")
    operations = []
    for item in DEMO_STORYLINE:
        result = engine.ingest(item["text"], item["source_type"], recorded_at="2026-12-06T10:00:00+00:00")
        operations.append((result[0]["operation"], result[0]["reason_code"]))

    assert operations == [
        ("ADD", "NO_RELATED_MEMORY"),
        ("ADD", "NO_RELATED_MEMORY"),
        ("REPLACE", "EXPLICIT_TEMPORAL_UPDATE"),
        ("COEXIST", "DIFFERENT_CONTEXT"),
        ("ADD", "NO_RELATED_MEMORY"),
        ("MODIFY", "EXPLICIT_CORRECTION"),
        ("ADD", "NO_RELATED_MEMORY"),
        ("COEXIST", "CONFLICTING_CLAIMS"),
        ("REJECT", "UNSUPPORTED_HEDGED"),
        ("REJECT", "DUPLICATE"),
        ("COEXIST", "HISTORICAL_BACKFILL"),
    ]

    q1 = engine.ask("What Python version does Server A run in production now?")
    assert q1.status == "CURRENT" and q1.memories[0].value == "Python 3.12"
    q2 = engine.ask("What Python version did Server A run in production in February 2026?")
    assert q2.status == "HISTORICAL" and any(m.value == "Python 3.10" for m in q2.memories)
    q3 = engine.ask("What Python version does Server A run in staging?")
    assert q3.status == "CURRENT" and q3.memories[0].value == "Python 3.11"
    q4 = engine.ask("What Python version does Server B run?")
    assert q4.status == "DISPUTED" and len(q4.memories) == 2
    q5 = engine.ask("Where is Server A located?")
    assert q5.status == "CURRENT" and q5.memories[0].value == "Mumbai Data Centre 2"
    q6 = engine.ask("How much disk space does Server A have?")
    assert q6.status == "UNKNOWN"
    q7 = engine.ask("What Python version did Server A run in production in 2025?")
    assert q7.status == "HISTORICAL" and any(m.value == "Python 3.9" for m in q7.memories)
    q8 = engine.ask("Which memories need review?")
    assert q8.status == "NEEDS_REVIEW" and "M002" in q8.text
    q9 = engine.ask("What Python version did Server A run in production in 2024?")
    assert q9.status == "UNKNOWN"


def test_replay_cache_miss_is_not_silently_stored_as_rejection(db_path):
    from memorymesh.llm import FakeLLM, CacheMiss
    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    try:
        engine.ingest("A fact that is not cached", "user_statement")
    except CacheMiss:
        pass
    else:
        raise AssertionError("Replay cache miss must be visible to the caller")


def test_natural_language_month_from_query_llm_retrieves_historical_memory(db_path):
    """LLM parsers may emit 'February 2026' instead of canonical 2026-02."""
    from memorymesh.llm import FakeLLM

    def fact_payload(value, valid_from, change_signal=False):
        return {
            "subject": "Server A",
            "predicate": "runtime_version",
            "value": value,
            "context": {"environment": "production"},
            "valid_from": valid_from,
            "valid_from_precision": "month",
            "valid_to": None,
            "certainty": "asserted",
            "intent": "statement",
            "change_signal": change_signal,
            "depends_on": [],
            "source_excerpt": f"Server A production runtime is {value}",
            "extraction_confidence": 0.95,
        }

    llm = FakeLLM({
        "extract_facts": [
            {"facts": [fact_payload("Python 3.10", "2026-01")]},
            {"facts": [fact_payload("Python 3.12", "2026-03", change_signal=True)]},
        ],
        "parse_question": {
            "entity": "Server A",
            "predicate": "runtime_version",
            "context": {"environment": "production"},
            "mode": "as_of",
            "as_of": "February 2026",
        },
    })
    engine = MemoryMeshEngine(db_path, llm, fixed_now="2026-12-06")
    engine.ingest("Server A ran Python 3.10 in production since January 2026.")
    engine.ingest("Server A production migrated to Python 3.12 in March 2026.")

    answer = engine.ask("What Python version did Server A run in production in February 2026?")
    assert answer.status == "HISTORICAL"
    assert any(memory.value == "Python 3.10" for memory in answer.memories)


def test_demo_dependency_uses_curated_fixture_when_replay_cache_misses(db_path):
    from memorymesh.llm import CacheMiss
    from memorymesh.demo_data import DEMO_STORYLINE
    from memorymesh.database import connect

    class SelectiveLLM:
        def generate_json(self, purpose, system, prompt, schema, generation_config=None):
            if "Since January 2026" in prompt:
                return {"facts": [extracted(
                    "Server A", "runs", "Python 3.10", {"environment": "production"},
                    "2026-01", "month"
                )]}
            if "depends on Server A's production Python runtime" in prompt:
                raise CacheMiss("No cached D02 extraction")
            if "migrated to Python 3.12" in prompt:
                return {"facts": [extracted(
                    "Server A", "runtime_version", "Python 3.12", {"environment": "production"},
                    "2026-03", "month", change_signal=True
                )]}
            raise CacheMiss("Unexpected test prompt")

    engine = MemoryMeshEngine(db_path, SelectiveLLM(), fixed_now="2026-12-06")
    d01 = DEMO_STORYLINE[0]
    d02 = DEMO_STORYLINE[1]
    d03 = DEMO_STORYLINE[2]
    r1 = engine.ingest(d01["text"], d01["source_type"], fallback_facts=d01.get("fallback_facts"))
    r2 = engine.ingest(d02["text"], d02["source_type"], fallback_facts=d02["fallback_facts"])
    r3 = engine.ingest(d03["text"], d03["source_type"], fallback_facts=d03.get("fallback_facts"))

    assert r1[0]["operation"] == "ADD"
    assert r2[0]["operation"] == "ADD"
    assert r2[0]["extraction_mode"] == "curated_demo_fixture"
    assert r3[0]["operation"] == "REPLACE"
    with connect(db_path) as conn:
        payment = conn.execute("SELECT memory_id,needs_review FROM memories WHERE value='deployed on Server A'").fetchone()
        assert payment["memory_id"] == "M002"
        assert payment["needs_review"] == 1
        edge = conn.execute(
            "SELECT COUNT(*) FROM relations WHERE from_memory='M002' AND to_memory='M001' AND rel_type='DEPENDS_ON'"
        ).fetchone()[0]
        assert edge == 1


def test_runtime_and_location_query_aliases_match_stored_predicates(db_path):
    from memorymesh.database import connect
    from memorymesh.resolver import decide
    from memorymesh.store import apply
    from tests.helpers import fact, source
    from memorymesh.qa import parse_question

    with connect(db_path) as conn:
        for f in [
            fact(subject="Server B", predicate="runs", value="Python 3.9"),
            fact(subject="Server B", predicate="runs", value="Python 3.11"),
            fact(subject="Server A", predicate="located_in", value="Mumbai Data Centre 2"),
        ]:
            src = source()
            apply(conn, decide(f, [], src), f, src)

        runtime_query = parse_question(
            "What Python version does Server B run?", known_predicates=["runs", "located_in"]
        )
        location_query = parse_question(
            "Where is Server A located?", known_predicates=["runs", "located_in"]
        )
        assert runtime_query.predicate == "runs"
        assert location_query.predicate == "located_in"


def test_llm_query_predicate_alias_is_normalized_to_stored_predicate():
    from memorymesh.qa import parse_question
    from memorymesh.llm import FakeLLM
    fake = FakeLLM({"parse_question": {
        "entity": "Server A", "predicate": "runtime_version", "context": {},
        "mode": "current", "as_of": None
    }})
    parsed = parse_question(
        "What Python version does Server A run?", llm=fake, known_predicates=["runs"]
    )
    assert parsed.predicate == "runs"


def test_qa_retrieves_runtime_location_and_disputed_records_when_predicates_are_canonical(db_path):
    from memorymesh.database import connect
    from memorymesh.engine import MemoryMeshEngine
    from memorymesh.llm import FakeLLM
    from memorymesh.resolver import decide
    from memorymesh.schemas import Decision
    from memorymesh.store import apply, fetch_candidates
    from tests.helpers import fact, source

    engine = MemoryMeshEngine(db_path, FakeLLM({}), fixed_now="2026-12-06")
    with connect(db_path) as conn:
        # Two competing Server B claims become disputed.
        first = fact(subject="Server B", predicate="runs", value="Python 3.9", valid_from=None,
                     context={}, change_signal=False)
        src1 = source()
        apply(conn, decide(first, [], src1), first, src1)
        second = fact(subject="Server B", predicate="runs", value="Python 3.11", valid_from=None,
                      context={}, change_signal=False)
        src2 = source()
        candidates = fetch_candidates(conn, "Server B", "runs")
        apply(conn, decide(second, candidates, src2), second, src2)

        location = fact(subject="Server A", predicate="located_in", value="Mumbai Data Centre 2",
                        valid_from=None, context={}, change_signal=False)
        src3 = source()
        apply(conn, decide(location, [], src3), location, src3)

        historical = fact(subject="Server A", predicate="runs", value="Python 3.9",
                          context={"environment": "production"}, valid_from="2025", change_signal=False)
        src4 = source()
        historical_decision = Decision(
            operation="COEXIST", reason_code="HISTORICAL_BACKFILL",
            explanation="Seed an explicitly historical test record.", target_memory_ids=[],
            resolution_confidence=0.75, new_memory_status="HISTORICAL", new_valid_to="2026-01"
        )
        apply(conn, historical_decision, historical, src4)

    q4 = engine.ask("What Python version does Server B run?", use_llm=False)
    q5 = engine.ask("Where is Server A located?", use_llm=False)
    q7 = engine.ask("What Python version did Server A run in production in 2025?", use_llm=False)
    assert q4.status == "DISPUTED" and len(q4.memories) == 2
    assert q5.status == "CURRENT" and q5.memories[0].value == "Mumbai Data Centre 2"
    assert q7.status == "HISTORICAL" and q7.memories[0].value == "Python 3.9"


def test_every_fixed_demo_statement_has_an_explicit_curated_fallback():
    """The full synthetic storyline must be reproducible without Gemini quota."""
    assert [item["id"] for item in DEMO_STORYLINE] == [f"D{i:02d}" for i in range(1, 12)]
    assert all(item.get("fallback_facts") for item in DEMO_STORYLINE)
    assert all(fact.get("source_excerpt") for item in DEMO_STORYLINE
               for fact in item["fallback_facts"])


def test_cli_switches_to_fixtures_after_first_replay_cache_miss(tmp_path, monkeypatch):
    """Once a fixed demo cache/API miss occurs, remaining demo facts use fixtures."""
    import json
    from memorymesh import cli
    from memorymesh.llm import CacheMiss
    from memorymesh.evaluation import score_answers

    class AlwaysMissingCache:
        def __init__(self):
            self.calls = 0

        def generate_json(self, *args, **kwargs):
            self.calls += 1
            raise CacheMiss("No cached response in test")

    fake = AlwaysMissingCache()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "DB_PATH", data_dir / "memorymesh.db")
    monkeypatch.setattr(cli, "CACHE_PATH", data_dir / "llm_cache.jsonl")
    monkeypatch.setattr(cli, "_client", lambda mode: fake)

    engine = cli._run_storyline("replay", reset=True)

    # Only the first extraction attempted the missing cache. The remaining ten
    # statements were ingested from their explicitly authored demo fixtures.
    assert fake.calls == 1
    metadata = json.loads((data_dir / "demo_run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["fixture_fallback_ids"] == [f"D{i:02d}" for i in range(1, 12)]
    assert metadata["quota_or_cache_fallback_activated"] is True

    results = score_answers(engine)
    assert results["demo_decision_actual_count"] == 11
    assert results["demo_decision_correct"] == 11
    assert results["memorymesh_correct"] == 9
    assert results["memorymesh_question_accuracy"] == 1.0
    assert results["curated_demo_fixture_ids"] == [f"D{i:02d}" for i in range(1, 12)]
