import json
from memorymesh.extraction import extract_facts, ExtractionError
from memorymesh.llm import FakeLLM, CacheMiss, LLMClient


def _fact_json(**overrides):
    value = {
        "subject": "Server A", "predicate": "runtime_version", "value": "Python 3.12",
        "context": {"environment": "production"}, "valid_from": "2026-03",
        "valid_from_precision": "month", "valid_to": None, "certainty": "asserted",
        "intent": "statement", "change_signal": True, "depends_on": [],
        "source_excerpt": "migrated to Python 3.12", "extraction_confidence": 0.95,
    }
    value.update(overrides)
    return value


def test_extraction_uses_fake_llm_and_validates_json():
    fake = FakeLLM({"extract_facts": {"facts": [_fact_json()]}})
    facts = extract_facts("Server A migrated to Python 3.12 in March 2026.", "user_statement",
                          "2026-12-06", [], [], fake)
    assert len(facts) == 1
    assert facts[0].value == "Python 3.12"
    assert fake.calls[0]["purpose"] == "extract_facts"


def test_extraction_retries_once_on_invalid_schema():
    fake = FakeLLM({"extract_facts": {"facts": [{"bad": "shape"}]},
                    "extract_facts_retry": {"facts": [_fact_json()]}})
    facts = extract_facts("Server A migrated.", "user_statement", "2026-12-06", [], [], fake)
    assert facts[0].subject == "Server A"
    assert len(fake.calls) == 2


def test_replay_cache_miss_is_clear(tmp_path):
    client = LLMClient(mode="replay", cache_path=tmp_path / "cache.jsonl")
    try:
        client.generate_json("purpose", "system", "prompt", {"type":"OBJECT"})
    except CacheMiss as exc:
        assert "No cached response" in str(exc)
    else:
        raise AssertionError("Expected CacheMiss")


def test_cache_key_changes_when_schema_changes(tmp_path):
    client = LLMClient(model="model-x", mode="replay", cache_path=tmp_path / "cache.jsonl")
    one = client._key("p", "s", "q", {"type":"OBJECT"}, {"temperature":0})
    two = client._key("p", "s", "q", {"type":"ARRAY"}, {"temperature":0})
    three = client._key("p", "s", "q", {"type":"OBJECT"}, {"temperature":1})
    assert len({one, two, three}) == 3


def test_extraction_normalizes_dependency_predicate_to_existing_store_name():
    payload = _fact_json(
        subject="Payment Service",
        predicate="deployment",
        value="deployed on Server A",
        depends_on=[{"subject": "Server A", "predicate": "runtime_version",
                     "context": {"environment": "production"}}],
    )
    fake = FakeLLM({"extract_facts": {"facts": [payload]}})
    facts = extract_facts(
        "The Payment Service depends on Server A's production Python runtime.",
        "user_statement", "2026-12-06", ["runs"], ["Server A"], fake
    )
    assert facts[0].depends_on[0].predicate == "runs"
