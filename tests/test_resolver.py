from memorymesh.resolver import decide, compare_context
from memorymesh.schemas import DependsOn
from tests.helpers import fact, source, memory


def test_compare_context():
    assert compare_context({}, {}) == "same"
    assert compare_context({"environment":"production"}, {"environment":"PRODUCTION"}) == "same"
    assert compare_context({"environment":"production"}, {"environment":"staging"}) == "different"
    assert compare_context({}, {"environment":"production"}) == "unclear"


def test_r01_first_fact_add():
    d = decide(fact(), [], source())
    assert (d.operation, d.reason_code) == ("ADD", "NO_RELATED_MEMORY")


def test_r02_temporal_update_replace():
    d = decide(fact(value="Python 3.12", valid_from="2026-03"), [memory()], source())
    assert (d.operation, d.reason_code) == ("REPLACE", "EXPLICIT_TEMPORAL_UPDATE")


def test_r03_explicit_correction_modify():
    d = decide(fact(value="Mumbai DC 2", subject="Server A", predicate="location", valid_from=None,
                    intent="correction", change_signal=False),
               [memory(value="Mumbai", predicate="location", valid_from=None)], source())
    assert (d.operation, d.reason_code) == ("MODIFY", "EXPLICIT_CORRECTION")


def test_r04_different_context_coexists():
    d = decide(fact(context={"environment":"staging"}),
               [memory(context={"environment":"production"})], source())
    assert (d.operation, d.reason_code, d.new_memory_status) == ("COEXIST", "DIFFERENT_CONTEXT", "ACTIVE")


def test_r05_context_refinement_same_value():
    d = decide(fact(value="Python 3.10", context={"environment":"production"}),
               [memory(context={})], source())
    assert (d.operation, d.reason_code) == ("MODIFY", "CONTEXT_REFINEMENT")


def test_r06_ambiguous_scope_conflict():
    d = decide(fact(value="Python 3.12", context={"environment":"production"}),
               [memory(value="Python 3.10", context={})], source())
    assert (d.operation, d.reason_code, d.requires_clarification) == ("COEXIST", "SCOPE_AMBIGUOUS", True)


def test_r07_duplicate_reject():
    d = decide(fact(value="Python 3.10", valid_from="2026-01"), [memory()], source())
    assert (d.operation, d.reason_code) == ("REJECT", "DUPLICATE")


def test_r08_adds_date_precision():
    old = memory(value="Python 3.10", valid_from=None)
    d = decide(fact(value="Python 3.10", valid_from="2026-03"), [old], source())
    assert (d.operation, d.reason_code) == ("MODIFY", "ADDS_PRECISION")


def test_r09_hedged_rejected_even_on_empty_store():
    d = decide(fact(certainty="hedged"), [], source())
    assert (d.operation, d.reason_code) == ("REJECT", "UNSUPPORTED_HEDGED")


def test_r10_low_extraction_confidence_rejected():
    d = decide(fact(confidence=0.3), [], source())
    assert (d.operation, d.reason_code) == ("REJECT", "LOW_CONFIDENCE_EXTRACTION")


def test_r11_unreliable_source_rejected():
    d = decide(fact(), [], source(reliability=0.25, source_type="rumor"))
    assert (d.operation, d.reason_code) == ("REJECT", "UNRELIABLE_SOURCE")


def test_r12_historical_backfill():
    d = decide(fact(value="Python 3.9", valid_from="2025"), [memory()], source())
    assert (d.operation, d.reason_code, d.new_memory_status, d.new_valid_to) == (
        "COEXIST", "HISTORICAL_BACKFILL", "HISTORICAL", "2026-01")


def test_r13_overlapping_start_disputed():
    d = decide(fact(value="Python 3.11", valid_from="2026-01"), [memory()], source())
    assert (d.operation, d.reason_code, d.new_memory_status) == ("COEXIST", "OVERLAPPING_CONFLICT", "DISPUTED")


def test_r14_lower_reliability_later_update_disputed():
    d = decide(fact(value="Python 3.12", valid_from="2026-03"),
               [memory(reliability=0.95)], source(reliability=0.60, source_type="third_party"))
    assert (d.operation, d.reason_code) == ("COEXIST", "LOWER_RELIABILITY_UPDATE")


def test_r15_undated_explicit_change_replace_estimated_date():
    d = decide(fact(valid_from=None, change_signal=True), [memory(valid_from=None)], source())
    assert (d.operation, d.reason_code, d.new_valid_from_precision) == ("REPLACE", "UPDATE_UNDATED", "estimated")


def test_r16_undated_no_change_signal_conflict():
    d = decide(fact(valid_from=None, change_signal=False), [memory(valid_from=None)], source())
    assert (d.operation, d.reason_code, d.requires_clarification) == ("COEXIST", "CONFLICTING_CLAIMS", True)


def test_r17_only_historical_records_add():
    d = decide(fact(value="Python 3.12", valid_from="2026-03"),
               [memory(status="HISTORICAL", valid_to="2026-01")], source())
    assert (d.operation, d.reason_code) == ("ADD", "NO_CURRENT_MEMORY")


def test_r20_unscoped_new_fact_does_not_inherit_production_scope():
    d = decide(fact(value="Python 3.11", context={}, valid_from=None, change_signal=False),
               [memory(context={"environment":"production"}, valid_from=None)], source())
    assert d.operation == "COEXIST"
    assert d.requires_clarification is True


def test_r21_ambiguous_correction_with_multiple_conflicts():
    candidates = [memory("M001", "Python 3.9"), memory("M002", "Python 3.11", recorded_at="2026-02-01T00:00:00+00:00")]
    d = decide(fact(value="Python 3.12", intent="correction", valid_from=None, change_signal=False), candidates, source())
    assert (d.operation, d.reason_code, d.requires_clarification) == (
        "COEXIST", "AMBIGUOUS_CORRECTION_TARGET", True)


def test_r22_unknown_start_blocks_automatic_backfill():
    d = decide(fact(value="Python 3.9", valid_from="2025"),
               [memory(valid_from=None)], source())
    assert (d.operation, d.reason_code, d.requires_clarification) == (
        "COEXIST", "UNKNOWN_START_BACKFILL_AMBIGUITY", True)


def test_r23_low_reliability_undated_update_disputed():
    d = decide(fact(valid_from=None, change_signal=True), [memory(valid_from=None, reliability=0.95)],
               source(reliability=0.60, source_type="third_party"))
    assert (d.operation, d.reason_code) == ("COEXIST", "LOWER_RELIABILITY_UNDATED_UPDATE")


def test_unscoped_same_value_is_not_attached_to_scoped_memory():
    d = decide(fact(value="Python 3.10", context={}, valid_from=None, change_signal=False),
               [memory(value="Python 3.10", context={"environment":"production"}, valid_from=None)], source())
    assert (d.operation, d.reason_code) == ("COEXIST", "LESS_SPECIFIC_SCOPE")
