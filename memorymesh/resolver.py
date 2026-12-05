"""Pure, deterministic memory-resolution rules (no DB, LLM, or clock)."""
from __future__ import annotations

from datetime import datetime

from .config import (
    MATERIAL_RELIABILITY_GAP,
    MIN_EXTRACTION_CONFIDENCE,
    MIN_SOURCE_RELIABILITY,
    REASON_CONFIDENCE,
)
from .schemas import Decision, ExtractedFact, Memory, Source
from .temporal import parse_partial_date


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def compare_context(a: dict, b: dict) -> str:
    """Return same, different, or unclear using the SPEC's scope semantics."""
    aa = {str(k).casefold(): str(v).casefold() for k, v in (a or {}).items()}
    bb = {str(k).casefold(): str(v).casefold() for k, v in (b or {}).items()}
    if aa == bb:
        return "same"
    shared = set(aa) & set(bb)
    if any(aa[k] != bb[k] for k in shared):
        return "different"
    return "unclear"


def _decision(operation: str, reason: str, explanation: str, targets=None,
              clarification: bool = False, status=None, new_valid_to=None,
              new_valid_from=None, new_precision=None) -> Decision:
    return Decision(
        operation=operation,
        target_memory_ids=list(targets or []),
        reason_code=reason,
        explanation=explanation,
        resolution_confidence=REASON_CONFIDENCE.get(reason, 0.5),
        requires_clarification=clarification,
        new_memory_status=status,
        new_valid_to=new_valid_to,
        new_valid_from=new_valid_from,
        new_valid_from_precision=new_precision,
        decided_by="RULES",
    )


def _current(memories: list[Memory]) -> list[Memory]:
    return [m for m in memories if m.status in {"ACTIVE", "DISPUTED"} and m.valid_to is None]


def _ordered_by_recorded(memories: list[Memory]) -> list[Memory]:
    return sorted(memories, key=lambda m: m.recorded_at, reverse=True)


def decide(fact: ExtractedFact, candidates: list[Memory], source: Source) -> Decision:
    """Resolve a fact using ordered policy rules. This function is intentionally pure."""
    # Gates: reject early, including when there are no candidate memories.
    if not fact.subject.strip() or not fact.predicate.strip() or not fact.value.strip():
        return _decision("REJECT", "INCOMPLETE_FACT", "Subject, predicate, or value is missing.")
    if fact.extraction_confidence < MIN_EXTRACTION_CONFIDENCE:
        return _decision("REJECT", "LOW_CONFIDENCE_EXTRACTION", "The extracted fact is below the minimum confidence threshold.")
    if fact.certainty in {"hedged", "hearsay"}:
        return _decision("REJECT", "UNSUPPORTED_HEDGED", "The statement is hedged or hearsay and is not stored as an accepted fact.")
    if source.reliability < MIN_SOURCE_RELIABILITY:
        return _decision("REJECT", "UNRELIABLE_SOURCE", "The source reliability is below the minimum threshold.")

    if not candidates:
        return _decision("ADD", "NO_RELATED_MEMORY", "No related memory exists; create a new memory.", status="ACTIVE")

    scopes = [(m, compare_context(fact.context, m.context)) for m in candidates]
    same_scope = [m for m, scope in scopes if scope == "same"]
    unclear_scope = [m for m, scope in scopes if scope == "unclear"]

    # If any exact-scope candidates exist, resolve against those first.
    if not same_scope:
        if unclear_scope:
            # Prefer a same-value match for a safe directional refinement.
            equal = [m for m in unclear_scope if _norm(m.value) == _norm(fact.value)]
            if equal:
                # Context refinement is directional: only a more-specific incoming
                # fact can enrich a less-specific stored fact. A less-specific incoming
                # statement must not be attached as evidence for a scoped memory.
                refinable = [m for m in equal if set(m.context).issubset(set(fact.context))]
                if refinable:
                    target = _ordered_by_recorded(refinable)[0]
                    return _decision("MODIFY", "CONTEXT_REFINEMENT",
                                     "The value matches a less-specific memory; add the newly supplied context while preserving its prior version.",
                                     [target.memory_id])
                return _decision("COEXIST", "LESS_SPECIFIC_SCOPE",
                                 "The incoming fact is less specific than the stored memory; keep it separate rather than treating it as confirmation of the narrower scope.",
                                 [m.memory_id for m in equal], status="ACTIVE")
            return _decision("COEXIST", "SCOPE_AMBIGUOUS",
                             "The incoming scope is incomplete or does not match the existing scope; the conflicting facts are preserved and clarification is required.",
                             [m.memory_id for m in unclear_scope], True, "DISPUTED")
        return _decision("COEXIST", "DIFFERENT_CONTEXT",
                         "The memories belong to different contexts and can coexist.",
                         [m.memory_id for m, scope in scopes if scope == "different"],
                         status="ACTIVE")

    # Same-scope rules only inspect the exact-scope candidate set.
    current = _current(same_scope)

    # D1: exact value duplicate or date precision enrichment.
    equal_current = [m for m in current if _norm(m.value) == _norm(fact.value)]
    if equal_current:
        target = _ordered_by_recorded(equal_current)[0]
        if target.valid_from is None and fact.valid_from is not None:
            return _decision("MODIFY", "ADDS_PRECISION",
                             "The value is unchanged, but the incoming fact adds a valid-from date.",
                             [target.memory_id])
        return _decision("REJECT", "DUPLICATE",
                         "This fact is already stored; merge the new source as supporting provenance.",
                         [target.memory_id])

    # D2: explicit correction. Never choose arbitrarily among multiple active conflicts.
    if fact.intent == "correction":
        if len(current) == 1:
            return _decision("MODIFY", "EXPLICIT_CORRECTION",
                             "The user explicitly corrected the single current same-scope memory; preserve its previous version.",
                             [current[0].memory_id])
        if len(current) > 1:
            return _decision("COEXIST", "AMBIGUOUS_CORRECTION_TARGET",
                             "Several conflicting current memories exist, and the correction does not identify which one is wrong.",
                             [m.memory_id for m in current], True, "DISPUTED")
        # No current record: proceed to dated/undated handling below.

    # D3: dated incoming fact.
    if fact.valid_from:
        incoming_date = parse_partial_date(fact.valid_from)
        dated = [(m, parse_partial_date(m.valid_from)) for m in same_scope if m.valid_from]
        unknown_open = [m for m in same_scope if m.valid_from is None and m.valid_to is None]
        if unknown_open and not dated:
            return _decision("COEXIST", "UNKNOWN_START_BACKFILL_AMBIGUITY",
                             "A current same-scope memory has an unknown start date, so the incoming dated value cannot safely be ordered against it.",
                             [m.memory_id for m in unknown_open], True, "DISPUTED")

        if dated:
            earliest = min(d for _, d in dated)
            if incoming_date < earliest:
                if unknown_open:
                    return _decision("COEXIST", "UNKNOWN_START_BACKFILL_AMBIGUITY",
                                     "A stored same-scope memory has an unknown start date, so an earlier backfill could overlap it.",
                                     [m.memory_id for m in unknown_open], True, "DISPUTED")
                earliest_iso = min(m.valid_from for m, _ in dated)
                return _decision("COEXIST", "HISTORICAL_BACKFILL",
                                 "The incoming fact predates all known same-scope memories; store it as historical.",
                                 [m.memory_id for m, _ in dated], status="HISTORICAL", new_valid_to=earliest_iso)

        if not current:
            return _decision("ADD", "NO_CURRENT_MEMORY",
                             "Related records exist, but none is current; add this as a new active memory.", status="ACTIVE")

        known_current_dates = [parse_partial_date(m.valid_from) for m in current if m.valid_from]
        known_all_dates = sorted({d for _, d in dated})
        if incoming_date in known_current_dates or any(
            left < incoming_date < right for left, right in zip(known_all_dates, known_all_dates[1:])
        ):
            return _decision("COEXIST", "OVERLAPPING_CONFLICT",
                             "The incoming fact overlaps an existing validity period; preserve both as disputed pending clarification.",
                             [m.memory_id for m in current], True, "DISPUTED")

        latest = max(current, key=lambda m: parse_partial_date(m.valid_from) or parse_partial_date("0001-01-01"))
        if source.reliability < latest.source_reliability - MATERIAL_RELIABILITY_GAP:
            return _decision("COEXIST", "LOWER_RELIABILITY_UPDATE",
                             "The later-dated claim comes from a materially less reliable source; retain both pending confirmation.",
                             [m.memory_id for m in current], True, "DISPUTED")
        return _decision("REPLACE", "EXPLICIT_TEMPORAL_UPDATE",
                         "The new fact has a later valid-from date in the same entity, predicate, and context.",
                         [m.memory_id for m in current], status="ACTIVE")

    # D4: undated incoming fact.
    if fact.change_signal:
        latest = _ordered_by_recorded(current)[0] if current else None
        if latest and source.reliability < latest.source_reliability - MATERIAL_RELIABILITY_GAP:
            return _decision("COEXIST", "LOWER_RELIABILITY_UNDATED_UPDATE",
                             "The undated update is materially less reliable than the current memory; retain both for clarification.",
                             [m.memory_id for m in current], True, "DISPUTED")
        recorded_date = source.recorded_at[:10]
        if latest:
            return _decision("REPLACE", "UPDATE_UNDATED",
                             "The statement explicitly signals a change but gives no valid date; recording date is used as an estimated boundary.",
                             [m.memory_id for m in current], status="ACTIVE",
                             new_valid_from=recorded_date, new_precision="estimated")
        return _decision("ADD", "NO_CURRENT_MEMORY", "The change signal has no current same-scope memory to replace.", status="ACTIVE")

    return _decision("COEXIST", "CONFLICTING_CLAIMS",
                     "The value conflicts with current information but provides no date or explicit change signal; preserve both and request clarification.",
                     [m.memory_id for m in current], True, "DISPUTED")
