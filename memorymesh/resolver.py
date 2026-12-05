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
from .contexts import compare_context as _compare_context


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def compare_context(a: dict, b: dict) -> str:
    """Compatibility wrapper for the shared case-insensitive scope comparator."""
    return _compare_context(a, b)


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
        if len(current) == 1 and current[0].status == "ACTIVE":
            return _decision("MODIFY", "EXPLICIT_CORRECTION",
                             "The user explicitly corrected the single current same-scope memory; preserve its previous version.",
                             [current[0].memory_id])
        if current:
            return _decision("COEXIST", "AMBIGUOUS_CORRECTION_TARGET",
                             "The correction cannot safely resolve an already disputed or multiply conflicting current memory without clarification.",
                             [m.memory_id for m in current], True, "DISPUTED")
        # No current record: proceed to dated/undated handling below.

    # D3: dated incoming fact. Compare against the complete same-scope timeline,
    # not only current records; a late-arriving fact must never close a newer
    # interval at an earlier date.
    if fact.valid_from:
        incoming_date = parse_partial_date(fact.valid_from)
        dated = [(m, parse_partial_date(m.valid_from)) for m in same_scope if m.valid_from]
        unknown_open = [m for m in same_scope if m.valid_from is None and m.valid_to is None]

        # Same start boundary: exact same value is additional evidence; a
        # different value is a historical conflict, not a replacement.
        same_start = [(m, d) for m, d in dated if d == incoming_date]
        if same_start:
            same_value = [m for m, _ in same_start if _norm(m.value) == _norm(fact.value)]
            if same_value:
                target = _ordered_by_recorded(same_value)[0]
                return _decision("REJECT", "DUPLICATE",
                                 "The same value already exists at this validity boundary; merge the new source as supporting provenance.",
                                 [target.memory_id])
            return _decision("COEXIST", "OVERLAPPING_CONFLICT",
                             "A different value already exists at this exact validity boundary; preserve both claims for clarification.",
                             [m.memory_id for m, _ in same_start], True, "DISPUTED")

        # Any open-ended memory with unknown start prevents a safe timeline order.
        if unknown_open:
            return _decision("COEXIST", "UNKNOWN_START_BACKFILL_AMBIGUITY",
                             "A current same-scope memory has an unknown start date, so the incoming dated value cannot safely be ordered against it.",
                             [m.memory_id for m in unknown_open], True, "DISPUTED")

        # A date inside a closed historical interval is a correction/conflict
        # within known history. Do not overwrite either historical or current facts.
        historical_overlaps = []
        for memory, start_date in dated:
            # Any closed same-scope interval represents occupied history,
            # regardless of its status label. Do not create a second fact
            # inside it merely because a legacy row has a non-HISTORICAL status.
            if memory.valid_to:
                end_date = parse_partial_date(memory.valid_to)
                if start_date <= incoming_date < end_date:
                    historical_overlaps.append(memory)
        if historical_overlaps:
            return _decision("COEXIST", "OVERLAPPING_CONFLICT",
                             "The incoming date falls inside an existing historical interval; preserve both claims pending clarification.",
                             [m.memory_id for m in historical_overlaps], True, "DISPUTED")

        if dated:
            earliest_date = min(d for _, d in dated)
            if incoming_date < earliest_date:
                earliest_iso = min((m.valid_from for m, _ in dated), key=parse_partial_date)
                return _decision("COEXIST", "HISTORICAL_BACKFILL",
                                 "The incoming fact predates all known same-scope memories; store it as historical.",
                                 [m.memory_id for m, _ in dated], status="HISTORICAL", new_valid_to=earliest_iso)

        if not current:
            # There is no open current fact. A new dated fact can be added, but
            # it should remain historical if it precedes any later known record.
            later_starts = [m.valid_from for m, d in dated if d > incoming_date]
            if later_starts:
                boundary = min(later_starts, key=parse_partial_date)
                return _decision("COEXIST", "HISTORICAL_GAP_BACKFILL",
                                 "The incoming fact fills a gap before a later known version and is stored as historical.",
                                 [m.memory_id for m, d in dated if d > incoming_date],
                                 status="HISTORICAL", new_valid_to=boundary)
            return _decision("ADD", "NO_CURRENT_MEMORY",
                             "Related records exist, but none is current; add this as a new active memory.", status="ACTIVE")

        # Multiple current candidates are already disputed; never arbitrarily
        # supersede one or more of them with a new dated statement.
        if len(current) > 1 or any(memory.status == "DISPUTED" for memory in current):
            return _decision("COEXIST", "AMBIGUOUS_TEMPORAL_TARGET",
                             "The current same-scope state is disputed or has several candidates; the dated update cannot safely resolve it without clarification.",
                             [m.memory_id for m in current], True, "DISPUTED")

        current_memory = current[0]
        current_start = parse_partial_date(current_memory.valid_from) if current_memory.valid_from else None
        if current_start is None:
            return _decision("COEXIST", "UNKNOWN_START_BACKFILL_AMBIGUITY",
                             "The current memory has no known start date, so a dated update cannot safely close it.",
                             [current_memory.memory_id], True, "DISPUTED")

        if incoming_date < current_start:
            # Incoming fact is earlier than current but not covered by a stored
            # historical interval: preserve it as a bounded historical gap.
            return _decision("COEXIST", "HISTORICAL_GAP_BACKFILL",
                             "The incoming fact predates the current version but does not overlap known historical memory; store it as a bounded historical interval.",
                             [current_memory.memory_id], status="HISTORICAL",
                             new_valid_to=current_memory.valid_from)

        latest = current_memory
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
        if latest and latest.status == "DISPUTED":
            return _decision("COEXIST", "AMBIGUOUS_CORRECTION_TARGET",
                             "An undated change cannot automatically resolve a disputed current memory; preserve the claim and request clarification.",
                             [m.memory_id for m in current], True, "DISPUTED")
        if latest and source.reliability < latest.source_reliability - MATERIAL_RELIABILITY_GAP:
            return _decision("COEXIST", "LOWER_RELIABILITY_UNDATED_UPDATE",
                             "The undated update is materially less reliable than the current memory; retain both for clarification.",
                             [m.memory_id for m in current], True, "DISPUTED")
        recorded_date = source.recorded_at[:10]
        if latest:
            # A source recorded before the current fact's known start cannot
            # safely be used as the replacement boundary. Keep both claims for
            # clarification instead of letting the store create an inverted
            # interval or silently backdate the current value.
            if latest.valid_from and parse_partial_date(recorded_date) <= parse_partial_date(latest.valid_from):
                return _decision("COEXIST", "UNDATED_UPDATE_PRECEDES_CURRENT_START",
                                 "The undated change was recorded on or before the current memory's known start date; preserve both claims because no safe replacement boundary is available.",
                                 [m.memory_id for m in current], True, "DISPUTED")
            return _decision("REPLACE", "UPDATE_UNDATED",
                             "The statement explicitly signals a change but gives no valid date; recording date is used as an estimated boundary.",
                             [m.memory_id for m in current], status="ACTIVE",
                             new_valid_from=recorded_date, new_precision="estimated")
        return _decision("ADD", "NO_CURRENT_MEMORY", "The change signal has no current same-scope memory to replace.", status="ACTIVE")

    return _decision("COEXIST", "CONFLICTING_CLAIMS",
                     "The value conflicts with current information but provides no date or explicit change signal; preserve both and request clarification.",
                     [m.memory_id for m in current], True, "DISPUTED")
