"""LLM-assisted extraction of atomic facts."""
from __future__ import annotations

from typing import Any
from pydantic import ValidationError

from .schemas import DependsOn, ExtractedFact, FactBatch
from .llm import LLMResponseError, is_daily_quota_exhaustion
from .predicate_utils import canonical_predicate

EXTRACTION_SYSTEM = """You extract atomic facts from user text for a memory system. Return only schema-compliant JSON. Never invent a value, date, entity, environment, or scope. Use null for unknown dates. Preserve the source wording in source_excerpt. A hedge such as might/maybe/possibly is certainty=hedged; hearsay such as I heard/someone said is certainty=hearsay. Use intent=correction only when the speaker explicitly says earlier information was wrong. Set change_signal=true for explicit change language such as migrated, moved, upgraded, switched, now, or no longer. Put environment, location, and scope into context. Identify explicit dependencies."""

EXTRACTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "facts": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {
                "subject": {"type": "STRING"}, "predicate": {"type": "STRING"},
                "value": {"type": "STRING"}, "context": {"type": "OBJECT", "additionalProperties": {"type": "STRING"}},
                "valid_from": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
                "valid_from_precision": {"type": "STRING", "enum": ["year", "month", "day", "unknown"]},
                "valid_to": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
                "certainty": {"type": "STRING", "enum": ["asserted", "hedged", "hearsay"]},
                "intent": {"type": "STRING", "enum": ["statement", "correction"]},
                "change_signal": {"type": "BOOLEAN"},
                "depends_on": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                    "subject": {"type": "STRING"}, "predicate": {"type": "STRING"},
                    "context": {"type": "OBJECT", "additionalProperties": {"type": "STRING"}}
                }, "required": ["subject", "predicate"]}},
                "source_excerpt": {"type": "STRING"},
                "extraction_confidence": {"type": "NUMBER"}
            },
            "required": ["subject", "predicate", "value", "context", "valid_from", "valid_from_precision", "valid_to", "certainty", "intent", "change_signal", "depends_on", "source_excerpt", "extraction_confidence"]
        }}
    }, "required": ["facts"]
}


class ExtractionError(RuntimeError):
    pass


def extract_facts(text: str, source_type: str, now: str, known_predicates: list[str],
                  known_entities: list[str], llm) -> list[ExtractedFact]:
    prompt = (
        f"Recorded date: {now}\nSource type: {source_type}\n"
        f"Known entities: {known_entities}\nKnown predicates: {known_predicates}\n"
        "Reuse known names/predicates when meaning is the same. Unknown valid dates must be null. "
        "Extract every distinct atomic fact from this input:\n" + text
    )
    for attempt in range(2):
        try:
            result = llm.generate_json(
                "extract_facts" if attempt == 0 else "extract_facts_retry",
                EXTRACTION_SYSTEM,
                prompt if attempt == 0 else prompt + "\nPrevious output was malformed. Return valid schema-compliant JSON only.",
                EXTRACTION_SCHEMA,
            )
            batch = FactBatch.model_validate(result)
            # Preserve input text as a fallback excerpt only when the model gives a blank excerpt.
            facts = []
            for fact in batch.facts:
                if not fact.source_excerpt.strip():
                    fact = fact.model_copy(update={"source_excerpt": text})
                normalized_depends_on = [
                    dependency.model_copy(update={
                        "predicate": canonical_predicate(dependency.predicate, known_predicates)
                    })
                    for dependency in fact.depends_on
                ]
                fact = fact.model_copy(update={
                    "predicate": canonical_predicate(fact.predicate, known_predicates),
                    "depends_on": normalized_depends_on,
                })
                facts.append(fact)
            return facts
        except (ValidationError, ValueError, TypeError, LLMResponseError) as exc:
            if isinstance(exc, LLMResponseError) and is_daily_quota_exhaustion(exc):
                raise ExtractionError(f"Daily Gemini API quota is exhausted: {exc}") from exc
            if attempt == 1:
                raise ExtractionError(f"Could not validate extracted facts: {exc}") from exc
    raise ExtractionError("Fact extraction failed.")
