"""Validated domain models used across MemoryMesh."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .temporal import canonical_partial_date, parse_partial_date, precision_for
from .contexts import normalize_context


class DependsOn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: str
    predicate: str
    context: dict[str, str] = Field(default_factory=dict)

    @field_validator("subject", "predicate")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("context")
    @classmethod
    def canonical_context(cls, value: dict[str, str]) -> dict[str, str]:
        return normalize_context(value)


class ExtractedFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: str
    predicate: str
    value: str
    context: dict[str, str] = Field(default_factory=dict)
    valid_from: str | None = None
    valid_from_precision: Literal["year", "month", "day", "unknown", "estimated"] = "unknown"
    valid_to: str | None = None
    certainty: Literal["asserted", "hedged", "hearsay"] = "asserted"
    intent: Literal["statement", "correction"] = "statement"
    change_signal: bool = False
    depends_on: list[DependsOn] = Field(default_factory=list)
    source_excerpt: str
    extraction_confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("subject", "predicate", "value", "source_excerpt")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("context")
    @classmethod
    def canonical_context(cls, value: dict[str, str]) -> dict[str, str]:
        return normalize_context(value)

    @field_validator("valid_from", "valid_to")
    @classmethod
    def valid_iso_partial_date(cls, value: str | None) -> str | None:
        return canonical_partial_date(value) if value else None

    @model_validator(mode="after")
    def validate_temporal_interval(self):
        if self.valid_from:
            actual_precision = precision_for(self.valid_from)
            if self.valid_from_precision not in {actual_precision, "estimated"}:
                raise ValueError(
                    f"valid_from_precision={self.valid_from_precision!r} does not match "
                    f"valid_from={self.valid_from!r} ({actual_precision})"
                )
        elif self.valid_from_precision not in {"unknown"}:
            raise ValueError("valid_from_precision must be 'unknown' when valid_from is absent")

        if self.valid_to and self.valid_from:
            start = parse_partial_date(self.valid_from)
            end = parse_partial_date(self.valid_to)
            if end <= start:
                raise ValueError("valid_to must be later than valid_from (exclusive end)")
        return self


class FactBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facts: list[ExtractedFact] = Field(default_factory=list)


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str | None = None
    source_type: str
    raw_text: str
    reliability: float = Field(ge=0.0, le=1.0)
    recorded_at: str
    session_id: str | None = None

    @field_validator("source_type", "raw_text")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("recorded_at")
    @classmethod
    def iso_timestamp(cls, value: str) -> str:
        value = value.strip()
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("recorded_at must be an ISO 8601 datetime") from exc
        if parsed.utcoffset() is None:
            raise ValueError("recorded_at must include a timezone offset (for example +00:00 or Z)")
        # Persist one canonical timezone so lexical database ordering is chronological.
        return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class Memory(BaseModel):
    memory_id: str
    entity_id: str
    canonical_name: str
    predicate: str
    value: str
    value_norm: str
    context: dict[str, str] = Field(default_factory=dict)
    valid_from: str | None = None
    valid_from_precision: str = "unknown"
    valid_to: str | None = None
    recorded_at: str
    status: Literal["ACTIVE", "HISTORICAL", "DISPUTED"] = "ACTIVE"
    extraction_conf: float = 0.0
    source_reliability: float = 0.0
    resolution_conf: float = 0.0
    combined_conf: float = 0.0
    superseded_by: str | None = None
    needs_review: bool = False
    review_reason: str | None = None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["ADD", "REPLACE", "MODIFY", "COEXIST", "REJECT"]
    target_memory_ids: list[str] = Field(default_factory=list)
    reason_code: str
    explanation: str
    resolution_confidence: float = Field(ge=0.0, le=1.0)
    requires_clarification: bool = False
    new_memory_status: Literal["ACTIVE", "HISTORICAL", "DISPUTED"] | None = None
    new_valid_to: str | None = None
    new_valid_from: str | None = None
    new_valid_from_precision: Literal["year", "month", "day", "estimated"] | None = None
    decided_by: Literal["RULES", "LLM_ASSIST"] = "RULES"

    @field_validator("target_memory_ids")
    @classmethod
    def validate_target_memory_ids(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("target_memory_ids must not contain blank IDs")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("target_memory_ids must be unique")
        return cleaned

    @field_validator("reason_code", "explanation")
    @classmethod
    def nonblank_decision_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("new_valid_from", "new_valid_to")
    @classmethod
    def validate_decision_dates(cls, value: str | None) -> str | None:
        return canonical_partial_date(value) if value else None

    @model_validator(mode="after")
    def validate_decision_interval(self):
        if self.new_valid_from_precision and not self.new_valid_from:
            raise ValueError("new_valid_from_precision requires new_valid_from")
        if self.new_valid_from and self.new_valid_from_precision not in {None, "estimated"}:
            actual = precision_for(self.new_valid_from)
            if self.new_valid_from_precision != actual:
                raise ValueError(
                    f"new_valid_from_precision={self.new_valid_from_precision!r} does not match "
                    f"new_valid_from={self.new_valid_from!r} ({actual})"
                )
        if self.new_valid_from and self.new_valid_to:
            if parse_partial_date(self.new_valid_to) <= parse_partial_date(self.new_valid_from):
                raise ValueError("new_valid_to must be later than new_valid_from (exclusive end)")
        return self


class AnswerMemory(BaseModel):
    id: str
    value: str
    context: dict[str, str] = Field(default_factory=dict)
    valid_from: str | None = None
    valid_to: str | None = None
    labels: list[str] = Field(default_factory=list)
    sources: list[dict] = Field(default_factory=list)


class Answer(BaseModel):
    text: str
    status: Literal["CURRENT", "HISTORICAL", "DISPUTED", "UNKNOWN", "NEEDS_REVIEW"]
    memories: list[AnswerMemory] = Field(default_factory=list)
    cited_ids: list[str] = Field(default_factory=list)
    used_llm: bool = False


class ApplyResult(BaseModel):
    event_id: str
    operation: str
    reason_code: str
    memory_ids: list[str] = Field(default_factory=list)
    decision: Decision


class QuerySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity: str | None = None
    predicate: str | None = None
    context: dict[str, str] = Field(default_factory=dict)
    mode: Literal["current", "as_of", "history", "review"] = "current"
    as_of: str | None = None

    @field_validator("as_of")
    @classmethod
    def normalize_as_of(cls, value: str | None) -> str | None:
        return canonical_partial_date(value) if value else None

    @field_validator("context")
    @classmethod
    def canonical_context(cls, value: dict[str, str]) -> dict[str, str]:
        return normalize_context(value)
