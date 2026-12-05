"""Validated domain models used across MemoryMesh."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class DependsOn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: str
    predicate: str
    context: dict[str, str] = Field(default_factory=dict)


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
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class FactBatch(BaseModel):
    facts: list[ExtractedFact] = Field(default_factory=list)


class Source(BaseModel):
    source_id: str | None = None
    source_type: str
    raw_text: str
    reliability: float = Field(ge=0.0, le=1.0)
    recorded_at: str
    session_id: str | None = None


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
    operation: Literal["ADD", "REPLACE", "MODIFY", "COEXIST", "REJECT"]
    target_memory_ids: list[str] = Field(default_factory=list)
    reason_code: str
    explanation: str
    resolution_confidence: float = Field(ge=0.0, le=1.0)
    requires_clarification: bool = False
    new_memory_status: Literal["ACTIVE", "HISTORICAL", "DISPUTED"] | None = None
    new_valid_to: str | None = None
    new_valid_from: str | None = None
    new_valid_from_precision: str | None = None
    decided_by: Literal["RULES", "LLM_ASSIST"] = "RULES"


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
    entity: str | None = None
    predicate: str | None = None
    context: dict[str, str] = Field(default_factory=dict)
    mode: Literal["current", "as_of", "history", "review"] = "current"
    as_of: str | None = None
