"""Small append-only baseline used for the prototype comparison."""
from __future__ import annotations
from difflib import SequenceMatcher
from dataclasses import dataclass


@dataclass
class BaselineRecord:
    subject: str
    predicate: str
    value: str
    context: dict
    recorded_at: str
    source_id: str


class AppendOnlyMemory:
    """Stores every extracted fact and answers by fuzzy match, newest record wins."""
    def __init__(self):
        self.records: list[BaselineRecord] = []

    def ingest_fact(self, fact, recorded_at: str, source_id: str = "baseline"):
        self.records.append(BaselineRecord(
            fact.subject, fact.predicate, fact.value, dict(fact.context), recorded_at, source_id
        ))

    def ask(self, entity: str | None, predicate: str | None = None) -> str | None:
        candidates = self.records
        if entity:
            candidates = [r for r in candidates if SequenceMatcher(None, r.subject.casefold(), entity.casefold()).ratio() >= 0.80]
        if predicate:
            candidates = [r for r in candidates if SequenceMatcher(None, r.predicate.casefold(), predicate.casefold()).ratio() >= 0.80]
        if not candidates:
            return None
        return sorted(candidates, key=lambda r: r.recorded_at, reverse=True)[0].value
