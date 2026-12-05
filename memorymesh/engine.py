"""Orchestration entry points for ingest and ask."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import DB_PATH, SOURCE_RELIABILITY, load_settings
from .database import connect, init_db, next_id, transaction
from .extraction import ExtractionError, extract_facts
from .llm import CacheMiss, is_daily_quota_exhaustion
from .predicate_utils import canonical_predicate
from .qa import ask as answer_question
from .resolver import decide
from .schemas import ExtractedFact, Source
from .store import apply, fetch_candidates, resolve_pending_dependencies


class MemoryMeshEngine:
    def __init__(self, db_path: str | Path = DB_PATH, llm=None, fixed_now: str | None = None):
        self.db_path = Path(db_path)
        self.llm = llm
        settings = load_settings()
        self.fixed_now = fixed_now or settings.fixed_now
        init_db(self.db_path)

    def _known(self):
        with connect(self.db_path) as conn:
            entities = [r[0] for r in conn.execute("SELECT canonical_name FROM entities").fetchall()]
            predicates = [r[0] for r in conn.execute("SELECT DISTINCT predicate FROM memories").fetchall()]
        return entities, predicates

    def _record_extraction_failure(self, text: str, source_type: str, recorded_at: str, error: str):
        reliability = SOURCE_RELIABILITY.get(source_type, SOURCE_RELIABILITY["third_party"])
        with connect(self.db_path) as conn:
            with transaction(conn):
                source_id = next_id(conn, "sources", "source_id", "SRC")
                conn.execute("INSERT INTO sources VALUES (?,?,?,?,?,?)",
                             (source_id, source_type, text, reliability, recorded_at, None))
                event_id = next_id(conn, "resolution_events", "event_id", "EV")
                conn.execute(
                    """INSERT INTO resolution_events(event_id,source_id,operation,reason_code,explanation,
                       target_memory_ids,resolution_conf,requires_clarification,decided_by,fact_json,
                       before_json,after_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (event_id, source_id, "REJECT", "EXTRACTION_FAILED", error, "[]", 0.90, 0,
                     "RULES", json.dumps({"input": text}), "[]", "[]", recorded_at),
                )
        return {"event_id": event_id, "operation": "REJECT", "reason_code": "EXTRACTION_FAILED", "memory_ids": []}

    def ingest(self, text: str, source_type: str = "user_statement",
               recorded_at: str | None = None,
               fallback_facts: list[dict | ExtractedFact] | None = None,
               force_curated_fixture: bool = False) -> list[dict]:
        """Extract and ingest facts.

        ``fallback_facts`` is an opt-in escape hatch for curated synthetic demo
        statements only. It is never used for ordinary user input. When a live
        API quota is exhausted or a replay cache entry is absent, the caller can
        supply an explicitly authored fixture so the offline demo remains
        reproducible. The returned records identify that fallback.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input statement must be a non-empty string")
        recorded_at = recorded_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        if source_type not in SOURCE_RELIABILITY:
            source_type = "third_party"
        # Validate source metadata before extraction so malformed timestamps or
        # blank content cannot bypass Pydantic through the extraction-failure path.
        validated_source = Source(
            source_type=source_type,
            raw_text=text,
            reliability=SOURCE_RELIABILITY[source_type],
            recorded_at=recorded_at,
        )
        recorded_at = validated_source.recorded_at
        entities, predicates = self._known()
        extraction_mode = "gemini_or_cache"
        if force_curated_fixture:
            if fallback_facts is None:
                raise ValueError("A curated demo fixture was requested but none was supplied.")
            facts = [item if isinstance(item, ExtractedFact) else ExtractedFact.model_validate(item)
                     for item in fallback_facts]
            extraction_mode = "curated_demo_fixture"
        else:
            try:
                facts = extract_facts(text, source_type, self.fixed_now, predicates, entities, self.llm)
            except (ExtractionError, CacheMiss) as exc:
                fallback_is_allowed = isinstance(exc, CacheMiss) or is_daily_quota_exhaustion(exc)
                if fallback_facts is not None and fallback_is_allowed:
                    facts = [item if isinstance(item, ExtractedFact) else ExtractedFact.model_validate(item)
                             for item in fallback_facts]
                    extraction_mode = "curated_demo_fixture"
                elif isinstance(exc, CacheMiss):
                    # Keep the established contract: replay cache misses are surfaced,
                    # not silently converted into rejected user memories.
                    raise
                else:
                    return [self._record_extraction_failure(text, source_type, recorded_at, str(exc))]
        results = []
        with connect(self.db_path) as conn:
            for extracted_fact in facts:
                source = Source(source_type=source_type, raw_text=text,
                                reliability=SOURCE_RELIABILITY[source_type], recorded_at=recorded_at)
                # Serialize the live predicate-vocabulary lookup as well as
                # candidate-read -> decide -> write. This prevents same-batch or
                # concurrent facts from using a stale alias list when a prior
                # fact has just introduced a canonical predicate.
                with transaction(conn):
                    live_predicates = [row[0] for row in conn.execute(
                        "SELECT DISTINCT predicate FROM memories"
                    ).fetchall()]
                    fact = extracted_fact.model_copy(update={
                        "predicate": canonical_predicate(extracted_fact.predicate, live_predicates) or extracted_fact.predicate,
                        "depends_on": [dependency.model_copy(update={
                            "predicate": canonical_predicate(dependency.predicate, live_predicates) or dependency.predicate
                        }) for dependency in extracted_fact.depends_on],
                    })
                    candidates = fetch_candidates(conn, fact.subject, fact.predicate)
                    decision = decide(fact, candidates, source)
                    result = apply(conn, decision, fact, source)
                    resolve_pending_dependencies(conn)
                result_data = result.model_dump()
                if extraction_mode == "curated_demo_fixture":
                    result_data["extraction_mode"] = extraction_mode
                results.append(result_data)
        return results

    def ask(self, question: str, as_of: str | None = None, use_llm: bool = True):
        with connect(self.db_path) as conn:
            return answer_question(conn, question, self.llm if use_llm else None, as_of)
