"""Transactional persistence for memory decisions."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from .database import next_id, transaction
from .schemas import ApplyResult, Decision, ExtractedFact, Memory, Source


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _snapshot(row: sqlite3.Row | dict | None) -> dict:
    if row is None:
        return {}
    result = dict(row)
    for key in ("context",):
        try:
            result[key] = json.loads(result[key] or "{}")
        except (TypeError, json.JSONDecodeError):
            result[key] = {}
    result["needs_review"] = bool(result.get("needs_review", 0))
    return result


def _memory(row: sqlite3.Row) -> Memory:
    return Memory(
        memory_id=row["memory_id"], entity_id=row["entity_id"], canonical_name=row["canonical_name"],
        predicate=row["predicate"], value=row["value"], value_norm=row["value_norm"],
        context=json.loads(row["context"] or "{}"), valid_from=row["valid_from"],
        valid_from_precision=row["valid_from_precision"], valid_to=row["valid_to"],
        recorded_at=row["recorded_at"], status=row["status"],
        extraction_conf=row["extraction_conf"], source_reliability=row["source_reliability"],
        resolution_conf=row["resolution_conf"], combined_conf=row["combined_conf"],
        superseded_by=row["superseded_by"], needs_review=bool(row["needs_review"]),
        review_reason=row["review_reason"],
    )


def fetch_candidates(conn: sqlite3.Connection, subject: str, predicate: str) -> list[Memory]:
    entity = conn.execute(
        "SELECT entity_id FROM entities WHERE canonical_name = ? COLLATE NOCASE", (subject.strip(),)
    ).fetchone()
    if not entity:
        # Alias lookup is intentionally small and deterministic.
        for row in conn.execute("SELECT entity_id, aliases FROM entities").fetchall():
            aliases = json.loads(row["aliases"] or "[]")
            if any(str(a).casefold() == subject.casefold() for a in aliases):
                entity = row
                break
    if not entity:
        return []
    rows = conn.execute(
        "SELECT m.*, e.canonical_name FROM memories m JOIN entities e USING(entity_id) "
        "WHERE m.entity_id = ? AND lower(m.predicate) = lower(?) ORDER BY m.recorded_at",
        (entity["entity_id"], predicate),
    ).fetchall()
    return [_memory(row) for row in rows]


def _get_or_create_entity(conn: sqlite3.Connection, name: str) -> str:
    row = conn.execute("SELECT entity_id FROM entities WHERE canonical_name = ? COLLATE NOCASE", (name,)).fetchone()
    if row:
        return row["entity_id"]
    entity_id = next_id(conn, "entities", "entity_id", "E")
    conn.execute("INSERT INTO entities(entity_id, canonical_name, aliases) VALUES (?, ?, '[]')", (entity_id, name.strip()))
    return entity_id


def _insert_source(conn: sqlite3.Connection, source: Source) -> Source:
    source_id = source.source_id or next_id(conn, "sources", "source_id", "SRC")
    final = source.model_copy(update={"source_id": source_id})
    conn.execute(
        "INSERT INTO sources(source_id, source_type, raw_text, reliability, recorded_at, session_id) VALUES (?,?,?,?,?,?)",
        (source_id, final.source_type, final.raw_text, final.reliability, final.recorded_at, final.session_id),
    )
    return final


def _create_memory(conn: sqlite3.Connection, fact: ExtractedFact, source: Source,
                   decision: Decision, status: str | None = None,
                   valid_to: str | None = None) -> str:
    entity_id = _get_or_create_entity(conn, fact.subject)
    memory_id = next_id(conn, "memories", "memory_id", "M")
    valid_from = decision.new_valid_from or fact.valid_from
    precision = decision.new_valid_from_precision or fact.valid_from_precision
    if decision.reason_code == "HISTORICAL_BACKFILL":
        valid_to = decision.new_valid_to
    extraction = fact.extraction_confidence
    reliability = source.reliability
    resolution = decision.resolution_confidence
    combined = extraction * reliability * resolution
    conn.execute(
        """INSERT INTO memories(memory_id, entity_id, predicate, value, value_norm, context,
           valid_from, valid_from_precision, valid_to, recorded_at, status, extraction_conf,
           source_reliability, resolution_conf, combined_conf, superseded_by, needs_review, review_reason)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (memory_id, entity_id, fact.predicate, fact.value, " ".join(fact.value.casefold().split()),
         _json(fact.context), valid_from, precision, valid_to, source.recorded_at,
         status or decision.new_memory_status or "ACTIVE", extraction, reliability, resolution,
         combined, None, 0, None),
    )
    conn.execute(
        "INSERT INTO memory_sources(memory_id, source_id, role, excerpt) VALUES (?,?,?,?)",
        (memory_id, source.source_id, "ORIGIN", fact.source_excerpt),
    )
    # Record explicit dependency edges where the referenced memory already exists.
    for dep in fact.depends_on:
        dep_rows = fetch_candidates(conn, dep.subject, dep.predicate)
        for candidate in dep_rows:
            if candidate.status in {"ACTIVE", "DISPUTED"} and candidate.valid_to is None:
                if all(candidate.context.get(k) == v for k, v in dep.context.items()):
                    conn.execute(
                        "INSERT INTO relations(from_memory,to_memory,rel_type,event_id) VALUES (?,?,?,?)",
                        (memory_id, candidate.memory_id, "DEPENDS_ON", "PENDING"),
                    )
                    break
    return memory_id


def _write_version(conn: sqlite3.Connection, row: sqlite3.Row, event_id: str, changed_at: str) -> None:
    version_no = conn.execute(
        "SELECT COALESCE(MAX(version_no),0)+1 FROM memory_versions WHERE memory_id = ?", (row["memory_id"],)
    ).fetchone()[0]
    conn.execute(
        """INSERT INTO memory_versions(memory_id,version_no,value,context,valid_from,
           valid_from_precision,valid_to,status,changed_at,event_id) VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (row["memory_id"], version_no, row["value"], row["context"], row["valid_from"],
         row["valid_from_precision"], row["valid_to"], row["status"], changed_at, event_id),
    )


def _flag_dependents(conn: sqlite3.Connection, changed_ids: list[str], event_id: str) -> None:
    for memory_id in changed_ids:
        rows = conn.execute(
            "SELECT from_memory FROM relations WHERE to_memory = ? AND rel_type = 'DEPENDS_ON'",
            (memory_id,),
        ).fetchall()
        for row in rows:
            conn.execute(
                "UPDATE memories SET needs_review=1, review_reason=? WHERE memory_id=? AND status='ACTIVE'",
                (f"Dependency {memory_id} changed in event {event_id}", row["from_memory"]),
            )


def apply(conn: sqlite3.Connection, decision: Decision, fact: ExtractedFact, source: Source) -> ApplyResult:
    """Apply a decision atomically. Rejected input is never written as a memory."""
    with transaction(conn):
        stored_source = _insert_source(conn, source)
        event_id = next_id(conn, "resolution_events", "event_id", "EV")
        before_rows = []
        if decision.target_memory_ids:
            marks = ",".join("?" for _ in decision.target_memory_ids)
            before_rows = conn.execute(
                f"SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE memory_id IN ({marks})",
                tuple(decision.target_memory_ids),
            ).fetchall()
        before = [_snapshot(row) for row in before_rows]
        created_ids: list[str] = []
        now_text = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if decision.operation == "REJECT":
            # For duplicates, retain the new statement as supporting provenance.
            if decision.reason_code == "DUPLICATE" and decision.target_memory_ids:
                target = decision.target_memory_ids[0]
                conn.execute(
                    "INSERT OR IGNORE INTO memory_sources(memory_id,source_id,role,excerpt) VALUES (?,?,?,?)",
                    (target, stored_source.source_id, "SUPPORT", fact.source_excerpt),
                )
                row = conn.execute("SELECT combined_conf FROM memories WHERE memory_id=?", (target,)).fetchone()
                if row:
                    old = float(row["combined_conf"])
                    incoming = fact.extraction_confidence * stored_source.reliability * decision.resolution_confidence
                    merged = 1.0 - (1.0 - old) * (1.0 - incoming)
                    conn.execute("UPDATE memories SET combined_conf=? WHERE memory_id=?", (merged, target))

        elif decision.operation == "ADD":
            created_ids.append(_create_memory(conn, fact, stored_source, decision))

        elif decision.operation == "REPLACE":
            new_id = next_id(conn, "memories", "memory_id", "M")
            effective_date = decision.new_valid_from or fact.valid_from
            if not effective_date:
                effective_date = stored_source.recorded_at[:10]
            for target_id in decision.target_memory_ids:
                conn.execute(
                    "UPDATE memories SET status='HISTORICAL', valid_to=?, superseded_by=? WHERE memory_id=?",
                    (effective_date, new_id, target_id),
                )
            created_ids.append(_create_memory(conn, fact, stored_source, decision, status="ACTIVE"))
            # _create_memory allocates the same next M id after old rows still exist.
            actual_new_id = created_ids[-1]
            for target_id in decision.target_memory_ids:
                conn.execute(
                    "INSERT INTO relations(from_memory,to_memory,rel_type,event_id) VALUES (?,?,?,?)",
                    (actual_new_id, target_id, "SUPERSEDES", event_id),
                )
            _flag_dependents(conn, decision.target_memory_ids, event_id)

        elif decision.operation == "MODIFY":
            target_id = decision.target_memory_ids[0]
            row = conn.execute(
                "SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE memory_id=?",
                (target_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Cannot modify missing memory {target_id}")
            _write_version(conn, row, event_id, now_text)
            old_context = json.loads(row["context"] or "{}")
            new_context = dict(old_context)
            new_context.update(fact.context)
            new_value = fact.value if decision.reason_code == "EXPLICIT_CORRECTION" else row["value"]
            valid_from = row["valid_from"] or fact.valid_from
            precision = row["valid_from_precision"]
            if row["valid_from"] is None and fact.valid_from:
                precision = fact.valid_from_precision
            conn.execute(
                """UPDATE memories SET value=?, value_norm=?, context=?, valid_from=?,
                   valid_from_precision=?, extraction_conf=?, source_reliability=?, resolution_conf=?, combined_conf=?
                   WHERE memory_id=?""",
                (new_value, " ".join(new_value.casefold().split()), _json(new_context), valid_from,
                 precision, fact.extraction_confidence, stored_source.reliability,
                 decision.resolution_confidence,
                 fact.extraction_confidence * stored_source.reliability * decision.resolution_confidence,
                 target_id),
            )
            conn.execute(
                "INSERT INTO memory_sources(memory_id,source_id,role,excerpt) VALUES (?,?,?,?)",
                (target_id, stored_source.source_id, "SUPPORT", fact.source_excerpt),
            )
            if decision.reason_code == "EXPLICIT_CORRECTION":
                conn.execute(
                    "INSERT INTO relations(from_memory,to_memory,rel_type,event_id) VALUES (?,?,?,?)",
                    (target_id, target_id, "CORRECTS", event_id),
                )
            created_ids.append(target_id)
            _flag_dependents(conn, [target_id], event_id)

        elif decision.operation == "COEXIST":
            status = decision.new_memory_status or "ACTIVE"
            if status == "DISPUTED":
                for target_id in decision.target_memory_ids:
                    conn.execute("UPDATE memories SET status='DISPUTED' WHERE memory_id=? AND valid_to IS NULL", (target_id,))
            new_id = _create_memory(conn, fact, stored_source, decision, status=status, valid_to=decision.new_valid_to)
            created_ids.append(new_id)
            if status == "DISPUTED":
                for target_id in decision.target_memory_ids:
                    conn.execute(
                        "INSERT INTO relations(from_memory,to_memory,rel_type,event_id) VALUES (?,?,?,?)",
                        (new_id, target_id, "CONTRADICTS", event_id),
                    )
                    conn.execute(
                        "INSERT INTO memory_sources(memory_id,source_id,role,excerpt) VALUES (?,?,?,?)",
                        (target_id, stored_source.source_id, "CONFLICT", fact.source_excerpt),
                    )

        # Replace PENDING dependency edge placeholders with the actual event id.
        conn.execute("UPDATE relations SET event_id=? WHERE event_id='PENDING'", (event_id,))
        after_rows = []
        if created_ids:
            marks = ",".join("?" for _ in created_ids)
            after_rows = conn.execute(
                f"SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE memory_id IN ({marks})",
                tuple(created_ids),
            ).fetchall()
        after = [_snapshot(row) for row in after_rows]
        conn.execute(
            """INSERT INTO resolution_events(event_id,source_id,operation,reason_code,explanation,
               target_memory_ids,resolution_conf,requires_clarification,decided_by,fact_json,
               before_json,after_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (event_id, stored_source.source_id, decision.operation, decision.reason_code,
             decision.explanation, _json(decision.target_memory_ids), decision.resolution_confidence,
             int(decision.requires_clarification), decision.decided_by, _json(fact.model_dump()),
             _json(before), _json(after), stored_source.recorded_at),
        )
        return ApplyResult(event_id=event_id, operation=decision.operation,
                           reason_code=decision.reason_code, memory_ids=created_ids,
                           decision=decision)
