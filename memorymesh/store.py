"""Transactional persistence for memory decisions."""
from __future__ import annotations

import json
import sqlite3
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any

from .database import next_id, transaction
from .schemas import ApplyResult, Decision, ExtractedFact, Memory, Source
from .contexts import compare_context, context_matches, merge_contexts
from .temporal import parse_partial_date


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


def _find_entity(conn: sqlite3.Connection, subject: str):
    wanted = subject.strip().casefold()
    rows = conn.execute("SELECT entity_id, canonical_name, aliases FROM entities").fetchall()
    canonical = [row for row in rows if row["canonical_name"].strip().casefold() == wanted]
    if len(canonical) == 1:
        return canonical[0]
    if len(canonical) > 1:
        raise ValueError(f"Canonical entity name {subject!r} is ambiguous")
    alias_matches = []
    for row in rows:
        aliases = json.loads(row["aliases"] or "[]")
        if any(str(alias).strip().casefold() == wanted for alias in aliases):
            alias_matches.append(row)
    if len(alias_matches) == 1:
        return alias_matches[0]
    if len(alias_matches) > 1:
        raise ValueError(f"Entity alias {subject!r} maps to multiple canonical entities")
    return None


def fetch_candidates(conn: sqlite3.Connection, subject: str, predicate: str) -> list[Memory]:
    entity = _find_entity(conn, subject)
    if not entity:
        return []
    rows = conn.execute(
        "SELECT m.*, e.canonical_name FROM memories m JOIN entities e USING(entity_id) "
        "WHERE m.entity_id = ? AND lower(m.predicate) = lower(?) ORDER BY m.recorded_at",
        (entity["entity_id"], predicate),
    ).fetchall()
    return [_memory(row) for row in rows]


def _get_or_create_entity(conn: sqlite3.Connection, name: str) -> str:
    row = _find_entity(conn, name)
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
    if decision.reason_code in {"HISTORICAL_BACKFILL", "HISTORICAL_GAP_BACKFILL"}:
        valid_to = decision.new_valid_to
        if fact.valid_to:
            if valid_to is None or parse_partial_date(fact.valid_to) < parse_partial_date(valid_to):
                valid_to = fact.valid_to
    elif valid_to is None:
        valid_to = fact.valid_to
    if valid_from and valid_to and parse_partial_date(valid_to) <= parse_partial_date(valid_from):
        raise ValueError("Cannot store a memory with valid_to at or before valid_from")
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


def _set_dependency_review_state(
    conn: sqlite3.Connection,
    dependent_id: str,
    dependency_reasons: list[str],
) -> None:
    """Replace only dependency-owned review flags while preserving other flags."""
    row = conn.execute(
        "SELECT needs_review, review_reason FROM memories WHERE memory_id=?", (dependent_id,)
    ).fetchone()
    if row is None:
        return
    old_reason = str(row["review_reason"] or "")
    existing_parts = [part.strip() for part in old_reason.split(" | ") if part.strip()]
    other_parts = [part for part in existing_parts if not part.startswith("Dependency target ")]
    # A legacy review flag without a reason must not be cleared merely because
    # dependency resolution succeeded.
    if bool(row["needs_review"]) and not existing_parts:
        other_parts.append("Review required (existing reason not recorded)")
    merged = list(dict.fromkeys(other_parts + dependency_reasons))
    conn.execute(
        "UPDATE memories SET needs_review=?, review_reason=? WHERE memory_id=?",
        (1 if merged else 0, " | ".join(merged) if merged else None, dependent_id),
    )


def _flag_dependents(conn: sqlite3.Connection, changed_ids: list[str], event_id: str) -> None:
    for memory_id in changed_ids:
        rows = conn.execute(
            "SELECT from_memory FROM relations WHERE to_memory = ? AND rel_type = 'DEPENDS_ON'",
            (memory_id,),
        ).fetchall()
        for row in rows:
            dependent_id = row["from_memory"]
            existing = conn.execute(
                "SELECT needs_review, review_reason FROM memories WHERE memory_id=? AND status='ACTIVE'",
                (dependent_id,),
            ).fetchone()
            if existing is None:
                continue
            reason = f"Dependency {memory_id} changed in event {event_id}"
            parts = [part.strip() for part in str(existing["review_reason"] or "").split(" | ") if part.strip()]
            if reason not in parts:
                parts.append(reason)
            conn.execute(
                "UPDATE memories SET needs_review=1, review_reason=? WHERE memory_id=?",
                (" | ".join(parts), dependent_id),
            )


def resolve_pending_dependencies(conn: sqlite3.Connection) -> int:
    """Resolve dependency declarations after batch writes, without guessing scopes.

    Relations are pinned to the exact target selected at resolution time. Missing
    targets remain visibly flagged for review and are resolved automatically when
    a later ingest introduces a compatible target. An unscoped dependency never
    attaches to a more-specific target merely because only one currently exists.
    """
    events = conn.execute(
        "SELECT event_id, fact_json, after_json FROM resolution_events "
        "WHERE operation != 'REJECT' ORDER BY rowid"
    ).fetchall()
    created_edges = 0
    for event in events:
        try:
            fact_payload = json.loads(event["fact_json"] or "{}")
            after_payload = json.loads(event["after_json"] or "[]")
        except json.JSONDecodeError:
            continue
        dependencies = fact_payload.get("depends_on") or []
        if not dependencies:
            continue
        memory_ids = [item.get("memory_id") for item in after_payload if item.get("memory_id")]
        for dependent_id in memory_ids:
            dependent = conn.execute(
                "SELECT memory_id FROM memories WHERE memory_id=?", (dependent_id,)
            ).fetchone()
            if dependent is None:
                continue
            pinned_rows = conn.execute(
                "SELECT m.*, e.canonical_name FROM relations r "
                "JOIN memories m ON m.memory_id=r.to_memory "
                "JOIN entities e ON e.entity_id=m.entity_id "
                "WHERE r.from_memory=? AND r.rel_type='DEPENDS_ON'",
                (dependent_id,),
            ).fetchall()
            pinned = [_memory(row) for row in pinned_rows]
            unresolved: list[str] = []

            for dependency in dependencies:
                subject = str(dependency.get("subject", "")).strip()
                predicate = str(dependency.get("predicate", "")).strip()
                if not subject or not predicate:
                    unresolved.append("Dependency declaration is incomplete; confirm its subject and predicate.")
                    continue
                required_context = dependency.get("context") or {}

                # Preserve historical dependency links after a target is replaced.
                def is_pinned_target(memory: Memory) -> bool:
                    target_context = memory.context or {}
                    required = {str(k).casefold(): str(v).casefold() for k, v in required_context.items()}
                    target = {str(k).casefold(): str(v).casefold() for k, v in target_context.items()}
                    return (
                        memory.canonical_name.strip().casefold() == subject.casefold()
                        and memory.predicate.strip().casefold() == predicate.casefold()
                        and set(target).issubset(set(required))
                        and all(required.get(key) == value for key, value in target.items())
                    )

                if any(is_pinned_target(memory) for memory in pinned):
                    continue

                candidates = fetch_candidates(conn, subject, predicate)
                candidates = [item for item in candidates
                              if item.memory_id != dependent_id
                              and item.status in {"ACTIVE", "DISPUTED"}
                              and item.valid_to is None]
                exact = [item for item in candidates
                         if compare_context(item.context, required_context) == "same"]
                selected = None
                if len(exact) == 1 and exact[0].status == "ACTIVE" and not exact[0].needs_review:
                    selected = exact[0]
                elif not exact:
                    # A global/less-specific target is compatible with a declared
                    # narrower scope. A scoped target is not compatible with an
                    # unscoped dependency because future scopes may also appear.
                    required = {str(k).casefold(): str(v).casefold() for k, v in required_context.items()}
                    compatible = []
                    for item in candidates:
                        target = {str(k).casefold(): str(v).casefold() for k, v in (item.context or {}).items()}
                        if set(target).issubset(set(required)) and all(required.get(k) == v for k, v in target.items()):
                            compatible.append(item)
                    if len(compatible) == 1 and compatible[0].status == "ACTIVE" and not compatible[0].needs_review:
                        selected = compatible[0]

                if selected is not None:
                    conn.execute(
                        "INSERT INTO relations(from_memory,to_memory,rel_type,event_id) VALUES (?,?,?,?)",
                        (dependent_id, selected.memory_id, "DEPENDS_ON", event["event_id"]),
                    )
                    pinned.append(selected)
                    created_edges += 1
                elif not candidates:
                    unresolved.append(
                        f"Dependency target {subject} / {predicate} is not stored yet; confirm it exists."
                    )
                else:
                    unresolved.append(
                        f"Dependency target {subject} / {predicate} is ambiguous; specify its context."
                    )

            _set_dependency_review_state(conn, dependent_id, unresolved)
    return created_edges

def apply(conn: sqlite3.Connection, decision: Decision, fact: ExtractedFact, source: Source) -> ApplyResult:
    """Apply a decision atomically. Rejected input is never written as a memory."""
    tx = nullcontext(conn) if conn.in_transaction else transaction(conn)
    with tx:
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
            if decision.reason_code == "DUPLICATE":
                if len(decision.target_memory_ids) != 1:
                    raise ValueError("DUPLICATE rejection requires exactly one existing target memory")
                target = decision.target_memory_ids[0]
                if conn.execute("SELECT 1 FROM memories WHERE memory_id=?", (target,)).fetchone() is None:
                    raise ValueError(f"DUPLICATE target memory {target} does not exist")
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
            if decision.target_memory_ids:
                raise ValueError("ADD must not reference existing target memories")
            created_ids.append(_create_memory(conn, fact, stored_source, decision))

        elif decision.operation == "REPLACE":
            if not decision.target_memory_ids:
                raise ValueError("REPLACE requires at least one existing target memory")
            if len(decision.target_memory_ids) != len(set(decision.target_memory_ids)):
                raise ValueError("REPLACE target memory IDs must be unique")
            new_id = next_id(conn, "memories", "memory_id", "M")
            effective_date = decision.new_valid_from or fact.valid_from
            if not effective_date:
                effective_date = stored_source.recorded_at[:10]
            effective_date_parsed = parse_partial_date(effective_date)
            target_rows = conn.execute(
                "SELECT memory_id, valid_from, valid_to, status FROM memories WHERE memory_id IN (%s)" %
                ",".join("?" for _ in decision.target_memory_ids),
                tuple(decision.target_memory_ids),
            ).fetchall()
            if len(target_rows) != len(set(decision.target_memory_ids)):
                raise ValueError("REPLACE target memory is missing")
            for target in target_rows:
                if target["status"] != "ACTIVE" or target["valid_to"] is not None:
                    raise ValueError(f"REPLACE target {target['memory_id']} is not an active current memory")
                if target["valid_from"] and effective_date_parsed <= parse_partial_date(target["valid_from"]):
                    raise ValueError(
                        f"REPLACE would create an empty or inverted interval for {target['memory_id']}"
                    )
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
            if len(decision.target_memory_ids) != 1:
                raise ValueError("MODIFY requires exactly one existing target memory")
            target_id = decision.target_memory_ids[0]
            row = conn.execute(
                "SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE memory_id=?",
                (target_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Cannot modify missing memory {target_id}")
            if row["status"] != "ACTIVE" or row["valid_to"] is not None:
                raise ValueError(f"Cannot modify non-current or disputed memory {target_id}; clarification is required")
            _write_version(conn, row, event_id, now_text)
            old_context = json.loads(row["context"] or "{}")
            new_context = merge_contexts(old_context, fact.context)
            new_value = fact.value if decision.reason_code == "EXPLICIT_CORRECTION" else row["value"]
            valid_from = row["valid_from"] or fact.valid_from
            valid_to = fact.valid_to or row["valid_to"]
            precision = row["valid_from_precision"]
            if row["valid_from"] is None and fact.valid_from:
                precision = fact.valid_from_precision
            if valid_from and valid_to and parse_partial_date(valid_to) <= parse_partial_date(valid_from):
                raise ValueError("MODIFY would create an empty or inverted validity interval")
            conn.execute(
                """UPDATE memories SET value=?, value_norm=?, context=?, valid_from=?,
                   valid_from_precision=?, valid_to=?, extraction_conf=?, source_reliability=?, resolution_conf=?, combined_conf=?
                   WHERE memory_id=?""",
                (new_value, " ".join(new_value.casefold().split()), _json(new_context), valid_from,
                 precision, valid_to, fact.extraction_confidence, stored_source.reliability,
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
            if decision.target_memory_ids:
                marks = ",".join("?" for _ in decision.target_memory_ids)
                found = conn.execute(
                    f"SELECT COUNT(*) FROM memories WHERE memory_id IN ({marks})",
                    tuple(decision.target_memory_ids),
                ).fetchone()[0]
                if found != len(decision.target_memory_ids):
                    raise ValueError("COEXIST references a missing target memory")
            status = decision.new_memory_status or "ACTIVE"
            if status == "DISPUTED":
                for target_id in decision.target_memory_ids:
                    conn.execute("UPDATE memories SET status='DISPUTED' WHERE memory_id=?", (target_id,))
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
                _flag_dependents(conn, decision.target_memory_ids, event_id)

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
        # Resolve this fact's dependencies and any earlier unresolved dependent
        # facts whose targets have only just arrived.
        resolve_pending_dependencies(conn)
        return ApplyResult(event_id=event_id, operation=decision.operation,
                           reason_code=decision.reason_code, memory_ids=created_ids,
                           decision=decision)
