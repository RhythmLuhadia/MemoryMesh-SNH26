"""Context-aware retrieval and deterministic answer construction."""
from __future__ import annotations

import json
import re
import sqlite3
from difflib import SequenceMatcher
try:
    from rapidfuzz.fuzz import ratio as _rapid_ratio
except ImportError:  # pragma: no cover - dependency is listed in requirements.txt
    _rapid_ratio = None


def _similarity(a: str, b: str) -> float:
    if _rapid_ratio is not None:
        return _rapid_ratio(a, b) / 100.0
    return SequenceMatcher(None, a, b).ratio()

from .schemas import Answer, AnswerMemory, QuerySpec
from .store import _memory
from .temporal import valid_at
from .predicate_utils import canonical_predicate

QUERY_SYSTEM = """Parse a question for a long-term memory engine. Identify the entity, predicate, context, and whether the user asks for current state, an as-of date, complete history, or items needing review. Do not invent entity names or dates. Use mode=current unless the question explicitly asks about the past, history, or review. Return JSON only."""
QUERY_SCHEMA = {
    "type": "OBJECT", "properties": {
        "entity": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
        "predicate": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
        "context": {"type": "OBJECT", "additionalProperties": {"type": "STRING"}},
        "mode": {"type": "STRING", "enum": ["current", "as_of", "history", "review"]},
        "as_of": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
    }, "required": ["entity", "predicate", "context", "mode", "as_of"]
}


def _heuristic_query(question: str, as_of: str | None = None,
                     known_predicates: list[str] | None = None) -> QuerySpec:
    q = question.casefold()
    mode = "current"
    date = as_of
    if "review" in q or "needs review" in q or "need review" in q:
        mode = "review"
    elif any(x in q for x in ("history", "historical", "all versions", "previous values")):
        mode = "history"
    elif as_of or " in 202" in q or any(f" in {m} " in f" {q} " for m in (
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december"
    )):
        mode = "as_of"
        if not date:
            match = re.search(r"\b(20\d{2}(?:-\d{2}(?:-\d{2})?)?)\b", q)
            if match:
                date = match.group(1)
            else:
                months = {"january": "01", "february": "02", "march": "03", "april": "04",
                          "may": "05", "june": "06", "july": "07", "august": "08",
                          "september": "09", "october": "10", "november": "11", "december": "12"}
                month_match = re.search(r"\b(" + "|".join(months) + r")\s+(20\d{2})\b", q)
                if month_match:
                    date = f"{month_match.group(2)}-{months[month_match.group(1)]}"
    entity = None
    server = re.search(r"\bserver\s+[a-z0-9_-]+", question, re.I)
    if server:
        entity = server.group(0)
    else:
        service = re.search(r"\b[a-z][a-z0-9 ]+ service\b", question, re.I)
        if service:
            entity = service.group(0)
    predicate = None
    if any(k in q for k in ("python", "runtime", "version")):
        predicate = "runtime_version"
    elif any(k in q for k in ("located", "location", "where")):
        predicate = "location"
    elif "disk space" in q or "storage" in q:
        predicate = "disk_space"
    context = {}
    for scope in ("production", "staging", "development", "testing"):
        if scope in q:
            context["environment"] = scope
    predicate = canonical_predicate(predicate, known_predicates)
    return QuerySpec(entity=entity, predicate=predicate, context=context, mode=mode, as_of=date)


def parse_question(question: str, llm=None, as_of: str | None = None,
                   known_entities: list[str] | None = None,
                   known_predicates: list[str] | None = None) -> QuerySpec:
    if llm is None:
        return _heuristic_query(question, as_of, known_predicates)
    prompt = (
        f"Known entities: {known_entities or []}\nKnown predicates: {known_predicates or []}\n"
        f"External as-of override: {as_of}\nQuestion: {question}"
    )
    try:
        parsed = llm.generate_json("parse_question", QUERY_SYSTEM, prompt, QUERY_SCHEMA)
        spec = QuerySpec.model_validate(parsed)
        # LLMs may return a semantic alias (e.g. runtime_version) while stored
        # records use the canonical predicate (e.g. runs). Normalize before SQL filtering.
        spec = spec.model_copy(update={
            "predicate": canonical_predicate(spec.predicate, known_predicates)
        })
        if as_of:
            spec = spec.model_copy(update={"mode": "as_of", "as_of": as_of})
        return spec
    except Exception:
        # Retrieval and answering remain usable even if an LLM cache/API is unavailable.
        return _heuristic_query(question, as_of, known_predicates)


def _entity_row(conn: sqlite3.Connection, requested: str | None):
    if not requested:
        return None
    rows = conn.execute("SELECT entity_id, canonical_name, aliases FROM entities").fetchall()
    best = None
    best_score = 0.0
    for row in rows:
        names = [row["canonical_name"], *json.loads(row["aliases"] or "[]")]
        for name in names:
            score = _similarity(requested.casefold(), str(name).casefold())
            if requested.casefold() == str(name).casefold():
                return row
            if score > best_score:
                best_score, best = score, row
    if best and best_score >= 0.92:
        aliases = json.loads(best["aliases"] or "[]")
        if requested not in aliases and requested.casefold() != best["canonical_name"].casefold():
            aliases.append(requested)
            conn.execute("UPDATE entities SET aliases=? WHERE entity_id=?",
                         (json.dumps(aliases), best["entity_id"]))
        return best
    return None


def _sources_for(conn: sqlite3.Connection, memory_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT s.source_id,s.source_type,s.raw_text,s.recorded_at,ms.role,ms.excerpt "
        "FROM memory_sources ms JOIN sources s USING(source_id) WHERE ms.memory_id=? ORDER BY s.recorded_at",
        (memory_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def ask(conn: sqlite3.Connection, question: str, llm=None, as_of: str | None = None) -> Answer:
    entity_names = [r[0] for r in conn.execute("SELECT canonical_name FROM entities").fetchall()]
    predicates = [r[0] for r in conn.execute("SELECT DISTINCT predicate FROM memories").fetchall()]
    query = parse_question(question, llm, as_of, entity_names, predicates)

    if query.mode == "review":
        rows = conn.execute(
            "SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE m.needs_review=1 ORDER BY m.recorded_at"
        ).fetchall()
    else:
        entity = _entity_row(conn, query.entity)
        if not entity:
            return Answer(text="I don't have this information stored.", status="UNKNOWN")
        rows = conn.execute(
            "SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE m.entity_id=?",
            (entity["entity_id"],),
        ).fetchall()
        if query.predicate:
            matching = [r for r in rows if r["predicate"].casefold() == query.predicate.casefold()]
            if not matching:
                # Fuzzy predicate matching is a fallback, not semantic contradiction detection.
                scored = [(_similarity(r["predicate"].casefold(), query.predicate.casefold()), r) for r in rows]
                matching = [r for score, r in scored if score >= 0.80]
            rows = matching
        if query.context:
            filtered = []
            for row in rows:
                ctx = json.loads(row["context"] or "{}")
                if all(ctx.get(k, "").casefold() == v.casefold() for k, v in query.context.items()):
                    filtered.append(row)
            rows = filtered
        if query.mode == "current":
            rows = [r for r in rows if r["status"] in {"ACTIVE", "DISPUTED"} and r["valid_to"] is None]
        elif query.mode == "as_of":
            rows = [r for r in rows if valid_at(_memory(r), query.as_of)] if query.as_of else []
        # history deliberately retains all records and versions.

    if not rows:
        return Answer(text="I don't have this information stored.", status="UNKNOWN")

    memories: list[AnswerMemory] = []
    for row in rows:
        labels = [row["status"]]
        if row["valid_from_precision"] == "estimated":
            labels.append("ESTIMATED_DATE")
        if row["needs_review"]:
            labels.append("NEEDS_REVIEW")
        memories.append(AnswerMemory(
            id=row["memory_id"], value=row["value"], context=json.loads(row["context"] or "{}"),
            valid_from=row["valid_from"], valid_to=row["valid_to"], labels=labels,
            sources=_sources_for(conn, row["memory_id"]),
        ))

    # Include prior MODIFY versions for history mode.
    if query.mode == "history":
        for row in rows:
            versions = conn.execute(
                "SELECT * FROM memory_versions WHERE memory_id=? ORDER BY version_no", (row["memory_id"],)
            ).fetchall()
            for version in versions:
                memories.append(AnswerMemory(
                    id=f"{row['memory_id']}-v{version['version_no']}", value=version["value"],
                    context=json.loads(version["context"] or "{}"), valid_from=version["valid_from"],
                    valid_to=version["valid_to"], labels=["VERSION", version["status"]],
                    sources=_sources_for(conn, row["memory_id"]),
                ))

    disputed = [m for m in memories if "DISPUTED" in m.labels]
    needs_review = [m for m in memories if "NEEDS_REVIEW" in m.labels]
    if query.mode == "review":
        status = "NEEDS_REVIEW"
        text = "Memories requiring review: " + "; ".join(f"{m.id}: {m.value}" for m in memories)
    elif disputed:
        status = "DISPUTED"
        text = "Conflicting stored information: " + "; ".join(
            f"{m.value} ({m.id}; context={m.context or 'unspecified'})" for m in disputed
        ) + ". Clarification is required."
    elif query.mode == "as_of" or query.mode == "history":
        status = "HISTORICAL"
        text = "; ".join(f"{m.value} ({m.id}, valid {m.valid_from or 'start unknown'} to {m.valid_to or 'open-ended'})" for m in memories)
    else:
        status = "NEEDS_REVIEW" if needs_review else "CURRENT"
        text = "; ".join(f"{m.value} ({m.id})" for m in memories)
        if needs_review:
            text += ". Some related memories have been flagged for review."
    cited = [m.id for m in memories if not "-v" in m.id]
    return Answer(text=text, status=status, memories=memories, cited_ids=cited, used_llm=False)
