"""Context-aware retrieval and deterministic answer construction."""
from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable

from .contexts import context_matches, normalize_context
from .schemas import Answer, AnswerMemory, QuerySpec
from .store import _memory
from .temporal import valid_at, canonical_partial_date
from .predicate_utils import canonical_predicate

QUERY_SYSTEM = """Parse a question for a long-term memory engine. Identify the entity, predicate, context, and whether the user asks for current state, an as-of date, complete history, all facts, or items needing review. Do not invent entity names or dates. Use mode=current unless the question explicitly asks about the past, history, or review. If the attribute/predicate is not identifiable, return null so the system can abstain instead of returning unrelated facts. Return JSON only."""
QUERY_SCHEMA = {
    "type": "OBJECT", "properties": {
        "entity": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
        "predicate": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
        "context": {"type": "OBJECT", "additionalProperties": {"type": "STRING"}},
        "mode": {"type": "STRING", "enum": ["current", "as_of", "history", "review"]},
        "as_of": {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
    }, "required": ["entity", "predicate", "context", "mode", "as_of"]
}

MONTHS = {
    "january": "01", "jan": "01", "february": "02", "feb": "02",
    "march": "03", "mar": "03", "april": "04", "apr": "04",
    "may": "05", "june": "06", "jun": "06", "july": "07", "jul": "07",
    "august": "08", "aug": "08", "september": "09", "sep": "09", "sept": "09",
    "october": "10", "oct": "10", "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}

QUERY_PREDICATE_SYNONYMS = {
    "runs": {"python version", "runtime version", "runtime", "version", "runs"},
    "runtime_version": {"python version", "runtime version", "runtime", "version"},
    "python_version": {"python version", "runtime version", "runtime", "version"},
    "located_in": {"where", "location", "located", "located in"},
    "location": {"where", "location", "located", "located in"},
    "deployment": {"deployment", "deployed", "deployed on", "hosted", "hosting"},
    "deployed_on": {"deployment", "deployed", "deployed on", "hosted", "hosting"},
    "disk_space": {"disk space", "storage", "disk capacity"},
    "storage": {"disk space", "storage", "disk capacity"},
    "owner_team": {"owner team", "owner", "owns", "owned by", "who owns"},
    "owner": {"owner", "owns", "owned by", "who owns"},
    "status": {"status", "state", "condition"},
    "node_count": {"node count", "number of nodes", "how many nodes", "nodes"},
    "firmware_release": {"firmware release", "firmware", "release"},
    "flow_rate": {"flow rate", "flow"},
    "pressure_bar": {"pressure bar", "pressure"},
    "capacity_units": {"capacity units", "capacity"},
}

STOP_WORDS = {
    "what", "which", "who", "where", "when", "how", "much", "many", "is", "are",
    "was", "were", "does", "do", "did", "the", "a", "an", "of", "for", "on",
    "in", "at", "to", "from", "about", "me", "please", "tell", "show", "find",
    "give", "get", "current", "now", "previous", "historical", "history", "all",
    "facts", "memories", "information", "everything", "as", "since", "during",
    "use", "uses", "used", "have", "has", "had", "run", "runs", "running",
}


def _contains_phrase(text: str, phrase: str) -> bool:
    phrase = phrase.strip().casefold()
    if not phrase:
        return False
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text.casefold()) is not None


def _known_entity_from_question(question: str, known_entities: Iterable[str] | None) -> str | None:
    matches = []
    for entity in known_entities or []:
        name = str(entity).strip()
        if name and _contains_phrase(question, name):
            matches.append(name)
    if not matches:
        return None
    # Longest exact phrase wins (e.g. "Payment Service API" over "Payment Service").
    matches.sort(key=lambda value: (len(value), len(value.split())), reverse=True)
    best_len = len(matches[0])
    tied = [item for item in matches if len(item) == best_len]
    return tied[0] if len({item.casefold() for item in tied}) == 1 else None


def _predicate_terms(predicate: str) -> set[str]:
    folded = predicate.casefold().strip()
    terms = set(QUERY_PREDICATE_SYNONYMS.get(folded, set()))
    plain = re.sub(r"[_-]+", " ", folded).strip()
    if plain:
        terms.add(plain)
        tokens = plain.split()
        # A trailing unit/category suffix often has a natural-language alias.
        if len(tokens) >= 2 and tokens[-1] in {"count", "units", "version", "release"}:
            terms.add(" ".join(tokens[:-1]))
        if len(tokens) == 2 and tokens[-1] == "count":
            noun = tokens[0]
            terms.add(noun + "s")
            terms.add("number of " + noun + "s")
            terms.add("how many " + noun + "s")
    return {item for item in terms if item}


def _detect_predicate(question: str, known_predicates: list[str] | None) -> str | None:
    if not known_predicates:
        return None
    matched: list[tuple[int, str]] = []
    q = question.casefold()
    for predicate in known_predicates:
        terms = _predicate_terms(str(predicate))
        scores = [len(term) for term in terms if _contains_phrase(q, term)]
        if scores:
            matched.append((max(scores), str(predicate)))
    if not matched:
        # Common generic terms only map when one canonical stored predicate
        # supports that alias; otherwise leave the predicate unresolved.
        return None
    best_score = max(score for score, _ in matched)
    best = list(dict.fromkeys(name for score, name in matched if score == best_score))
    if len(best) != 1:
        return None
    return canonical_predicate(best[0], known_predicates) or best[0]


def _extract_as_of(question: str, explicit_as_of: str | None) -> tuple[str, str | None]:
    if explicit_as_of:
        return "as_of", canonical_partial_date(explicit_as_of)
    iso = re.search(r"(?<!\d)(\d{4}(?:-\d{2}(?:-\d{2})?)?)(?!\d)", question)
    if iso:
        raw = iso.group(1)
        return "as_of", canonical_partial_date(raw)
    month_pattern = "|".join(sorted(MONTHS, key=len, reverse=True))
    month = re.search(rf"\b({month_pattern})\.?[,]?\s+(\d{{4}})\b", question, re.I)
    if month:
        return "as_of", f"{month.group(2)}-{MONTHS[month.group(1).casefold()] }"
    return "current", None


def _derive_entity(question: str, predicate: str | None) -> str | None:
    """Conservative fallback for unregistered entities in natural-language questions."""
    text = question
    if predicate:
        for term in sorted(_predicate_terms(predicate), key=len, reverse=True):
            text = re.sub(r"(?<!\w)" + re.escape(term) + r"(?!\w)", " ", text, flags=re.I)
    # Remove dates and month names after extracting them.
    text = re.sub(r"(?<!\d)\d{4}(?:-\d{2}(?:-\d{2})?)?(?!\d)", " ", text)
    for month in MONTHS:
        text = re.sub(rf"\b{month}\b", " ", text, flags=re.I)
    text = re.sub(r"\b(19|20)\d{2}\b", " ", text)
    # Scope labels are metadata, not part of the entity name.
    text = re.sub(r"\b(production|staging|development|testing|environment)\b", " ", text, flags=re.I)
    tokens = re.findall(r"[\w.-]+", text, flags=re.UNICODE)
    tokens = [token for token in tokens if token.casefold() not in STOP_WORDS]
    candidate = " ".join(tokens).strip(" .,:;?!-_")
    return candidate or None


def _heuristic_query(question: str, as_of: str | None = None,
                     known_entities: list[str] | None = None,
                     known_predicates: list[str] | None = None) -> QuerySpec:
    q = question.casefold()
    if any(x in q for x in ("needs review", "need review", "memories to review", "for review")) or q.strip() in {"review", "review memories"}:
        return QuerySpec(entity=None, predicate=None, mode="review")

    history_mode = any(x in q for x in ("history", "historical", "all versions", "previous values", "past versions"))
    mode, date = _extract_as_of(question, as_of)
    if history_mode:
        mode = "history"
        date = None

    predicate = _detect_predicate(question, known_predicates)
    explicit_all = any(phrase in q for phrase in (
        "all facts", "all memories", "everything about", "all information about", "every fact about"
    ))
    if explicit_all and predicate is None:
        predicate = "__all__"
    # A request for an entity's history without an attribute is an explicit
    # request for all of that entity's stored facts, not an unknown predicate.
    if history_mode and predicate is None:
        predicate = "__all__"

    entity = _known_entity_from_question(question, known_entities)
    if entity is None:
        # Preserve support for conventional "Server X" IDs, then use the
        # predicate-aware residual parser for names such as "Project Atlas".
        server_match = re.search(r"\bserver\s+[a-z0-9][a-z0-9_-]*\b", question, re.I)
        if server_match:
            entity = server_match.group(0)
        else:
            entity = _derive_entity(question, predicate)

    context = {}
    for scope in ("production", "staging", "development", "testing"):
        if _contains_phrase(question, scope):
            context["environment"] = scope

    return QuerySpec(entity=entity, predicate=predicate, context=context, mode=mode, as_of=date)


def parse_question(question: str, llm=None, as_of: str | None = None,
                   known_entities: list[str] | None = None,
                   known_predicates: list[str] | None = None) -> QuerySpec:
    if llm is None:
        return _heuristic_query(question, as_of, known_entities, known_predicates)
    prompt = (
        f"Known entities: {known_entities or []}\nKnown predicates: {known_predicates or []}\n"
        f"External as-of override: {as_of}\nQuestion: {question}"
    )
    try:
        parsed = llm.generate_json("parse_question", QUERY_SYSTEM, prompt, QUERY_SCHEMA)
        spec = QuerySpec.model_validate(parsed)
        spec = spec.model_copy(update={
            "entity": _known_entity_from_question(question, known_entities) or spec.entity,
            "predicate": canonical_predicate(spec.predicate, known_predicates),
        })
        if as_of:
            spec = spec.model_copy(update={"mode": "as_of", "as_of": canonical_partial_date(as_of)})
        # If the LLM omitted a field, use deterministic vocabulary-aware parsing.
        fallback = _heuristic_query(question, as_of, known_entities, known_predicates)
        if spec.entity is None:
            spec = spec.model_copy(update={"entity": fallback.entity})
        if spec.predicate is None:
            spec = spec.model_copy(update={"predicate": fallback.predicate})
        if spec.mode == "current" and fallback.mode in {"as_of", "history", "review"}:
            spec = spec.model_copy(update={"mode": fallback.mode, "as_of": fallback.as_of})
        return spec
    except Exception:
        return _heuristic_query(question, as_of, known_entities, known_predicates)


def _entity_row(conn: sqlite3.Connection, requested: str | None):
    """Resolve exact canonical names or unique pre-existing aliases; never mutate on reads."""
    if not requested:
        return None
    rows = conn.execute("SELECT entity_id, canonical_name, aliases FROM entities").fetchall()
    wanted = requested.strip().casefold()
    canonical = [row for row in rows if row["canonical_name"].strip().casefold() == wanted]
    if len(canonical) == 1:
        return canonical[0]
    if canonical:
        return None
    alias_matches = []
    for row in rows:
        aliases = json.loads(row["aliases"] or "[]")
        if any(str(alias).strip().casefold() == wanted for alias in aliases):
            alias_matches.append(row)
    return alias_matches[0] if len(alias_matches) == 1 else None


def _sources_for(conn: sqlite3.Connection, memory_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT s.source_id,s.source_type,s.raw_text,s.recorded_at,ms.role,ms.excerpt "
        "FROM memory_sources ms JOIN sources s USING(source_id) WHERE ms.memory_id=? ORDER BY s.recorded_at",
        (memory_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def ask(conn: sqlite3.Connection, question: str, llm=None, as_of: str | None = None) -> Answer:
    entity_rows = conn.execute("SELECT canonical_name, aliases FROM entities").fetchall()
    entity_names = []
    for row in entity_rows:
        entity_names.append(row["canonical_name"])
        entity_names.extend(json.loads(row["aliases"] or "[]"))
    predicates = [r[0] for r in conn.execute("SELECT DISTINCT predicate FROM memories").fetchall()]
    try:
        query = parse_question(question, llm, as_of, entity_names, predicates)
    except ValueError as exc:
        return Answer(text=f"Invalid date in question: {exc}", status="UNKNOWN")

    if query.mode == "review":
        rows = conn.execute(
            "SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE m.needs_review=1 ORDER BY m.recorded_at"
        ).fetchall()
    else:
        entity = _entity_row(conn, query.entity)
        if not entity:
            return Answer(text="I don't have this information stored.", status="UNKNOWN")
        # Unknown predicates must abstain. Returning every attribute for an
        # entity is only allowed when the user explicitly requested all facts.
        if query.predicate is None:
            return Answer(text="I could not identify which attribute you are asking about.", status="UNKNOWN")
        rows = conn.execute(
            "SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id) WHERE m.entity_id=?",
            (entity["entity_id"],),
        ).fetchall()
        if query.predicate != "__all__":
            rows = [r for r in rows if r["predicate"].casefold() == query.predicate.casefold()]
        if query.context:
            rows = [r for r in rows if context_matches(
                json.loads(r["context"] or "{}"), query.context
            )]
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
            id=row["memory_id"], value=row["value"], context=normalize_context(json.loads(row["context"] or "{}")),
            valid_from=row["valid_from"], valid_to=row["valid_to"], labels=labels,
            sources=_sources_for(conn, row["memory_id"]),
        ))

    if query.mode == "history":
        for row in rows:
            versions = conn.execute(
                "SELECT * FROM memory_versions WHERE memory_id=? ORDER BY version_no", (row["memory_id"],)
            ).fetchall()
            for version in versions:
                memories.append(AnswerMemory(
                    id=f"{row['memory_id']}-v{version['version_no']}", value=version["value"],
                    context=normalize_context(json.loads(version["context"] or "{}")), valid_from=version["valid_from"],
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
    elif query.mode == "history":
        status = "HISTORICAL"
        text = "; ".join(f"{m.value} ({m.id}, valid {m.valid_from or 'start unknown'} to {m.valid_to or 'open-ended'})" for m in memories)
    elif all("HISTORICAL" in m.labels for m in memories):
        status = "HISTORICAL"
        text = "; ".join(f"{m.value} ({m.id}, valid {m.valid_from or 'start unknown'} to {m.valid_to or 'open-ended'})" for m in memories)
    else:
        status = "NEEDS_REVIEW" if needs_review else "CURRENT"
        text = "; ".join(f"{m.value} ({m.id})" for m in memories)
        if needs_review:
            text += ". Some related memories have been flagged for review."
    cited = [m.id for m in memories if "-v" not in m.id]
    return Answer(text=text, status=status, memories=memories, cited_ids=cited, used_llm=False)
