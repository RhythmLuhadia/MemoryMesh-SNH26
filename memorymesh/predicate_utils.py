"""Conservative predicate normalization shared by extraction and retrieval."""
from __future__ import annotations

# Only semantically narrow aliases are grouped. Generic verbs such as "uses"
# and "running" intentionally stay independent: they can describe many domains.
PREDICATE_ALIAS_GROUPS = (
    {"runtime_version", "runtime", "python_version", "interpreter_version", "runs"},
    {"location", "located_in", "is_located_in", "located"},
    {"deployment", "deployed_on", "deployed_to", "hosted_on", "hosting"},
    {"disk_space", "storage", "disk_capacity", "available_storage"},
)


def canonical_predicate(candidate: str | None, known_predicates: list[str] | None = None) -> str | None:
    """Return exact/cautiously aliased known predicate, otherwise preserve input."""
    if candidate is None:
        return None
    candidate_clean = str(candidate).strip()
    if not candidate_clean:
        return None
    known = [str(item).strip() for item in (known_predicates or []) if str(item).strip()]
    folded = candidate_clean.casefold()
    for item in known:
        if item.casefold() == folded:
            return item
    for group in PREDICATE_ALIAS_GROUPS:
        if folded in group:
            matches = [item for item in known if item.casefold() in group]
            # Ambiguous if the store contains multiple canonical members. Do not
            # let row order choose which meaning the caller intended.
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                return candidate_clean
    return candidate_clean
