"""Deterministic predicate alias normalization shared by extraction and retrieval."""
from __future__ import annotations

# These groups are deliberately small and domain-neutral. They help map common
# natural-language/LLM labels onto predicates already used by the memory store.
PREDICATE_ALIAS_GROUPS = (
    {"runtime_version", "runtime", "python_version", "runs", "uses", "running"},
    {"location", "located_in", "is_located_in", "located", "site"},
    {"deployment", "deployed_on", "deployed_to", "hosted_on", "hosting"},
    {"disk_space", "storage", "disk_capacity", "available_storage"},
)


def canonical_predicate(candidate: str | None, known_predicates: list[str] | None = None) -> str | None:
    """Return an exact known predicate when an alias group identifies one.

    Exact matches always win. If several known predicates belong to the same
    alias group, preserve the first one supplied by the database query.
    Unknown predicates are left unchanged rather than guessed.
    """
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
            for item in known:
                if item.casefold() in group:
                    return item
    return candidate_clean
