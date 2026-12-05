"""Canonical, case-insensitive context handling shared by ingest and retrieval."""
from __future__ import annotations


def normalize_context(context: dict | None) -> dict[str, str]:
    """Normalize context keys while preserving the display case of values.

    Keys are lower-cased and values are trimmed. If two differently-cased keys
    collapse to the same key but carry different values, reject the context
    rather than silently choosing one.
    """
    result: dict[str, str] = {}
    for raw_key, raw_value in (context or {}).items():
        key = str(raw_key).strip().casefold()
        value = str(raw_value).strip()
        if not key or not value:
            raise ValueError("Context keys and values must not be blank")
        previous = result.get(key)
        if previous is not None and previous.casefold() != value.casefold():
            raise ValueError(f"Conflicting values supplied for context key {key!r}")
        result[key] = previous if previous is not None else value
    return result


def context_signature(context: dict | None) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((k, v.casefold()) for k, v in normalize_context(context).items()))


def compare_context(a: dict | None, b: dict | None) -> str:
    """Return 'same', 'different', or 'unclear' using shared-key semantics."""
    aa = {k: v.casefold() for k, v in normalize_context(a).items()}
    bb = {k: v.casefold() for k, v in normalize_context(b).items()}
    if aa == bb:
        return "same"
    shared = set(aa) & set(bb)
    if any(aa[key] != bb[key] for key in shared):
        return "different"
    return "unclear"


def context_matches(actual: dict | None, required: dict | None) -> bool:
    """True when each required context key/value is present in actual context."""
    aa = {k: v.casefold() for k, v in normalize_context(actual).items()}
    rr = {k: v.casefold() for k, v in normalize_context(required).items()}
    return all(aa.get(key) == value for key, value in rr.items())


def merge_contexts(base: dict | None, incoming: dict | None) -> dict[str, str]:
    """Merge contexts by canonical key, with incoming values refining base."""
    result = normalize_context(base)
    result.update(normalize_context(incoming))
    return result
