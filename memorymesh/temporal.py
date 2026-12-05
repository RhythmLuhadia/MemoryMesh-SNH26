"""Partial-date parsing and temporal validity helpers."""
from __future__ import annotations

from datetime import date
import calendar
import re


def parse_partial_date(value: str | None) -> date | None:
    """Parse ISO partial dates and common month-name forms.

    ISO forms remain canonical (YYYY, YYYY-MM, YYYY-MM-DD). Month-name
    forms such as ``February 2026`` and ``Feb 2026`` are accepted because
    LLM query parsers may return human-readable dates even when prompted for
    structured data. Partial months resolve to the first day of the month.
    """
    if value is None or not str(value).strip():
        return None
    value = str(value).strip()
    try:
        if len(value) == 4 and value.isdigit():
            return date(int(value), 1, 1)
        if re.fullmatch(r"\d{4}-\d{2}", value):
            return date.fromisoformat(value + "-01")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value)

        # Accept full or abbreviated English month names, optionally with a
        # comma, and normalize them to the first day of the named month.
        month_pattern = "|".join(
            sorted(
                {name.casefold() for name in calendar.month_name[1:]}
                | {name.casefold() for name in calendar.month_abbr[1:]},
                key=len,
                reverse=True,
            )
        )
        month_match = re.fullmatch(
            rf"\s*({month_pattern})\.?[,]?\s+(\d{{4}})\s*",
            value.casefold(),
        )
        if month_match:
            month_text, year_text = month_match.groups()
            month_lookup = {
                name.casefold(): index
                for index, name in enumerate(calendar.month_name)
                if name
            }
            month_lookup.update(
                {name.casefold(): index for index, name in enumerate(calendar.month_abbr) if name}
            )
            return date(int(year_text), month_lookup[month_text.rstrip(".")], 1)

        return date.fromisoformat(value)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid partial date: {value!r}. Use YYYY, YYYY-MM, YYYY-MM-DD, or a month and year such as February 2026.")



def canonical_partial_date(value: str | None) -> str | None:
    """Validate and normalize supported partial dates to ISO precision form."""
    if value is None or not str(value).strip():
        return None
    raw = str(value).strip()
    if re.fullmatch(r"\d{4}", raw):
        parse_partial_date(raw)
        return raw
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        parse_partial_date(raw)
        return raw
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        parse_partial_date(raw)
        return raw
    # Human-readable month/year forms are month precision.
    try:
        parsed = parse_partial_date(raw)
    except ValueError:
        raise
    if re.fullmatch(r"[A-Za-z]+\.?[,]?\s+\d{4}", raw):
        return parsed.strftime("%Y-%m")
    # Anything else accepted by date.fromisoformat is a full day.
    return parsed.isoformat()

def valid_at(memory, on_date: date | str) -> bool:
    """Valid-to is exclusive; unknown valid_from is treated as open in the past."""
    d = parse_partial_date(on_date) if isinstance(on_date, str) else on_date
    start = parse_partial_date(memory.valid_from)
    end = parse_partial_date(memory.valid_to)
    return (start is None or start <= d) and (end is None or d < end)


def precision_for(value: str | None) -> str:
    if not value:
        return "unknown"
    if len(value) == 4:
        return "year"
    if len(value) == 7:
        return "month"
    return "day"
