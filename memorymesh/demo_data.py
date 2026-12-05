"""Synthetic demo storyline and explicitly authored fallback facts.

Fallback facts are used only for the fixed, public synthetic hackathon demo when
Gemini quota/cache is unavailable. Normal user-entered information always goes
through the configured extractor.
"""


def _fact(subject, predicate, value, *, context=None, valid_from=None,
          precision="unknown", certainty="asserted", intent="statement",
          change_signal=False, depends_on=None, excerpt, confidence=0.95):
    return {
        "subject": subject,
        "predicate": predicate,
        "value": value,
        "context": context or {},
        "valid_from": valid_from,
        "valid_from_precision": precision,
        "valid_to": None,
        "certainty": certainty,
        "intent": intent,
        "change_signal": change_signal,
        "depends_on": depends_on or [],
        "source_excerpt": excerpt,
        "extraction_confidence": confidence,
    }


D01 = "Since January 2026, Server A has been running Python 3.10 in production."
D02 = "The Payment Service is deployed on Server A and depends on Server A's production Python runtime."
D03 = "Server A in production was migrated to Python 3.12 in March 2026."
D04 = "The staging environment of Server A uses Python 3.11."
D05 = "Server A is located in Mumbai."
D06 = "Correction: Server A is actually located in Mumbai Data Centre 2."
D07 = "Server B runs Python 3.9."
D08 = "Server B runs Python 3.11."
D09 = "I heard Server A might move to Python 3.14 at some point."
D10 = "Server A in production is on Python 3.12."
D11 = "In 2025, Server A in production ran Python 3.9."

# These facts are deliberately authored for these fixed synthetic statements.
# They are not represented as live Gemini extractions when used.
DEMO_STORYLINE = [
    {
        "id": "D01", "source_type": "user_statement", "text": D01,
        "fallback_facts": [_fact(
            "Server A", "runs", "Python 3.10", context={"environment": "production"},
            valid_from="2026-01", precision="month", excerpt=D01,
        )],
    },
    {
        "id": "D02", "source_type": "user_statement", "text": D02,
        "fallback_facts": [_fact(
            "Payment Service", "deployment", "deployed on Server A",
            depends_on=[{"subject": "Server A", "predicate": "runs",
                         "context": {"environment": "production"}}],
            excerpt=D02,
        )],
    },
    {
        "id": "D03", "source_type": "user_statement", "text": D03,
        "fallback_facts": [_fact(
            "Server A", "runs", "Python 3.12", context={"environment": "production"},
            valid_from="2026-03", precision="month", change_signal=True, excerpt=D03,
        )],
    },
    {
        "id": "D04", "source_type": "user_statement", "text": D04,
        "fallback_facts": [_fact(
            "Server A", "runs", "Python 3.11", context={"environment": "staging"},
            excerpt=D04,
        )],
    },
    {
        "id": "D05", "source_type": "user_statement", "text": D05,
        "fallback_facts": [_fact("Server A", "located_in", "Mumbai", excerpt=D05)],
    },
    {
        "id": "D06", "source_type": "user_statement", "text": D06,
        "fallback_facts": [_fact(
            "Server A", "located_in", "Mumbai Data Centre 2",
            intent="correction", excerpt=D06,
        )],
    },
    {
        "id": "D07", "source_type": "colleague_report", "text": D07,
        "fallback_facts": [_fact("Server B", "runs", "Python 3.9", excerpt=D07)],
    },
    {
        "id": "D08", "source_type": "system_record", "text": D08,
        "fallback_facts": [_fact("Server B", "runs", "Python 3.11", excerpt=D08)],
    },
    {
        "id": "D09", "source_type": "rumor", "text": D09,
        "fallback_facts": [_fact(
            "Server A", "runs", "Python 3.14", certainty="hearsay",
            change_signal=True, excerpt=D09,
        )],
    },
    {
        "id": "D10", "source_type": "user_statement", "text": D10,
        "fallback_facts": [_fact(
            "Server A", "runs", "Python 3.12", context={"environment": "production"},
            valid_from="2026-03", precision="month", excerpt=D10,
        )],
    },
    {
        "id": "D11", "source_type": "user_statement", "text": D11,
        "fallback_facts": [_fact(
            "Server A", "runs", "Python 3.9", context={"environment": "production"},
            valid_from="2025", precision="year", excerpt=D11,
        )],
    },
]
