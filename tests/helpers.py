from memorymesh.schemas import ExtractedFact, Memory, Source


def fact(value="Python 3.12", subject="Server A", predicate="runtime_version", context=None,
         valid_from="2026-03", certainty="asserted", intent="statement", change_signal=True,
         confidence=0.95, depends_on=None):
    return ExtractedFact(
        subject=subject, predicate=predicate, value=value, context=context or {},
        valid_from=valid_from, valid_from_precision="month" if valid_from and len(valid_from)==7 else ("year" if valid_from and len(valid_from)==4 else ("day" if valid_from else "unknown")),
        certainty=certainty, intent=intent, change_signal=change_signal,
        depends_on=depends_on or [], source_excerpt=f"Source says {subject} {predicate} {value}",
        extraction_confidence=confidence,
    )


def source(reliability=0.85, source_type="user_statement", recorded_at="2026-12-06T10:00:00+00:00"):
    return Source(source_type=source_type, raw_text="synthetic statement", reliability=reliability, recorded_at=recorded_at)


def memory(memory_id="M001", value="Python 3.10", subject="Server A", predicate="runtime_version",
           context=None, valid_from="2026-01", valid_to=None, recorded_at="2026-01-01T00:00:00+00:00",
           status="ACTIVE", reliability=0.85):
    return Memory(memory_id=memory_id, entity_id="E001", canonical_name=subject, predicate=predicate,
                  value=value, value_norm=" ".join(value.casefold().split()), context=context or {},
                  valid_from=valid_from, valid_from_precision="month" if valid_from and len(valid_from)==7 else "unknown",
                  valid_to=valid_to, recorded_at=recorded_at, status=status,
                  extraction_conf=0.95, source_reliability=reliability, resolution_conf=0.9,
                  combined_conf=0.7)
