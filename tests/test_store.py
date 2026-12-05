import json
import pytest

from memorymesh.database import connect
from memorymesh.resolver import decide
from memorymesh.schemas import DependsOn
from memorymesh.store import apply, fetch_candidates
from tests.helpers import fact, source, memory


def test_duplicate_adds_support_provenance(db_path, conn):
    f1 = fact(value="Python 3.10", valid_from="2026-01")
    s1 = source(recorded_at="2026-01-01T00:00:00+00:00")
    d1 = decide(f1, [], s1)
    first = apply(conn, d1, f1, s1)
    f2 = fact(value="Python 3.10", valid_from="2026-01")
    s2 = source(recorded_at="2026-02-01T00:00:00+00:00")
    candidates = fetch_candidates(conn, "Server A", "runtime_version")
    d2 = decide(f2, candidates, s2)
    result = apply(conn, d2, f2, s2)
    assert result.operation == "REJECT"
    rows = conn.execute("SELECT role FROM memory_sources WHERE memory_id=? ORDER BY role", (first.memory_ids[0],)).fetchall()
    assert [r[0] for r in rows] == ["ORIGIN", "SUPPORT"]


def test_replace_preserves_old_and_flags_dependents(conn):
    base = fact(value="Python 3.10", context={"environment":"production"}, valid_from="2026-01")
    s = source(recorded_at="2026-01-01T00:00:00+00:00")
    old = apply(conn, decide(base, [], s), base, s).memory_ids[0]
    dep_fact = fact(subject="Payment Service", predicate="deployment", value="deployed on Server A",
                    valid_from=None, change_signal=False,
                    depends_on=[DependsOn(subject="Server A", predicate="runtime_version", context={"environment":"production"})])
    dep_source = source(recorded_at="2026-01-02T00:00:00+00:00")
    dep = apply(conn, decide(dep_fact, [], dep_source), dep_fact, dep_source).memory_ids[0]
    assert conn.execute("SELECT COUNT(*) FROM relations WHERE from_memory=? AND to_memory=? AND rel_type='DEPENDS_ON'", (dep, old)).fetchone()[0] == 1
    new_fact = fact(value="Python 3.12", context={"environment":"production"}, valid_from="2026-03")
    new_source = source(recorded_at="2026-03-01T00:00:00+00:00")
    candidates = fetch_candidates(conn, "Server A", "runtime_version")
    result = apply(conn, decide(new_fact, candidates, new_source), new_fact, new_source)
    assert result.operation == "REPLACE"
    old_row = conn.execute("SELECT status,valid_to,superseded_by FROM memories WHERE memory_id=?", (old,)).fetchone()
    assert tuple(old_row) == ("HISTORICAL", "2026-03", result.memory_ids[0])
    dep_row = conn.execute("SELECT needs_review,review_reason FROM memories WHERE memory_id=?", (dep,)).fetchone()
    assert dep_row["needs_review"] == 1
    assert "changed" in dep_row["review_reason"]


def test_modify_preserves_previous_version(conn):
    f1 = fact(value="Mumbai", subject="Server A", predicate="location", valid_from=None, change_signal=False)
    s1 = source()
    mid = apply(conn, decide(f1, [], s1), f1, s1).memory_ids[0]
    f2 = fact(value="Mumbai Data Centre 2", subject="Server A", predicate="location", valid_from=None,
              intent="correction", change_signal=False)
    s2 = source(recorded_at="2026-12-06T11:00:00+00:00")
    result = apply(conn, decide(f2, fetch_candidates(conn, "Server A", "location"), s2), f2, s2)
    row = conn.execute("SELECT value FROM memories WHERE memory_id=?", (mid,)).fetchone()
    version = conn.execute("SELECT value FROM memory_versions WHERE memory_id=?", (mid,)).fetchone()
    assert row["value"] == "Mumbai Data Centre 2"
    assert version["value"] == "Mumbai"


def test_r19_transaction_rolls_back_everything_on_memory_insert_error(conn):
    conn.execute("CREATE TRIGGER fail_memory BEFORE INSERT ON memories BEGIN SELECT RAISE(ABORT, 'forced failure'); END;")
    f = fact()
    s = source()
    d = decide(f, [], s)
    with pytest.raises(Exception):
        apply(conn, d, f, s)
    assert conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM resolution_events").fetchone()[0] == 0
