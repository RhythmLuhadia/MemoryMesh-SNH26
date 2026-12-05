"""SQLite schema and transaction utilities."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS sources (
  source_id TEXT PRIMARY KEY, source_type TEXT NOT NULL, raw_text TEXT NOT NULL,
  reliability REAL NOT NULL, recorded_at TEXT NOT NULL, session_id TEXT
);
CREATE TABLE IF NOT EXISTS entities (
  entity_id TEXT PRIMARY KEY, canonical_name TEXT NOT NULL COLLATE NOCASE UNIQUE,
  aliases TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS memories (
  memory_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES entities(entity_id),
  predicate TEXT NOT NULL, value TEXT NOT NULL, value_norm TEXT NOT NULL,
  context TEXT NOT NULL DEFAULT '{}', valid_from TEXT, valid_from_precision TEXT NOT NULL DEFAULT 'unknown',
  valid_to TEXT, recorded_at TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('ACTIVE','HISTORICAL','DISPUTED')),
  extraction_conf REAL NOT NULL, source_reliability REAL NOT NULL,
  resolution_conf REAL NOT NULL, combined_conf REAL NOT NULL,
  superseded_by TEXT, needs_review INTEGER NOT NULL DEFAULT 0, review_reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_mem_entity_pred ON memories(entity_id, predicate);
CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(status);
CREATE TABLE IF NOT EXISTS memory_versions (
  version_id INTEGER PRIMARY KEY AUTOINCREMENT, memory_id TEXT NOT NULL REFERENCES memories(memory_id),
  version_no INTEGER NOT NULL, value TEXT NOT NULL, context TEXT NOT NULL,
  valid_from TEXT, valid_from_precision TEXT NOT NULL, valid_to TEXT, status TEXT NOT NULL,
  changed_at TEXT NOT NULL, event_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_sources (
  memory_id TEXT NOT NULL REFERENCES memories(memory_id), source_id TEXT NOT NULL REFERENCES sources(source_id),
  role TEXT NOT NULL CHECK(role IN ('ORIGIN','SUPPORT','CONFLICT')), excerpt TEXT NOT NULL,
  PRIMARY KEY(memory_id, source_id, role)
);
CREATE TABLE IF NOT EXISTS relations (
  rel_id INTEGER PRIMARY KEY AUTOINCREMENT, from_memory TEXT NOT NULL REFERENCES memories(memory_id),
  to_memory TEXT NOT NULL REFERENCES memories(memory_id),
  rel_type TEXT NOT NULL CHECK(rel_type IN ('SUPERSEDES','CONTRADICTS','DEPENDS_ON','SUPPORTED_BY','CORRECTS')),
  event_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS resolution_events (
  event_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(source_id),
  operation TEXT NOT NULL, reason_code TEXT NOT NULL, explanation TEXT NOT NULL,
  target_memory_ids TEXT NOT NULL DEFAULT '[]', resolution_conf REAL NOT NULL,
  requires_clarification INTEGER NOT NULL DEFAULT 0, decided_by TEXT NOT NULL,
  fact_json TEXT NOT NULL, before_json TEXT NOT NULL DEFAULT '[]', after_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_calls (
  call_id INTEGER PRIMARY KEY AUTOINCREMENT, purpose TEXT NOT NULL, prompt_hash TEXT NOT NULL,
  model TEXT NOT NULL, prompt_tokens INTEGER, output_tokens INTEGER, latency_ms REAL NOT NULL,
  cached INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(db_path: str | Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """A single atomic write transaction with rollback on any exception."""
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def next_id(conn: sqlite3.Connection, table: str, column: str, prefix: str, width: int = 3) -> str:
    rows = conn.execute(f"SELECT {column} FROM {table}").fetchall()
    nums = []
    for row in rows:
        raw = str(row[0])
        if raw.startswith(prefix):
            try:
                nums.append(int(raw[len(prefix):]))
            except ValueError:
                pass
    return f"{prefix}{(max(nums, default=0) + 1):0{width}d}"
