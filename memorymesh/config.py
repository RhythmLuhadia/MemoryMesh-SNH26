"""Configuration and named policy constants for MemoryMesh."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")
DATA_DIR = ROOT_DIR / "data"
DB_PATH = Path(os.getenv("MEMORYMESH_DB", DATA_DIR / "memorymesh.db"))
CACHE_PATH = Path(os.getenv("MEMORYMESH_CACHE", DATA_DIR / "llm_cache.jsonl"))

SOURCE_RELIABILITY = {
    "system_record": 0.95,
    "official_document": 0.95,
    "user_statement": 0.85,
    "colleague_report": 0.70,
    "third_party": 0.60,
    "rumor": 0.25,
}

MIN_EXTRACTION_CONFIDENCE = 0.50
MIN_SOURCE_RELIABILITY = 0.30
MATERIAL_RELIABILITY_GAP = 0.20

REASON_CONFIDENCE = {
    "NO_RELATED_MEMORY": 0.80,
    "EXPLICIT_TEMPORAL_UPDATE": 0.90,
    "EXPLICIT_CORRECTION": 0.85,
    "DIFFERENT_CONTEXT": 0.90,
    "DUPLICATE": 0.95,
    "ADDS_PRECISION": 0.85,
    "CONTEXT_REFINEMENT": 0.80,
    "LESS_SPECIFIC_SCOPE": 0.80,
    "HISTORICAL_BACKFILL": 0.75,
    "UPDATE_UNDATED": 0.60,
    "CONFLICTING_CLAIMS": 0.50,
    "SCOPE_AMBIGUOUS": 0.50,
    "OVERLAPPING_CONFLICT": 0.50,
    "LOWER_RELIABILITY_UPDATE": 0.50,
    "NO_CURRENT_MEMORY": 0.70,
    "INCOMPLETE_FACT": 0.90,
    "LOW_CONFIDENCE_EXTRACTION": 0.90,
    "UNSUPPORTED_HEDGED": 0.90,
    "UNRELIABLE_SOURCE": 0.90,
    "AMBIGUOUS_CORRECTION_TARGET": 0.50,
    "UNKNOWN_START_BACKFILL_AMBIGUITY": 0.50,
    "HISTORICAL_GAP_BACKFILL": 0.75,
    "AMBIGUOUS_TEMPORAL_TARGET": 0.50,
    "LOWER_RELIABILITY_UNDATED_UPDATE": 0.50,
    "UNDATED_UPDATE_PRECEDES_CURRENT_START": 0.50,
    "EXTRACTION_FAILED": 0.90,
    "DUPLICATE": 0.95,
}


def load_settings() -> "Settings":
    """Load .env and return current runtime settings."""
    load_dotenv(ROOT_DIR / ".env")
    return Settings(
        api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        model=os.getenv("GEMINI_MODEL", "").strip(),
        llm_mode=os.getenv("LLM_MODE", "replay").strip().lower(),
        fixed_now=os.getenv("MEMORYMESH_NOW", "2026-12-06").strip(),
    )


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    llm_mode: str
    fixed_now: str


# Load paths after constants are defined; settings are intentionally fetched lazily.
