# MemoryMesh — SNH'26 AI-03 Specification

## 1. Goal
MemoryMesh is a conflict-aware long-term memory engine for AI agents. On new information it chooses **ADD**, **REPLACE**, **MODIFY**, **COEXIST**, or **REJECT**. ADD is used only when no related memory exists or no current memory remains. The four challenge operations are REPLACE, MODIFY, COEXIST and REJECT. It preserves temporal validity, provenance, confidence signals, contradictions, context and dependency relationships; answers questions against the correct time and context; and builds a memory graph.

Official outputs addressed: memory graph, contradiction engine, temporal reasoning, provenance tracker, context-aware retrieval and a demonstration with intentionally conflicting facts.

## 2. Stack and constraints
- Python 3.12 (3.11 compatible), SQLite (`sqlite3`), Pydantic v2, Streamlit, NetworkX, Plotly, Pandas, RapidFuzz, python-dotenv, pytest, official Google Gen AI SDK (`google-genai`).
- Optional only after core works: Sentence Transformers embeddings. The core does not require ChromaDB, LangChain, LangGraph, Neo4j, FastAPI, React, Docker, fine-tuning or model training.
- Gemini performs fact extraction and optional answer phrasing. Python rules make every memory decision and every database write.
- No API key or model name is hardcoded. `.env` values: `GEMINI_API_KEY`, `GEMINI_MODEL`, `LLM_MODE` (`live` / `replay`), `MEMORYMESH_NOW`.
- Use synthetic scenario data only. Respect the selected Gemini tier's data terms and quotas.

## 3. Storage model
SQLite tables: `sources`, `entities`, `memories`, `memory_versions`, `memory_sources`, `relations`, `resolution_events`, `llm_calls`.

Every accepted memory stores entity, predicate, value, normalized value, context, `valid_from`, date precision, `valid_to`, `recorded_at`, status, extraction confidence, source reliability, resolution confidence, combined heuristic confidence, supersession pointer and review flag. `valid_from` / `valid_to` describe when a fact was true; `recorded_at` describes when MemoryMesh learned it. `valid_to` is exclusive. MODIFY snapshots the complete prior state in `memory_versions`.

Source reliability defaults: system_record 0.95, official_document 0.95, user_statement 0.85, colleague_report 0.70, third_party 0.60, rumor 0.25. All writes belonging to one operation happen in one SQLite transaction. Rejected input is retained as a resolution event, not an accepted memory. Duplicate input adds a SUPPORT provenance link to the existing memory.

## 4. Fact extraction
`extract_facts` returns atomic `ExtractedFact` items with subject, predicate, value, context, partial ISO date and precision, certainty, intent, change signal, dependencies, source excerpt and extraction confidence. Never invent missing dates, values or context. Hedges and hearsay are flagged. Only explicit corrections set correction intent. Explicit change language sets `change_signal`.

## 5. Deterministic resolution
`decide(fact, candidates, source)` is pure: no DB, LLM or clock. Candidates are all memories with same entity and predicate, regardless of status. Apply gates and rules in order.

### Early rejection gates
- Missing subject, predicate or value → REJECT / INCOMPLETE_FACT.
- Extraction confidence below 0.50 → REJECT / LOW_CONFIDENCE_EXTRACTION.
- Hedged or hearsay certainty → REJECT / UNSUPPORTED_HEDGED.
- Source reliability below 0.30 → REJECT / UNRELIABLE_SOURCE.

### Scope comparison
- Same: identical context keys and values, case-insensitive (or both empty).
- Different: any shared key has a different value.
- Unclear: no shared key differs but one context has keys the other lacks.
- No candidates → ADD / NO_RELATED_MEMORY.
- If no same-scope candidate but unclear-scope candidate exists: same value refines context with MODIFY; different value COEXISTS as DISPUTED and requires clarification.
- If all candidates have different scopes: COEXIST / DIFFERENT_CONTEXT, new memory ACTIVE.
- Directional scope safeguard: an incoming unscoped fact must not inherit an existing production/staging scope. Treat the mismatch as unclear, not same.

### Same-scope rules
1. Same value as a current memory: if old valid_from is unknown and new valid_from is known, MODIFY / ADDS_PRECISION. Otherwise REJECT / DUPLICATE and add SUPPORT provenance.
2. Explicit correction: MODIFY the sole current same-scope candidate, recording its full previous state in `memory_versions`. If multiple conflicting current candidates exist and the correction does not identify its target, COEXIST / AMBIGUOUS_CORRECTION_TARGET as disputed and require clarification.
3. Different value with known valid_from:
   - Earlier than all known starts: COEXIST / HISTORICAL_BACKFILL as HISTORICAL, valid_to = earliest known start. If an unknown-start open-ended memory could overlap, COEXIST / UNKNOWN_START_BACKFILL_AMBIGUITY and require clarification.
   - No current memory: ADD / NO_CURRENT_MEMORY.
   - Same start as current or falls between known starts: COEXIST / OVERLAPPING_CONFLICT, disputed and clarification required.
   - Later than latest current start: if source reliability is more than 0.20 below current memory, COEXIST / LOWER_RELIABILITY_UPDATE; otherwise REPLACE / EXPLICIT_TEMPORAL_UPDATE. Close prior current intervals at the new start; preserve them as HISTORICAL; add SUPERSEDES.
4. Different value without valid_from:
   - With explicit change signal: REPLACE / UPDATE_UNDATED, using recorded_at date as estimated boundary. Apply reliability guard; materially less reliable update becomes disputed instead.
   - Without change signal: COEXIST / CONFLICTING_CLAIMS, disputed and clarification required.

### Dependencies
After REPLACE or MODIFY changes a value, active memories linked by DEPENDS_ON to the changed memory are flagged `needs_review=1` with an event-specific reason.

## 6. Confidence
Store extraction confidence, source reliability and resolution confidence separately. `combined_conf` is a heuristic, not a calibrated probability. For a single source it is their product. When independent sources support a memory, combine source-level heuristic values as `1 - product(1 - source_value)`. Label it as heuristic in UI and documentation.

## 7. Temporal reasoning and retrieval
Partial dates YYYY, YYYY-MM and YYYY-MM-DD are supported and retain precision. Partial dates compare using the first day of their period. A fact is valid at date d when valid_from is on/before d (or unknown) and valid_to is empty or after d. Current includes ACTIVE or DISPUTED memories without valid_to. Support current, as-of, history and review question modes. If nothing matches, abstain and say the information is not stored. Disputed memories are presented together, not arbitrarily merged. Answers include memory IDs and source excerpts.

## 8. Graph
Build a NetworkX MultiDiGraph from SQLite entities, memories, sources and persisted relations. Node types: entity, memory, source. Edges include SAME_ENTITY, SUPERSEDES, CONTRADICTS, DEPENDS_ON, CORRECTS and SUPPORTED_BY. Never invent a relationship edge not backed by stored records.

## 9. LLM client
`generate_json(purpose, system, prompt, schema, generation_config)` uses temperature 0, JSON schema output, SHA-256 cache key including model + system + prompt + schema + generation configuration, JSONL cache, live/replay modes, retry with exponential backoff for transient errors, token/latency logging and FakeLLM for tests. In replay mode, cache miss raises CacheMiss. API errors must not corrupt memory state.

## 10. UI (next phase, not included in headless core)
Five Streamlit pages: Chat (Tell/Ask and decision/answer cards), Conflict Center, Memory Explorer, Graph and Timeline, Evaluation. Every number must come from the DB or a real evaluation run. No mock results presented as measured results.

## 11. Tests and demo acceptance
Resolver tests R01–R19, temporal tests T1–T4, and regression tests for directional context, ambiguous correction targets, unknown-start backfill and reliability-guarded undated changes. Demo statements D01–D11 and questions Q1–Q9 are preserved in `memorymesh/demo_data.py` and `memorymesh/evaluation.py`.

The working demo should show: first memory ADD; dependent memory ADD; explicit temporal REPLACE and dependent review; staging COEXIST; explicit correction MODIFY; conflicting source COEXIST; rumor REJECT; duplicate REJECT with SUPPORT provenance; historical backfill COEXIST; current and historical answers; disputed answers; and correct abstention for unknown information.

## 12. Honesty and limits
No fine-tuning, custom model training, autonomous learning or GPU use is claimed. Confidence is heuristic. The prototype is single-user and uses a small hand-labelled synthetic test set. Report real live latency, replay latency and token counts separately. Never hardcode test outcomes or edit tests merely to pass.

## Appendix A — Synthetic demo storyline (D01–D11)
1. Since January 2026, Server A has been running Python 3.10 in production. → ADD.
2. Payment Service is deployed on Server A and depends on Server A's production Python runtime. → ADD with DEPENDS_ON edge.
3. Server A in production migrated to Python 3.12 in March 2026. → REPLACE; M001 becomes HISTORICAL until 2026-03; dependent M002 flagged for review.
4. Server A staging uses Python 3.11. → COEXIST as a separate context.
5. Server A is located in Mumbai. → ADD.
6. Correction: Server A is actually located in Mumbai Data Centre 2. → MODIFY, preserve old value in version history.
7. Colleague report: Server B runs Python 3.9. → ADD.
8. System record: Server B runs Python 3.11. → COEXIST as disputed.
9. Rumour: Server A might move to Python 3.14. → REJECT as hedged/hearsay.
10. Server A production is on Python 3.12. → REJECT as duplicate; add SUPPORT provenance to existing memory.
11. In 2025, Server A production ran Python 3.9. → COEXIST as HISTORICAL backfill, valid until 2026-01.

## Appendix B — Demo questions (Q1–Q9)
- Q1 current production runtime for Server A → Python 3.12.
- Q2 Server A production runtime in February 2026 → Python 3.10.
- Q3 Server A staging runtime → Python 3.11.
- Q4 Server B runtime → DISPUTED: Python 3.9 (colleague report) and Python 3.11 (system record).
- Q5 Server A location → Mumbai Data Centre 2; earlier Mumbai remains in version history.
- Q6 Server A disk space → UNKNOWN.
- Q7 Server A production runtime during 2025 → Python 3.9.
- Q8 memories needing review → Payment Service dependency memory M002.
- Q9 Server A production runtime during 2024 → UNKNOWN.
