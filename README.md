# MemoryMesh — SNH'26 AI-03

**Conflict-Aware Long-Term AI Memory Engine**

MemoryMesh turns incoming statements into atomic facts, compares them against stored memories, and applies deterministic rules to ADD, REPLACE, MODIFY, COEXIST or REJECT information. It preserves historical validity, source provenance, uncertainty, contradictions and dependencies.

## Current implementation

- SQLite database and transactional persistence.
- Pydantic v2 schemas.
- Pure deterministic resolver, with explicit gates and scope/temporal rules.
- Temporal date helpers supporting year, month and day precision, including natural-language month/year values returned by question parsing (for example, “February 2026”).
- Memory version history and provenance links.
- Dependency relations and `needs_review` propagation.
- Gemini JSON client using the current `google-genai` SDK, schema-aware cache, live/replay modes and usage logging.
- FakeLLM for offline tests.
- Context-aware retrieval and deterministic answer construction.
- NetworkX memory graph builder.
- Append-only baseline and prototype evaluation helper.
- CLI commands for initialization, smoke test, recording and replaying the synthetic demo.
- Streamlit interface with five pages: Chat, Conflict Center, Memory Explorer, Graph and Timeline, and Evaluation.
- Ask results are cleared before each new query so a failed historical lookup cannot leave a previous answer visible as if it belonged to the new question.
- Predicate aliases are normalized against stored predicates during extraction and retrieval (for example, `runtime_version` maps to the existing `runs` predicate, and `location` maps to `located_in`).
- The fixed CLI synthetic demo has explicitly authored extraction fixtures for D01-D11. A fixture is used only after a Gemini quota error or replay cache miss (or when the fixed demo is explicitly run with its curated fallback path). In the verified user run, D01 came from cache and D02-D11 used fixtures; in a cacheless run, all eleven scenarios can use fixtures. The exact IDs and explanatory note are recorded in data/demo_run_metadata.json; fixture extractions are never represented as live LLM outputs.
- Fixed demo/evaluation questions use deterministic parsing against the stored predicate vocabulary, so the benchmark does not consume extra Gemini requests.
- Entity lookup is exact and case-insensitive against canonical names and previously stored aliases. The system deliberately does not create aliases from fuzzy query matches, because similar names can represent different entities.
- Temporal inputs are validated at the schema boundary: partial ISO dates, matching precision, exclusive end dates and timezone-aware recording timestamps. Backdated facts are compared with the complete stored timeline before any interval is closed.
- Candidate lookup, resolution and persistence run inside a serialized SQLite write transaction to avoid concurrent stale-read ADD races.
- Dependency edges are resolved after batch ingestion so a dependent fact can precede its target. Ambiguous or underspecified scoped dependencies are flagged for review rather than linked to an arbitrary row.
- The prototype evaluation strictly checks decision operation, reason, target IDs and created IDs; persisted-state invariants; and question status, IDs, values, context and as-of validity.

## Stack

Python 3.12, SQLite, Pydantic v2, Google Gen AI SDK, python-dotenv, Streamlit, NetworkX, Plotly, Pandas, RapidFuzz and Pytest. The core does not require ChromaDB, LangChain, LangGraph, Neo4j or a hosted vector database.

## Windows setup

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` locally:

```env
GEMINI_API_KEY=your_key
GEMINI_MODEL=model_id_available_in_google_ai_studio
LLM_MODE=replay
MEMORYMESH_NOW=2026-12-06
```

Never commit `.env` or disclose your API key. If PowerShell blocks virtual-environment activation, use `.\.venv\Scripts\python.exe -m ...` as shown below; activation is optional.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q .\tests
```

The tests use synthetic records and FakeLLM; they do not require a Gemini API key. The hardening suite includes temporal edge cases, exact entity identity, conservative question parsing, dependency resolution, strict evaluation scoring and concurrency checks. The current repository test suite contains 91 tests.

## Gemini smoke test

After adding a valid API key and a model name available in Google AI Studio:

```powershell
.\.venv\Scripts\python.exe -m memorymesh.cli smoke
```

## Run the Streamlit app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar lets you choose Live or Replay mode. The initial selection respects `LLM_MODE` in `.env`; configured credentials do not silently switch a Replay configuration to Live. Live calls Gemini for uncached extraction requests. Normal user questions in Replay mode use the JSONL cache only and surface a cache miss instead of inventing an extraction.

The sidebar's **Load demo storyline** control builds D01–D11 in a separate staging database and replaces the active database only after the whole run succeeds. For these fixed, authored synthetic scenarios only, the shared demo runner can use clearly labelled fixtures after a Gemini quota error or replay cache miss. It writes the fallback IDs to `data/demo_run_metadata.json`. Ordinary user-entered statements never receive those fixtures. The manual database reset requires a separate confirmation checkbox.

## CLI demo modes

- `python -m memorymesh.cli record-demo` calls Gemini and records successful structured responses in `data/llm_cache.jsonl`; if daily quota is exhausted, the fixed storyline may continue with explicitly labelled authored fixtures.
- `python -m memorymesh.cli demo` runs the synthetic storyline in replay mode. In the verified user run, D01 was served from the replay cache, while D02-D11 used explicitly authored extraction fixtures because Gemini extraction was unavailable after a quota error or cache miss. The fallback IDs and explanatory note are recorded in `data/demo_run_metadata.json`; these are not live LLM extractions.
- `python -m memorymesh.cli eval` runs the evaluation and saves structured output.

## Important limitations

- This is a single-user prototype with a small, hand-labelled synthetic evaluation set.
- Extraction depends on Gemini in Live mode; the resolver does not. The resolver's decisions are deterministic Python rules.
- Confidence values are estimates/heuristics, not calibrated probabilities.
- Entity matching uses exact case-insensitive canonical names and previously stored aliases. No fuzzy matching is used for entity identity, to avoid merging near-identical but distinct names; synonym resolution and typo correction remain limited.
- There is no autonomous learning, fine-tuning, custom model training or feedback training loop.
- The app's graph is reconstructed from persisted SQLite entities, memories, sources and relations.
- The evaluation is a small prototype exercise, not a general benchmark. The fixed nine-question set and authored scenario fixtures are useful for reproducibility but do not establish generalization to arbitrary natural-language extraction. Report only values produced by an actual run.
- The append-only baseline is a simple in-project value-only comparator, not an independently published benchmark. It returns one fuzzy-matched value and does not model structured status, temporal validity, context filtering or explicit abstention; interpret its score as a simple reference, not an equivalent structured-answer score. Both systems are evaluated on the same nine synthetic question prompts.

## AI-assisted development disclosure

This project is being developed with AI coding assistance. Record the actual tools used and the runtime model configured in `GEMINI_MODEL` in the final submission. Do not claim a specific model, fine-tuning, model training, GPU use or performance result unless verified.
