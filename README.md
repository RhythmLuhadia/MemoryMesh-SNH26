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
- The CLI synthetic demo includes explicitly authored synthetic extraction fixtures for D02-D11. These are used when Gemini extraction is unavailable because of a quota error or replay cache miss. The fixture IDs and fallback note are recorded in data/demo_run_metadata.json; fixture extractions are not represented as live LLM outputs.
- Fixed demo/evaluation questions use deterministic parsing against the stored predicate vocabulary, so the benchmark does not consume extra Gemini requests.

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

The tests use synthetic records and FakeLLM; they do not require a Gemini API key.

## Gemini smoke test

After adding a valid API key and a model name available in Google AI Studio:

```powershell
.\.venv\Scripts\python.exe -m memorymesh.cli smoke
```

## Run the Streamlit app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar lets you choose Live or Replay mode. Live calls Gemini for uncached extraction requests. Replay uses the JSONL cache only and shows an error when an extraction response is missing; it does not invent a model output. The app defaults to Live when both the API key and model are configured, otherwise it defaults to the `.env` mode.

The sidebar's **Load synthetic demo storyline** control resets the local database and processes D01–D11 through the selected mode. It is intentionally a destructive demo setup action. Use Replay after the initial live run has populated the cache. The manual database reset requires a separate confirmation checkbox.

## CLI demo modes

- `python -m memorymesh.cli record-demo` calls Gemini and records successful structured responses in `data/llm_cache.jsonl`.
- `python -m memorymesh.cli demo` runs the synthetic storyline in replay mode. In the verified replay run, D01 was served from the replay cache, while D02-D11 used explicitly authored extraction fixtures because Gemini extraction was unavailable after a quota error or cache miss. The fallback IDs and explanatory note are recorded in `data/demo_run_metadata.json`; these are not live LLM extractions.
- `python -m memorymesh.cli eval` runs the evaluation and saves structured output.

## Important limitations

- This is a single-user prototype with a small, hand-labelled synthetic evaluation set.
- Extraction depends on Gemini in Live mode; the resolver does not. The resolver's decisions are deterministic Python rules.
- Confidence values are estimates/heuristics, not calibrated probabilities.
- Entity matching uses exact names and conservative fuzzy matching; it is not a general entity-resolution model.
- There is no autonomous learning, fine-tuning, custom model training or feedback training loop.
- The app's graph is reconstructed from persisted SQLite entities, memories, sources and relations.
- The evaluation is a small prototype exercise, not a general benchmark. Report only values produced by an actual run.

## AI-assisted development disclosure

This project is being developed with AI coding assistance. Record the actual tools used and the runtime model configured in `GEMINI_MODEL` in the final submission. Do not claim a specific model, fine-tuning, model training, GPU use or performance result unless verified.
