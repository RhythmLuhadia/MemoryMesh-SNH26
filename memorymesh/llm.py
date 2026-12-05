"""Gemini JSON client with persistent replay cache and scripted FakeLLM."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .database import connect


class CacheMiss(RuntimeError):
    pass


def is_daily_quota_exhaustion(error: object) -> bool:
    """Return true for daily request-quota errors that will not clear on backoff."""
    text = str(error).casefold()
    return (
        "per day limit exceeded" in text
        or "generaterequestsperday" in text
        or "generate_content_free_tier_requests" in text
    )


class LLMConfigurationError(RuntimeError):
    pass


class LLMResponseError(RuntimeError):
    pass


def _canonical(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_json_schema()
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _schema_dict(schema: Any) -> Any:
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    if isinstance(schema, BaseModel):
        return schema.__class__.model_json_schema()
    return schema


class LLMClient:
    def __init__(self, api_key: str = "", model: str = "", mode: str = "replay",
                 cache_path: str | Path = "data/llm_cache.jsonl", db_path: str | Path | None = None):
        if mode not in {"live", "replay"}:
            raise ValueError("LLM mode must be 'live' or 'replay'")
        self.api_key = api_key
        self.model = model
        self.mode = mode
        self.cache_path = Path(cache_path)
        self.db_path = Path(db_path) if db_path else None
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict] = {}
        self._load_cache()
        self._client = None

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                self._cache[item["key"]] = item
            except (json.JSONDecodeError, KeyError):
                continue

    def _key(self, purpose: str, system: str, prompt: str, schema: Any,
             generation_config: dict | None) -> str:
        material = {
            "model": self.model,
            "purpose": purpose,
            "system": system,
            "prompt": prompt,
            "schema": _schema_dict(schema),
            "generation_config": generation_config or {"temperature": 0},
        }
        return hashlib.sha256(_canonical(material).encode("utf-8")).hexdigest()

    def _record_call(self, purpose: str, key: str, model: str, prompt_tokens,
                     output_tokens, latency_ms: float, cached: bool) -> None:
        if not self.db_path:
            return
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO llm_calls(purpose,prompt_hash,model,prompt_tokens,output_tokens,latency_ms,cached,created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (purpose, key, model or "unknown", prompt_tokens, output_tokens,
                     latency_ms, int(cached), datetime.now(timezone.utc).isoformat(timespec="seconds")),
                )
        except Exception:
            # Usage telemetry must never break a memory operation.
            return

    def _append_cache(self, item: dict) -> None:
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        self._cache[item["key"]] = item

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMConfigurationError("GEMINI_API_KEY is missing. Add it to your local .env file.")
        if not self.model:
            raise LLMConfigurationError("GEMINI_MODEL is missing. Choose a model shown in Google AI Studio.")
        try:
            from google import genai
        except ImportError as exc:
            raise LLMConfigurationError("google-genai is not installed. Run pip install -r requirements.txt.") from exc
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_json(self, purpose: str, system: str, prompt: str, schema: Any,
                      generation_config: dict | None = None) -> dict:
        config = generation_config or {"temperature": 0, "max_output_tokens": 4096}
        key = self._key(purpose, system, prompt, schema, config)
        if key in self._cache:
            started = time.perf_counter()
            item = self._cache[key]
            self._record_call(purpose, key, item.get("model", self.model),
                              item.get("prompt_tokens"), item.get("output_tokens"),
                              (time.perf_counter() - started) * 1000, True)
            return item["response"]
        if self.mode == "replay":
            raise CacheMiss(f"No cached response for '{purpose}'. Run in live mode once to record it.")

        schema_json = _schema_dict(schema)
        try:
            from google.genai import types
        except ImportError as exc:
            raise LLMConfigurationError("google-genai is not installed. Run pip install -r requirements.txt.") from exc

        client = self._get_client()
        last_error = None
        for attempt in range(4):
            started = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=float(config.get("temperature", 0)),
                        max_output_tokens=int(config.get("max_output_tokens", 4096)),
                        response_mime_type="application/json",
                        response_json_schema=schema_json,
                    ),
                )
                raw = response.text or ""
                parsed = json.loads(raw)
                latency = (time.perf_counter() - started) * 1000
                usage = getattr(response, "usage_metadata", None)
                prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
                output_tokens = getattr(usage, "candidates_token_count", None) if usage else None
                item = {
                    "key": key, "purpose": purpose, "model": self.model,
                    "response": parsed, "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens, "latency_ms": latency,
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                self._append_cache(item)
                self._record_call(purpose, key, self.model, prompt_tokens, output_tokens, latency, False)
                return parsed
            except Exception as exc:  # SDK errors vary by version; retry only likely transient errors.
                last_error = exc
                text = str(exc).lower()
                transient = any(term in text for term in ("429", "resource exhausted", "503", "502", "500", "unavailable", "deadline"))
                # A daily quota cannot recover through a short retry loop. Fail fast
                # so the demo can use its explicitly labelled synthetic fixture.
                if is_daily_quota_exhaustion(exc) or not transient or attempt == 3:
                    break
                time.sleep(0.75 * (2 ** attempt))
        raise LLMResponseError(f"Gemini request failed after retry policy: {last_error}") from last_error


class FakeLLM:
    """Deterministic test double. Values are returned in insertion order per purpose."""
    def __init__(self, scripted: dict[str, list[dict] | dict] | None = None):
        self.scripted = scripted or {}
        self.calls: list[dict] = []

    def generate_json(self, purpose: str, system: str, prompt: str, schema: Any,
                      generation_config: dict | None = None) -> dict:
        self.calls.append({"purpose": purpose, "system": system, "prompt": prompt})
        if purpose not in self.scripted:
            raise CacheMiss(f"FakeLLM has no scripted response for '{purpose}'.")
        value = self.scripted[purpose]
        if isinstance(value, list):
            if not value:
                raise CacheMiss(f"FakeLLM response list for '{purpose}' is exhausted.")
            return value.pop(0)
        return value
