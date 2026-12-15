"""Thin Gemini wrapper: structured JSON output, temperature 0, model fallback, disk cache.

* Structured output: we pass a Pydantic model as the response schema, so Gemini must
  return JSON in exactly that shape (no free-form text to parse).
* Temperature 0: the same input gives (near-)identical output, which matters for audits.
* Model fallback: free-tier quotas are per model per day. When one model's daily quota
  is used up (HTTP 429), the next model in MODELS takes over.
* Cache: every prompt+schema is hashed; a repeat run reads the answer from disk instead
  of spending API quota. This also makes the results reproducible. The cache file records
  which model produced each answer.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "llm_cache"
CACHE.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT.parent / ".env")
load_dotenv(ROOT / ".env")

MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",")]
_client = None
_exhausted: set[str] = set()          # models whose daily quota ran out during this run


def client():
    global _client
    if _client is None:
        from google import genai
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Put it in C:\\projects\\.env")
        _client = genai.Client(api_key=key)
    return _client


def _key(model: str, prompt: str, schema: type[BaseModel]) -> Path:
    h = hashlib.sha256(f"{model}\n{schema.__name__}\n{json.dumps(schema.model_json_schema())}\n{prompt}".encode()).hexdigest()[:24]
    return CACHE / f"{h}.json"


def ask(prompt: str, schema: type[BaseModel], retries: int = 4) -> BaseModel:
    for model in MODELS:                               # 1. any model's cached answer
        p = _key(model, prompt, schema)
        if p.exists():
            return schema.model_validate_json(p.read_text(encoding="utf-8"))

    last_error = None
    for model in MODELS:                               # 2. call models in order, skipping exhausted ones
        if model in _exhausted:
            continue
        delay = 6.0
        for attempt in range(retries):
            try:
                resp = client().models.generate_content(
                    model=model, contents=prompt,
                    config={"response_mime_type": "application/json", "response_schema": schema, "temperature": 0})
                result = resp.parsed if isinstance(resp.parsed, schema) else schema.model_validate_json(resp.text)
                _key(model, prompt, schema).write_text(result.model_dump_json(indent=1), encoding="utf-8")
                return result
            except Exception as e:
                msg, last_error = str(e), e
                if "PerDay" in msg or ("429" in msg and "quota" in msg.lower() and "PerMinute" not in msg):
                    print(f"  {model}: daily quota used up, switching model", flush=True)
                    _exhausted.add(model)
                    break
                if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "overloaded")):
                    print(f"  {model} busy ({msg[:50]}...), retry in {delay:.0f}s", flush=True)
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise
    raise RuntimeError(f"all Gemini models failed: {str(last_error)[:200]}")
