# Module A: Tooling Slice (Technical Documentation)

Project: Multi-Agent Research Laboratory and Peer-Review Board (Group 5)

## 1. Scope

| File | Responsibility |
|---|---|
| `config.py` | Central settings, file names of a run, per-step settings fingerprint, start-up validation |
| `cache.py` | Persistent SQLite cache so that the same question is never asked twice |
| `llm_client.py` | Local LLM client that returns schema-validated answers, with cache, retry and typed errors |

Only the part of Module A that Module B needs was built here. `schemas.py` (shared types) and the orchestrator belong to other contributors.

## 2. Overview

```
                    config.py  (settings, RUN_FILES, config_hash, validate)
                        |  read by every file
        +---------------+------------------+
        |                                  |
     cache.py  <---------------------  llm_client.py
   (SQLite notebook)    answers cached   (local LLM, JSON-checked)
        ^                                  ^
        |                                  |
 clients.py (S2 / arXiv replies)      b2a_review.py, b2b_review.py,
 fulltext.py (HTML, extraction)       compare_models.py, B4
 embed.py (vectors)
```

| Module A file | Used by (Module B) |
|---|---|
| `config.py` | every file (thresholds, paths, `RUN_FILES`, `config_hash` for the manifest) |
| `cache.py` | `clients.py`, `fulltext.py`, `embed.py`, `llm_client.py` |
| `llm_client.py` | `b2a_review.py`, `b2b_review.py`, `compare_models.py`, B4 |

## 3. Components


### 3.1 `config.py`

`config.py` holds every setting of the project, so no other file contains hard-coded numbers. It defines the folders (`RUNS_DIR`, `CACHE_DB_PATH`), the standard file names of a run (`RUN_FILES`, used through `run_file("papers")`), service settings (Semantic Scholar and arXiv URLs, 30 s timeout, 3 retry attempts with 1 s, 2 s, 4 s waits), the thresholds of every step grouped by step, and the model table `LLM_MODELS` (nickname to `base_url`, `model`, `temperature`, `seed`, `max_tokens`, `context_tokens`, `structured_output`, `think`). The Semantic Scholar key is read from the environment variable `S2_API_KEY`, never written in the file.

Two mechanisms support the manifest and fail-fast behaviour:
- `STEP_SETTINGS` lists, per step, the settings it depends on. `config_hash(step)` takes the first 16 hex characters of the SHA-256 of those values; the manifest stores it, so changing a setting re-runs only the affected steps.
- `validate()` runs when the file is imported and stops on impossible values: ranges in [0,1], `PRIORITY_WEIGHTS` having the keys `anchor`, `cite`, `parent` and summing to 1, `HIGH_SIM >= SIM_THRESHOLD`, `EXPLORE_MIN_ANCHOR <= SIM_THRESHOLD`, `SEED_TITLE_MIN <= SEED_TITLE_CONFIRM`, `context_tokens > max_tokens`, every `STEP_SETTINGS` name existing, and review models existing in `LLM_MODELS`.

### 3.2 `cache.py`

The cache is one SQLite file with a single table `cache(key PRIMARY KEY, kind, value JSON, created_at, expires_at)`, opened in WAL mode with an `RLock` and `check_same_thread=False`. The key is built by `make_key(function, inputs, model, revision, prompt_hash)`: SHA-256 over canonical JSON (sorted keys). Non-JSON values are converted (pydantic `model_dump`, numpy `tolist`, sets sorted, `Path` to string); any other type raises `TypeError`, so a bad key is never silent.

The API is `get`, `contains`, `set(ttl_seconds)`, `get_or_compute` (a failing compute stores nothing), `delete`, `purge_expired`, `clear(kind)` and `stats()` (entries, hits, misses). Each `set` is one transaction. Expired or unreadable rows count as a miss and are deleted automatically.

| Kind | Time to live |
|---|---|
| `s2`, `arxiv_api` | 30 days (citation counts drift) |
| `fulltext`, `llm`, `embedding` | never (the key already holds model, revision and prompt hash) |
| "not found" replies | 24 hours |

### 3.3 `llm_client.py`

`LLMClient.call(role, system, prompt, schema, model, version)` asks the local LLM and returns an answer that is guaranteed to fit a pydantic class. The flow:

```
call(...)
   |
   v
cache lookup (system hash, prompt hash, JSON schema, temperature, mode, model, version)
   | hit --> return LLMResult(cached=True)
   v
context guard: (len(system)+len(prompt))/3 + max_tokens > context_tokens ?
   | yes --> LLMInputTooLong
   v
+--> LocalServer: POST /chat/completions, response_format = json_schema (strict)
|       | finish_reason == "length" --> LLMTruncated
|       v
|    extract_json (strip <think>, ``` fences, surrounding text)
|       v
|    schema.model_validate()
|       | invalid --> append the error to the prompt, retry at once
|       | server busy / timeout --> retry after 1 s, 2 s, 4 s
+-------+ (max 3 attempts)
   | valid
   v
cache.set --> return LLMResult(data, tokens, seconds, cached=False, attempts)
```

Errors are split so that the caller can react correctly:

| Error | Cause | Caller reaction |
|---|---|---|
| `LLMConfigError` | server unreachable, unknown nickname, `SET_ME` model name, HTTP 400/401/403/404/422 | stop the whole run |
| `LLMError` | one question failed after 3 attempts | skip that paper, continue |
| `LLMTruncated` (subclass) | answer cut at `max_tokens` | raise `max_tokens` |
| `LLMInputTooLong` (subclass) | prompt exceeds the context window | shorten input |

Two model profiles exist, both qwen3:8b served by Ollama: `local` (context 8192, `max_tokens` 2500) for B2a and B4, and `local_long` (context 32768, `max_tokens` 3000) for B2b. `OllamaClient` in the same file is a copy of the teammate's `local_llm_inference.py`; B2 does not use it.


## 4. Key design decisions

| Decision | Rationale |
|---|---|
| One `config.py` with `validate()` at import and a per-step `config_hash` | A value is changed in one place, impossible settings stop the program at start-up, and changing a setting re-runs only the steps that depend on it |
| Cache key = function + inputs + model + revision + prompt hash | A changed model or prompt can never return a stale cached answer |
| SQLite as the cache store | One file, no server, transactional writes, safe to delete |
| Local LLM with schema-forced output, validation retry and split error classes | No API cost or data leakage; small models need enforced JSON; a bad question must not stop the run but a bad setup must |

## 5. Limitations

- **Cache growth and invalidation:** entries expire only by time (TTL per kind); there is no size limit or eviction, and the cache cannot tell that a cached answer has become wrong for reasons outside the key (for example a changed external page within the 30-day TTL).
- **Exact-match keys:** the key hashes the exact prompt text, so any small prompt change creates a new key and every answer is asked again; cached LLM answers are never refreshed.
- **Single backend:** the LLM client talks to one local OpenAI-compatible server; there is no provider fallback, and quality and speed depend on the local model and hardware. Output is reproducible only as far as the server honours `seed` and `temperature`.
- **Approximate length check:** the context guard estimates tokens from characters (3 characters per token), which can refuse an input that would have fit or let through one that does not.
- **Local, single-process design:** the cache is protected by an in-process lock and the client is synchronous, so it does not support parallel workers or a shared cache across machines.
- **Static configuration:** settings live in a Python file that must be edited and committed; only the Semantic Scholar key can be supplied through the environment.
