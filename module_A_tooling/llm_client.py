import json
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Optional, Type, TypeVar

import requests
from pydantic import BaseModel

from module_A_tooling.cache import Cache, get_default_cache, hash_text, make_key
from module_A_tooling.config import (CHARS_PER_TOKEN_ESTIMATE, LLM_MAX_ATTEMPTS, LLM_MODELS, LLM_ROLES,
                                     LLM_RATE_LIMIT_MAX_WAIT_SECONDS, LLM_TIMEOUT_SECONDS,
                                     RETRY_BACKOFF_FACTOR, RETRY_BASE_SECONDS)

_MISSING = object() # means "not in the cache"


# ---------------------------------------------------------------- errors

class LLMConfigError(Exception):
    """Server not running, wrong model name or bad setting. Retrying cannot help, so the run should stop."""

class LLMError(Exception):
    """This ONE question failed. Other questions can go on."""

class LLMTruncated(LLMError):
    """The answer was cut off at max_tokens."""

class LLMInputTooLong(LLMError):
    """The question does not fit into the model's context window."""

class RateLimited(RuntimeError):
    """HTTP 429: the server is busy or the quota is used up. Worth a retry after `retry_after` seconds."""
    def __init__(self, retry_after: Optional[float]):
        super().__init__(f"HTTP 429 (retry after {retry_after}s)")
        self.retry_after = retry_after


# ---------------------------------------------------------------- result

@dataclass
class LLMResult:
    data: dict # the checked answer
    model: str # nickname
    input_tokens: int
    output_tokens: int
    seconds: float
    cached: bool # True if the answer came from the cache
    attempts: int


# ---------------------------------------------------------------- talking to the local server

class LocalServer:
    """
    Sends ONE chat request to an OpenAI-compatible server: local (Ollama, vLLM, LM Studio ...) or hosted
    (Groq). A spec with "api_key_env" sends that environment variable as a Bearer token.
    Returns (text, input tokens, output tokens).
    """
    def __init__(self,
                session = None, # anything with .post(url, json=, timeout=); tests pass a fake
                timeout:float = LLM_TIMEOUT_SECONDS
                ):
        self.session = session if session is not None else requests.Session()
        self.timeout = timeout

    def __call__(self, spec:dict, system:str, prompt:str, schema:Optional[dict]):
        body = {"model": spec["model"],
                "stream": False,
                "max_tokens": spec.get("max_tokens", 1500),
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt}]}
        if spec.get("temperature") is not None:
            body["temperature"] = spec["temperature"]
        if spec.get("seed") is not None:
            body["seed"] = spec["seed"] # same question -> same answer (as far as the server allows)
        if spec.get("think") is False:
            body["reasoning_effort"] = "none" # asks the server to skip thinking
        mode = spec.get("structured_output", "json_schema")
        if mode == "json_schema" and schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "schema": schema, "strict": True}}
        elif mode in ("json_schema", "json_object"):
            body["response_format"] = {"type": "json_object"}

        url = spec["base_url"].rstrip("/") + "/chat/completions"
        extra = {}
        if spec.get("api_key_env"):
            key = os.environ.get(spec["api_key_env"])
            if not key:
                raise LLMConfigError(f"{spec['model']} needs the environment variable {spec['api_key_env']}")
            extra["headers"] = {"Authorization": f"Bearer {key}"}
        try:
            resp = self.session.post(url, json=body, timeout=self.timeout, **extra)
        except requests.ConnectionError as exc:
            raise LLMConfigError(f"cannot reach the LLM server at {spec['base_url']}: is it running?") from exc

        if resp.status_code >= 400:
            detail = (resp.text or "")[:300]
            if resp.status_code == 429:
                retry_after = str((getattr(resp, "headers", None) or {}).get("retry-after", "")).strip()
                raise RateLimited(float(retry_after) if retry_after.replace(".", "", 1).isdigit() else None)
            if "context" in detail.lower():
                raise LLMInputTooLong(f"the server says the input is too long: {detail}")
            if resp.status_code in (400, 401, 403, 404, 422):
                raise LLMConfigError(f"the LLM server refused the request (HTTP {resp.status_code}): {detail}")
            raise RuntimeError(f"HTTP {resp.status_code}") # 5xx: busy, worth a retry

        data = resp.json()
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise LLMTruncated(f"the answer was cut at max_tokens={body['max_tokens']}: raise max_tokens in config.LLM_MODELS")
        usage = data.get("usage") or {}
        text = (choice.get("message") or {}).get("content") or ""
        return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def extract_json(text:str):
    """
    Finds the JSON object inside a model reply.
    Handles a ```json fence, a sentence around the object and the <think>...</think> block of some models.
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1]) # a bad JSON raises ValueError too


# ---------------------------------------------------------------- the client used by B2

class LLMClient:
    """
    Asks the local LLM a question and returns a CHECKED answer (it always fits the pydantic class you pass).
    Same question to the same model is never asked twice (cache).

    client = LLMClient()
    res = client.call("b2a_review", SYSTEM, prompt, ReviewDraftB2a, model="local", version="1")
    res.data # dict that fits ReviewDraftB2a
    """
    def __init__(self,
                cache:Optional[Cache] = None,
                models:Optional[dict] = None, # nickname -> settings, default is config.LLM_MODELS
                provider:Optional[Callable] = None, # replace the server with a fake one in tests
                max_attempts:int = LLM_MAX_ATTEMPTS,
                sleep:Callable = time.sleep
                ):
        self.cache = cache if cache is not None else get_default_cache()
        self.models = models if models is not None else LLM_MODELS
        self.provider = provider if provider is not None else LocalServer()
        self.max_attempts = max_attempts
        self.sleep = sleep

    def spec(self, nickname:str):
        """Settings of one model nickname (from config.LLM_MODELS)."""
        spec = self.models.get(nickname)
        if spec is None:
            raise LLMConfigError(f"unknown model nickname {nickname!r}; known: {sorted(self.models)}")
        if str(spec.get("model", "")).startswith("SET_ME"):
            raise LLMConfigError(f"the model name of {nickname!r} is not set: edit config.LLM_MODELS")
        return spec

    def call(self,
            role:str, # a label, e.g. "b2a_review"
            system:str,
            prompt:str,
            schema:Type[BaseModel], # the pydantic class the answer must fit
            *,
            model:str, # nickname
            version:str = "1" # change it when the prompt changes, so old cached answers are not reused
            ):
        spec = self.spec(model)
        json_schema = schema.model_json_schema()
        if spec.get("structured_output", "json_schema") != "json_schema":
            # the server does not enforce the form (json_object / none), so the model must read it
            system = (f"{system}\n\nReply with ONLY one JSON object that matches this JSON schema:\n"
                      f"{json.dumps(json_schema, separators=(',', ':'))}")

        # 1. cache: the key holds everything the answer depends on
        key = make_key(f"llm.{role}",
                       {"system": hash_text(system), "prompt": hash_text(prompt), "schema": json_schema,
                        "temperature": spec.get("temperature"),
                        "mode": spec.get("structured_output", "json_schema")},
                       model=spec["model"], revision=version)
        hit = self.cache.get(key, _MISSING)
        if hit is not _MISSING:
            _record_usage(role, model, 0, 0, 0.0, cached=True)
            return LLMResult(hit["data"], model, hit["input_tokens"], hit["output_tokens"],
                             hit["seconds"], True, hit["attempts"])

        # 2. refuse a question that is too long, instead of letting the server cut it silently
        context = spec.get("context_tokens")
        if context:
            needed = (len(system) + len(prompt)) / CHARS_PER_TOKEN_ESTIMATE + spec.get("max_tokens", 1500)
            if needed > context:
                raise LLMInputTooLong(f"{model}: about {int(needed)} tokens needed but the context is {context}. "
                                      "Shorten the input or raise context_tokens in config.LLM_MODELS")

        # 3. ask, check the answer, retry if needed
        feedback, last_error = "", None
        tokens_in = tokens_out = 0
        started = time.monotonic()
        for attempt in range(1, self.max_attempts + 1):
            wait = RETRY_BASE_SECONDS * RETRY_BACKOFF_FACTOR ** (attempt - 1) # 1 s, 2 s, 4 s ...
            try:
                text, t_in, t_out = self.provider(spec, system, prompt + feedback, json_schema)
            except (LLMConfigError, LLMError):
                raise
            except RateLimited as exc: # 429: wait as long as the server asks (capped)
                last_error = exc
                if exc.retry_after is not None:
                    wait = max(wait, min(exc.retry_after, LLM_RATE_LIMIT_MAX_WAIT_SECONDS))
            except Exception as exc: # timeout or busy server
                last_error = exc
            else:
                tokens_in += t_in
                tokens_out += t_out
                try:
                    data = schema.model_validate(extract_json(text)).model_dump()
                except ValueError as exc: # not JSON, or JSON that does not fit the class
                    last_error = exc
                    feedback = (f"\n\nYour previous reply could not be used ({str(exc)[:300]}). "
                                "Reply again with ONLY the JSON object, nothing else.")
                    wait = 0 # the model did answer, no need to wait
                else:
                    seconds = round(time.monotonic() - started, 3)
                    self.cache.set(key, {"data": data, "input_tokens": tokens_in, "output_tokens": tokens_out,
                                         "seconds": seconds, "attempts": attempt}, kind="llm")
                    _record_usage(role, model, tokens_in, tokens_out, seconds, cached=False)
                    return LLMResult(data, model, tokens_in, tokens_out, seconds, False, attempt)
            if attempt < self.max_attempts and wait > 0:
                self.sleep(wait)
        raise LLMError(f"{model}: failed after {self.max_attempts} attempts: {type(last_error).__name__}: {str(last_error)[:300]}")


# ---------------------------------------------------------------- usage log (cost accounting for the report)

_usage_lock = threading.Lock()
_usage: dict[tuple[str, str], dict] = defaultdict(lambda: {"calls": 0, "cached": 0, "input_tokens": 0,
                                                            "output_tokens": 0, "seconds": 0.0})


def _record_usage(role: str, model: str, t_in: int, t_out: int, seconds: float, cached: bool) -> None:
    with _usage_lock:
        u = _usage[(role, model)]
        u["calls"] += 1
        u["cached"] += int(cached)
        u["input_tokens"] += t_in
        u["output_tokens"] += t_out
        u["seconds"] += seconds


def usage_summary() -> list[dict]:
    """One row per (role, model nickname) since the process started (or reset_usage())."""
    with _usage_lock:
        return [{"role": r, "model": m, **dict(u)} for (r, m), u in sorted(_usage.items())]


def reset_usage() -> None:
    with _usage_lock:
        _usage.clear()


# ---------------------------------------------------------------- role-based entry point (Modules C, E, F)

M = TypeVar("M", bound=BaseModel)
_default_client: Optional[LLMClient] = None


def default_client() -> LLMClient:
    """One shared LLMClient (shared cache) for the whole process."""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client


def llm_structured(system: str, prompt: str, schema: Type[M], *, role: str,
                   client: Optional[LLMClient] = None, version: str = "1") -> M:
    """Ask the model that config.LLM_ROLES assigns to `role` and return a validated `schema` instance.

    Every LLM call outside Module B goes through here (DESIGN 2: schema validation, retries, cache).
    Raises LLMError when this one question keeps failing (callers fall back), and LLMConfigError
    when the server or model is not usable (the run should stop).
    """
    nickname = LLM_ROLES.get(role)
    if nickname is None:
        raise LLMConfigError(f"unknown LLM role {role!r}; known: {sorted(LLM_ROLES)} (config.LLM_ROLES)")
    result = (client or default_client()).call(role, system, prompt, schema, model=nickname, version=version)
    return schema.model_validate(result.data)

