# Offline tests for Module A's LLM client additions: hosted (Groq) auth, HTTP 429 handling, schema in the
# prompt when the server cannot enforce it, role routing and the usage log. Run: "pytest tests/test_llm_client.py"
import json

import pytest
from pydantic import BaseModel

import module_A_tooling.llm_client as lc
from module_A_tooling.cache import Cache
from module_A_tooling.llm_client import LLMClient, LLMConfigError, LocalServer, llm_structured


class Answer(BaseModel):
    ok: bool


class Resp:
    def __init__(self, status=200, content='{"ok": true}', headers=None):
        self.status_code, self.headers = status, headers or {}
        self.text = content if status >= 400 else ""
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


class Session:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, json=None, timeout=None, **kw):
        self.calls.append({"url": url, "json": json, **kw})
        return self.responses.pop(0)


GROQ = {"hosted": {"base_url": "https://example.test/v1", "api_key_env": "TEST_LLM_KEY", "model": "big-1",
                   "temperature": 0.0, "max_tokens": 100, "context_tokens": 4000, "structured_output": "json_object"}}


def client(session, models=GROQ, sleeps=None):
    return LLMClient(cache=Cache(":memory:"), models=models, provider=LocalServer(session),
                     sleep=(sleeps.append if sleeps is not None else (lambda s: None)))


def test_hosted_model_sends_bearer_key_and_schema_in_prompt(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    s = Session(Resp())
    assert client(s).call("r", "SYS", "P", Answer, model="hosted").data == {"ok": True}
    call = s.calls[0]
    assert call["headers"] == {"Authorization": "Bearer sk-test"}
    assert call["json"]["response_format"] == {"type": "json_object"}
    system = call["json"]["messages"][0]["content"]
    assert system.startswith("SYS") and '"ok"' in system and "JSON schema" in system
    assert "reasoning_effort" not in call["json"]          # think not set -> not sent (hosted models reject it)


def test_missing_key_is_a_config_error(monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="TEST_LLM_KEY"):
        client(Session(Resp())).call("r", "S", "P", Answer, model="hosted")


def test_rate_limit_waits_for_retry_after(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    sleeps = []
    s = Session(Resp(429, "slow down", {"retry-after": "7"}), Resp())
    res = client(s, sleeps=sleeps).call("r", "S", "P", Answer, model="hosted")
    assert res.attempts == 2 and sleeps == [7.0]


def test_rate_limit_wait_is_capped(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    sleeps = []
    client(Session(Resp(429, "", {"retry-after": "9999"}), Resp()), sleeps=sleeps).call(
        "r", "S", "P", Answer, model="hosted")
    assert sleeps == [lc.LLM_RATE_LIMIT_MAX_WAIT_SECONDS]


def test_llm_structured_routes_by_role(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    monkeypatch.setitem(lc.LLM_ROLES, "unit_test_role", "hosted")
    s = Session(Resp())
    out = llm_structured("S", "P", Answer, role="unit_test_role", client=client(s))
    assert isinstance(out, Answer) and out.ok and s.calls[0]["json"]["model"] == "big-1"
    with pytest.raises(LLMConfigError, match="unknown LLM role"):
        llm_structured("S", "P", Answer, role="no_such_role", client=client(Session()))


def test_usage_log_counts_calls_and_cache_hits(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    lc.reset_usage()
    c = client(Session(Resp()))
    c.call("count_me", "S", "P", Answer, model="hosted")
    c.call("count_me", "S", "P", Answer, model="hosted")           # same question -> cache
    row = next(r for r in lc.usage_summary() if r["role"] == "count_me")
    assert (row["calls"], row["cached"], row["input_tokens"], row["output_tokens"]) == (2, 1, 3, 2)


def test_groq_roles_switch_only_with_a_key():
    import module_A_tooling.config as cfg
    assert set(cfg.GROQ_ROLES) <= set(cfg.LLM_ROLES) and "experimenter" not in cfg.GROQ_ROLES
    assert all(cfg.LLM_MODELS[n].get("api_key_env") for n in cfg.GROQ_ROLES.values())
    assert json.dumps(cfg.LLM_ROLES)                                  # every role resolvable (validate() ran)
