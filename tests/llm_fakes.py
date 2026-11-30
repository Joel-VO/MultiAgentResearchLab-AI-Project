"""A Module A LLMClient whose server is replaced by canned replies (no Ollama, no network).

    client = fake_llm('{"design": "..."}', "not json")
    client.provider.calls    # how many times the "server" was asked
"""
from module_A_tooling.cache import Cache
from module_A_tooling.llm_client import LLMClient


class FakeProvider:
    """Stands in for LocalServer: returns the given reply texts in order ("" once they run out)."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls = 0
        self.prompts: list[str] = []

    def __call__(self, spec, system, prompt, schema):
        self.calls += 1
        self.prompts.append(prompt)
        return (self.replies.pop(0) if self.replies else ""), 0, 0


def fake_llm(*replies: str) -> LLMClient:
    """LLMClient with a throw-away cache, no waiting between retries and a FakeProvider."""
    return LLMClient(cache=Cache(":memory:"), provider=FakeProvider(*replies), sleep=lambda s: None)
