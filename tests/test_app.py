# Headless test of the Streamlit UI (app.py) with Streamlit's AppTest. No browser, no LLM, no run is started.
# Run from the repo root: "pytest tests/test_app.py"
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import app as ui  # noqa: E402

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py")


class FakeModels:
    def __init__(self, ids):
        self.ids = ids

    def json(self):
        return {"data": [{"id": i} for i in self.ids]}


@pytest.fixture
def ollama_up(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda url, timeout=3: FakeModels(["qwen3:8b"]))


def test_page_renders_inputs_and_environment(ollama_up):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert [t.label for t in at.text_area] == ["Research direction", "Seed papers (one per line: arXiv ID, DOI or title)"]
    assert any("Local LLM server" in s.value for s in at.success)
    assert at.button[0].label == "Run the lab"


def test_missing_input_is_refused(ollama_up):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].input("Verification agents for QA")
    at.button[0].click().run()
    assert any("at least one seed paper" in w.value for w in at.warning)


def test_unreachable_llm_server_blocks_the_run(monkeypatch):
    import requests

    def down(*a, **k):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(requests, "get", down)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert any("not reachable" in e.value for e in at.error) and at.button[0].disabled


def test_progress_text_for_each_node():
    assert ui.describe("D_controller", {"next_action": {"type": "ablation", "target_id": "T1"}}) == "next: ablation for T1"
    assert ui.describe("D_controller", {"next_action": None, "stop_reason": "budget exhausted"}) == "stop: budget exhausted"
    assert ui.describe("F_review", {}) == "skipped (nothing new to review)"
