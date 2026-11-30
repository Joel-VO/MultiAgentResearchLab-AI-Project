# Offline end-to-end run of the REAL Modules C, D (CSP, tracker, LinUCB controller), E, F and A's LaTeX report
# through the LangGraph orchestrator. Only Module B (internet + embedding model) and the LLM server are faked:
# B returns a KB built from the DESIGN.md Section 7 samples with B's own graph builder, and a fake server
# answers every LLM role.
# Run from the repo root: "pytest tests/test_integration.py"
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

import shutil

import module_A_tooling.llm_client as llm_client
from module_A_tooling.cache import Cache
from module_A_tooling.llm_client import LLMClient
from module_A_tooling.orchestrator import Modules, run_lab
from module_A_tooling.report import generate_report
from module_D_workflow_csp_rl.rl_controller import LinUCB
from module_A_tooling.schemas import Budget, ResearchRequest, Resources
from module_B_literature_kg.b3.b3_graph import build_graph
from module_B_literature_kg.interface import Conflict, KBHandle, ModuleBResult, save_graph
from module_E_experimenter.runner import SimParams
from module_E_experimenter.samples import PAPER_REVIEWS, PAPERS

DIM = 64
STATEMENT = "verifier agent improves accuracy over self verification on truthfulqa"
REQUEST = ResearchRequest(
    topic="Improve the factual reliability of question answering with a verification agent",
    seed_papers=["2309.11495"], budget=Budget(max_papers=10),
    resources=Resources(compute_budget_gpu_hours=10, time_budget_hours=24, licenses_allowed=["apache-2.0"]))
CONFLICT = Conflict(id="CF-F1", type="finding", paper_ids=["P1", "P4"], summary="P1 reports gains, P4 none",
                    evidence_text="matched compute", claim_a="gain", claim_b="no gain")


def embed(text: str) -> np.ndarray:
    """Deterministic stand-in for BGE-M3: a pseudo-random unit vector per text."""
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def write_kb(root) -> KBHandle:
    ids = [p.paper_id for p in PAPERS]
    emb = np.stack([embed(p.title) for p in PAPERS])
    save_graph(build_graph(PAPERS, emb, reviews=list(PAPER_REVIEWS.values()), k=2), str(root / "graph.json"))
    np.save(root / "embeddings.npy", emb)
    np.save(root / "topic.npy", embed(REQUEST.topic))
    (root / "ids.json").write_text(json.dumps(ids))
    (root / "papers.json").write_text(json.dumps({p.paper_id: p.model_dump() for p in PAPERS}))
    (root / "reviews.json").write_text(json.dumps({k: r.model_dump() for k, r in PAPER_REVIEWS.items()}))
    return KBHandle(graph_path=str(root / "graph.json"), emb_path=str(root / "embeddings.npy"),
                    ids_path=str(root / "ids.json"), meta_path=str(root / "papers.json"),
                    reviews_path=str(root / "reviews.json"), topic_emb_path=str(root / "topic.npy"))


class LabServer:
    """Fake LLM server for every role, recognised by its system prompt."""

    def __init__(self):
        self.calls: dict[str, int] = {}

    def _count(self, role):
        self.calls[role] = self.calls.get(role, 0) + 1

    def __call__(self, spec, system, prompt, schema):
        cand = {"statement": STATEMENT, "testable_prediction": "Accuracy on TruthfulQA is higher with the verifier.",
                "rationale": "P1 and P2", "supporting_paper_ids": ["P1", "P2"], "assumptions": ["subset is representative"],
                "evidence_support": 0.7, "feasibility": 0.8, "llm_judge": 0.7}
        if "synthesis lead" in system:
            self._count("lead")
            reply = {"hypotheses": [cand]}
        elif "a critic" in system:
            self._count("critic")
            reply = {"message": "check compute", "critiques": [{"target": "H", "issue": "compute", "suggestion": "match"}]}
        elif "a researcher" in system:
            self._count("researcher")
            reply = {"message": "idea", "hypotheses": [cand]}
        elif system.startswith("You decide whether"):                  # F.1 evidence label
            self._count("label")
            abstract = re.search(r"Abstract: (.*)", prompt).group(1)
            reply = {"reason": "r", "direction": "support", "type": "direct", "quote": abstract.split(". ")[-1]}
        elif "peer reviewer" in system:                                  # F.2
            self._count("reviewer")
            first = "Open tasks: none" in prompt and self.calls["reviewer"] == 1
            reply = {"strengths": ["paired seeds"], "weaknesses": ["E1: baseline not compute-matched"],
                     "questions": [], "closed_task_ids": [],
                     "new_tasks": [{"text": "Add a compute-matched baseline", "type": "baseline", "severity": "major"}]
                     if first else [],
                     "scores": {"novelty": 6, "soundness": 6, "evidence": 6, "clarity": 7, "overall": 6}}
        elif "design experiments" in system:                             # E
            self._count("experimenter")
            reply = {"design": "Compare the verifier against self-verification on TruthfulQA over 3 seeds."}
        else:
            raise AssertionError(f"unexpected LLM role: {system[:60]}")
        return json.dumps(reply), 10, 10


@pytest.fixture
def fake_llm(monkeypatch):
    server = LabServer()
    monkeypatch.setattr(llm_client, "_default_client",
                        LLMClient(cache=Cache(":memory:"), provider=server, sleep=lambda s: None))
    return server


def test_real_modules_run_end_to_end(tmp_path, fake_llm):
    m = Modules()                                            # real C, D, E, F entry points
    m.run_module_b = lambda request: ModuleBResult(kb=write_kb(tmp_path), reviews=list(PAPER_REVIEWS.values()),
                                                   conflicts=[CONFLICT])
    m.embed_text = embed
    m.sim_params = lambda rng_seed: SimParams(p_fail=0.0, rng_seed=rng_seed)
    m.policy = lambda: LinUCB(alpha=0.3)                     # untrained but real bandit (no weights file needed)
    m.generate_report = lambda state: generate_report(state, out_dir=tmp_path / "report")

    state = run_lab(REQUEST, m)

    # C: real gap mining + discussion; duplicates of the same statement collapse into H1
    assert state["gaps"] and next(iter(state["gaps"].values())).source == "conflict"
    assert list(state["hypotheses"]) == ["H1"] and state["hypotheses"]["H1"].statement == STATEMENT
    assert fake_llm.calls["lead"] >= 1 and fake_llm.calls["critic"] >= 1
    # D.CSP: real solver on B's graph, dataset license from config.DATASET_CATALOG
    p = state["proposals"]["PR-H1"]
    assert (p.dataset, p.method, p.baselines, p.metric) == ("truthfulqa", "verifier agent",
                                                            ["self verification"], "accuracy")
    # F.Belief: quote-checked literature labels for the supporting papers, then experiments
    assert {"H1:P1", "H1:P2"} <= set(state["evidence"])
    assert state["experiments"]["E1"].design.startswith("Compare the verifier")
    # E -> F.Reviewer -> D.RL loop until MAX_ROUNDS; every decision allowed by the tracker and rewarded
    assert state["round"] == 3 and state["stop_reason"] == "reached 3 rounds"
    assert state["reviews"][0].revision_tasks[0].id == "T1"
    steps = list(state["rl_log"].values())
    assert len(steps) == 2 and all(s.action.type in s.allowed and s.reward is not None for s in steps)
    assert state["budget_left"] < 1.0
    # A: report built from the ledger
    report = Path(state["report_path"])
    tex = (tmp_path / "report" / "report.tex").read_text()
    assert "PR-H1" in tex and "Research controller" in tex and "Citation check" in tex
    if shutil.which("latexmk"):
        assert report.suffix == ".pdf" and report.stat().st_size > 10_000
