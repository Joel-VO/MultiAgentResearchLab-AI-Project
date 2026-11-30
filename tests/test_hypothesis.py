# Offline tests for Module C (module_C_hypothesis/hypothesizer.py). No Ollama: a fake server answers
# per agent role. The KB is built on disk from the DESIGN.md Section 7 samples with Module B's graph builder.
# Run from the repo root: "pytest tests/test_hypothesis.py"
import json

import numpy as np
import pytest

from module_A_tooling.cache import Cache
from module_A_tooling.llm_client import LLMClient
from module_A_tooling.schemas import Budget, Gap, ResearchRequest, Resources
from module_B_literature_kg.b3.b3_graph import build_graph
from module_B_literature_kg.interface import Conflict, KBHandle, open_kb, save_graph
from module_C_hypothesis.hypothesizer import (hypothesise, kb_vocabulary, mine_gaps,
                                              normalize_candidate, select_gaps)
from module_C_hypothesis.classes import CandidateDraft
from module_E_experimenter.samples import PAPER_REVIEWS, PAPERS

REQUEST = ResearchRequest(topic="Improve the factual reliability of QA with a verification agent",
                          seed_papers=["2309.11495"], budget=Budget(max_papers=10),
                          resources=Resources(compute_budget_gpu_hours=10, time_budget_hours=24,
                                              licenses_allowed=["mit"]))
CONFLICT = Conflict(id="CF-F1", type="finding", paper_ids=["P1", "P4"], summary="P1 gains, P4 none",
                    evidence_text="matched compute", claim_a="gain", claim_b="no gain")


@pytest.fixture
def kb_handle(tmp_path):
    ids = [p.paper_id for p in PAPERS]
    emb = np.random.default_rng(0).normal(size=(len(ids), 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    graph = build_graph(PAPERS, emb, reviews=list(PAPER_REVIEWS.values()), k=2)
    save_graph(graph, str(tmp_path / "graph.json"))
    np.save(tmp_path / "embeddings.npy", emb)
    np.save(tmp_path / "topic.npy", emb[0])                       # P1 is the most topical paper
    (tmp_path / "ids.json").write_text(json.dumps(ids))
    (tmp_path / "papers.json").write_text(json.dumps({p.paper_id: p.model_dump() for p in PAPERS}))
    (tmp_path / "reviews.json").write_text(json.dumps({k: r.model_dump() for k, r in PAPER_REVIEWS.items()}))
    return KBHandle(graph_path=str(tmp_path / "graph.json"), emb_path=str(tmp_path / "embeddings.npy"),
                    ids_path=str(tmp_path / "ids.json"), meta_path=str(tmp_path / "papers.json"),
                    reviews_path=str(tmp_path / "reviews.json"), topic_emb_path=str(tmp_path / "topic.npy"))


def candidate(statement, papers=("P1",), support=0.6):
    return {"statement": statement, "testable_prediction": f"If true, {statement.lower()} shows on TruthfulQA.",
            "rationale": "r", "supporting_paper_ids": list(papers), "assumptions": ["a"],
            "evidence_support": support, "feasibility": 0.8, "llm_judge": 0.7}


class RoleServer:
    """Fake LLM server: answers by the agent role named in the system prompt; counts calls per role."""

    def __init__(self, lead_reply=None):
        self.calls = {"researcher": 0, "critic": 0, "lead": 0}
        self.lead_reply = lead_reply
        self.prompts = []

    def __call__(self, spec, system, prompt, schema):
        self.prompts.append(prompt)
        if "synthesis lead" in system:
            self.calls["lead"] += 1
            reply = self.lead_reply if self.lead_reply is not None else {"hypotheses": [
                candidate("verifier agent improves accuracy over self-verification on TruthfulQA",
                          papers=("P1", "P2", "P99"), support=1.7)]}
        elif "a critic" in system:
            self.calls["critic"] += 1
            reply = {"message": "P4 suggests no gain", "critiques": [
                {"target": "H", "issue": "compute not matched", "suggestion": "match compute"}]}
        else:
            self.calls["researcher"] += 1
            reply = {"message": "proposal", "hypotheses": [candidate("Researcher idea on accuracy")]}
        return (reply if isinstance(reply, str) else json.dumps(reply)), 0, 0


def client(server):
    return LLMClient(cache=Cache(":memory:"), provider=server, sleep=lambda s: None)


# ---------------------------------------------------------------- mine_gaps


def test_mine_gaps_covers_all_sources_with_valid_ids(kb_handle):
    gaps = mine_gaps(kb_handle, list(PAPER_REVIEWS.values()), [CONFLICT], REQUEST)
    sources = {g.source for g in gaps}
    assert {"conflict", "future_work", "sparse_region"} <= sources
    assert gaps[0].source == "conflict" and gaps[0].paper_ids == ["P1", "P4"]
    assert [g.id for g in gaps] == [f"G{i}" for i in range(1, len(gaps) + 1)]
    assert all(set(g.paper_ids) <= {"P1", "P2", "P3", "P4"} and g.paper_ids for g in gaps)


def test_missing_combination_needs_two_papers_each(kb_handle):
    gaps = mine_gaps(kb_handle, list(PAPER_REVIEWS.values()), [], REQUEST)
    combos = [g for g in gaps if g.source == "missing_combination"]
    # methods in 2 papers: self-verification (P1, P4), retrieval (P2, P3); truthfulqa (P1, P4), accuracy
    # (P1, P2, P4). retrieval is never used with truthfulqa -> the only gap; P2 pairs it with accuracy.
    assert [(("'retrieval'" in g.description), ("'truthfulqa'" in g.description)) for g in combos] == [(True, True)]
    assert combos[0].paper_ids == ["P1", "P2", "P3", "P4"]


def test_mine_gaps_respects_max_gaps(kb_handle):
    assert len(mine_gaps(kb_handle, [], [CONFLICT], REQUEST, max_gaps=2)) <= 2


def test_select_gaps_is_diverse(kb_handle):
    gaps = mine_gaps(kb_handle, [], [CONFLICT], REQUEST)
    picked = select_gaps(gaps, 2, open_kb(kb_handle))
    assert [g.source for g in picked] == ["conflict", "future_work"]


def test_vocabulary_lists_kb_names(kb_handle):
    vocab = kb_vocabulary(open_kb(kb_handle))
    assert "self verification" in vocab["method"] and "truthfulqa" in vocab["dataset"]


# ---------------------------------------------------------------- hypothesise


def test_hypothesise_runs_the_discussion_and_scores(kb_handle):
    server = RoleServer()
    gaps = [Gap(id="G1", source="conflict", description="P1 vs P4", paper_ids=["P1", "P4"])]
    hyps = hypothesise(kb_handle, [], [CONFLICT], REQUEST, gaps, n_agents=3, k_iterations=2,
                       client=client(server))
    # 3 agents = 2 researchers + 1 critic, 2 rounds, then 1 lead call
    assert server.calls == {"researcher": 4, "critic": 2, "lead": 1}
    assert len(hyps) == 1 and hyps[0].id == "H1" and hyps[0].gap_ids == ["G1"]
    assert hyps[0].supporting_paper_ids == ["P1", "P2"]                    # invented P99 dropped
    assert hyps[0].score_parts["evidence_support"] == 1.0                  # clamped from 1.7
    assert hyps[0].score_parts["novelty"] == 0.5                           # no embed_fn
    assert 0 <= hyps[0].score <= 1
    # agents saw the evidence, the vocabulary and the earlier critiques
    assert "[P4]" in server.prompts[0] and "KB VOCABULARY" in server.prompts[0]
    assert "CRITIQUE of" in server.prompts[3]                              # round-2 researcher


def test_lead_failure_falls_back_to_researcher_candidates(kb_handle):
    server = RoleServer(lead_reply="not json")
    gaps = [Gap(id="G1", source="future_work", description="external verifier", paper_ids=["P1"])]
    hyps = hypothesise(kb_handle, [], [], REQUEST, gaps, n_agents=2, k_iterations=1, client=client(server))
    assert [h.statement for h in hyps] == ["Researcher idea on accuracy"]


def test_only_max_gaps_are_discussed(kb_handle):
    server = RoleServer()
    gaps = mine_gaps(kb_handle, [], [CONFLICT], REQUEST)
    hypothesise(kb_handle, [], [CONFLICT], REQUEST, gaps, n_agents=2, k_iterations=1, max_gaps=2,
                client=client(server))
    assert server.calls["lead"] == 2


def test_novelty_uses_embeddings_and_dedupes(kb_handle):
    server = RoleServer(lead_reply={"hypotheses": [candidate("A verifier helps"), candidate("a  VERIFIER helps")]})
    gaps = [Gap(id="G1", source="future_work", description="x", paper_ids=["P1"])]
    kb = open_kb(kb_handle)
    hyps = hypothesise(kb_handle, [], [], REQUEST, gaps, n_agents=2, k_iterations=1, client=client(server),
                       embed_fn=lambda text: kb.embeddings[1])              # cosine 1 to P2
    assert len(hyps) == 1 and hyps[0].score_parts["novelty"] == pytest.approx(0.0, abs=1e-6)


def test_normalize_candidate_rejects_empty_and_clamps():
    c = CandidateDraft(**candidate("S"))
    assert normalize_candidate(c.model_copy(update={"statement": " "}), {"P1"}, "G1") is None
    out = normalize_candidate(c.model_copy(update={"feasibility": -2.0}), {"P1"}, "G1")
    assert out["feasibility"] == 0.0 and out["supporting_paper_ids"] == ["P1"]


def test_bad_settings_raise(kb_handle):
    with pytest.raises(ValueError):
        hypothesise(kb_handle, [], [], REQUEST, [], n_agents=1)
