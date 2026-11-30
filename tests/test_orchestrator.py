# Offline tests for the LangGraph orchestration (module_A_tooling/orchestrator.py). No Ollama,
# internet or embedding model: B, C, D and the LLM calls of F are stubs that return the
# contract types, built from the DESIGN.md Section 7 samples. E, F.Belief maths, F's rule-based
# review, the D.1 tracker and the D.3 controller plumbing are the real code; the bandit is replaced
# by a scripted policy so every branch of the loop is deterministic.
# Run from the root directory: "pytest tests/test_orchestrator.py"

import functools
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import module_A_tooling.orchestrator as orch
from module_A_tooling.orchestrator import (ContractError, Modules, ProposalRejection, _entry,
                                           run_lab, write_placeholder_report)
from module_A_tooling.schemas import (Evidence, Gap, ResearchRequest, Resources, Review, RevisionTask)
from module_B_literature_kg.interface import KBHandle, ModuleBResult, save_graph
from module_D_workflow_csp_rl.rl_controller import ACTIONS
from module_E_experimenter.runner import SimParams, run_experiment
from module_E_experimenter.samples import HYPOTHESIS, PAPER_REVIEWS, PAPERS, PROPOSAL
from module_F_reviewer_belief.reviewer import fallback_review

REQUEST = ResearchRequest(
    topic="Improve the factual reliability of question answering with a verification agent",
    seed_papers=["2309.11495", "Self-Refine"],
    resources=Resources(compute_budget_gpu_hours=10, time_budget_hours=24, licenses_allowed=["mit"]))

H2 = HYPOTHESIS.model_copy(update={"id": "H2", "statement": "Longer prompts reduce hallucination."})


class ScriptedPolicy:
    """Stands in for LinUCB: the first allowed action of a preference list. Records every update."""

    def __init__(self, *preference):
        self.preference, self.updates = list(preference), []

    def select(self, x, allowed):
        names = [ACTIONS[a] for a in allowed]
        for p in self.preference:
            if p in names:
                return ACTIONS.index(p)
        return allowed[0]

    def update(self, a, x, r):
        self.updates.append((ACTIONS[a], r))


def write_kb(root: Path) -> KBHandle:
    """A KB on disk in the Module B format, holding the four sample papers."""
    ids = [p.paper_id for p in PAPERS]
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(ids, type="paper")
    save_graph(graph, str(root / "graph.json"))
    np.save(root / "embeddings.npy", np.eye(len(ids)))
    np.save(root / "topic.npy", np.full(len(ids), 0.5))
    (root / "ids.json").write_text(json.dumps(ids))
    (root / "papers.json").write_text(json.dumps({p.paper_id: p.model_dump() for p in PAPERS}))
    (root / "reviews.json").write_text(json.dumps({k: r.model_dump() for k, r in PAPER_REVIEWS.items()}))
    return KBHandle(graph_path=str(root / "graph.json"), emb_path=str(root / "embeddings.npy"),
                    ids_path=str(root / "ids.json"), meta_path=str(root / "papers.json"),
                    reviews_path=str(root / "reviews.json"), topic_emb_path=str(root / "topic.npy"))


def stub_modules(tmp_path: Path, proposals=None, policy=None, **overrides) -> Modules:
    calls = {"b_count": 0}

    def run_module_b(request):
        calls["b"] = request
        calls["b_count"] += 1
        return ModuleBResult(kb=write_kb(tmp_path), reviews=list(PAPER_REVIEWS.values()), conflicts=[])

    def mine_gaps(kb, reviews, conflicts, request):
        calls["c"] = (kb, reviews, conflicts, request)
        return [Gap(id="G1", source="future_work", description="external verifier", paper_ids=["P1"])]

    def literature_evidence(h, paper, review, proposal):
        return Evidence(id=f"{h.id}:{paper.paper_id}", hypothesis_id=h.id, source_id=paper.paper_id,
                        direction="support", type="direct", reliability=0.8, similarity=0.6)

    def review(hypothesis, proposal, results, belief, open_tasks, review_id, used_task_ids=(), ledger=()):
        calls.setdefault("used_task_ids", []).append(list(used_task_ids))
        calls.setdefault("ledger_sizes", []).append(len(list(ledger)))
        return fallback_review(hypothesis, results, belief, open_tasks, review_id, used_task_ids)

    the_policy = policy or ScriptedPolicy("add_baseline", "run_experiment")
    m = Modules(
        run_module_b=run_module_b,
        mine_gaps=mine_gaps,
        hypothesise=lambda kb, reviews, conflicts, request, gaps, embed_fn=None: [
            HYPOTHESIS.model_copy(update={"status": "candidate"}), H2],
        build_proposals=lambda hyps, kb, resources: (
            [PROPOSAL] if proposals is None else proposals,
            [ProposalRejection(hypothesis_id="H2", reasons=["license: removed all 1 candidate datasets"])]),
        embed_text=lambda text: np.zeros(len(PAPERS)),
        candidate_paper_ids=lambda h, kb, conflicts, k=5, exclude=(): [
            p for p in h.supporting_paper_ids if p not in set(exclude)],
        literature_evidence=literature_evidence,
        sim_params=lambda rng_seed: SimParams(p_fail=0.0, rng_seed=rng_seed),
        run_experiment=functools.partial(run_experiment, use_llm=False),
        review=review,
        policy=lambda: the_policy,
        generate_report=lambda state: write_placeholder_report(state, tmp_path),
    )
    for k, v in overrides.items():
        setattr(m, k, v)
    m.calls = calls
    m.the_policy = the_policy
    return m


def test_full_run_passes_data_between_modules(tmp_path):
    m = stub_modules(tmp_path)
    state = run_lab(REQUEST, m)

    # B -> C: C receives B's KB handle, reviews and the request
    kb, reviews, conflicts, request = m.calls["c"]
    assert kb == state["kb"] and len(reviews) == 4 and conflicts == [] and request.topic == REQUEST.topic
    # D: accepted proposal stored, rejection kept for C and marked on the hypothesis
    assert list(state["proposals"]) == ["PR1"]
    assert state["rejections"][0].hypothesis_id == "H2" and state["hypotheses"]["H2"].status == "rejected"
    # F.Belief picks the hypothesis that has a proposal
    assert state["selected_hypothesis_id"] == "H1" and state["hypotheses"]["H1"].status == "selected"
    # E1 main run; R1 asks for a baseline (T1), E2 runs it, R2 closes it (the rule-based review raises no
    # new baseline task while T1 is still open), so with no baseline task left the policy repeats the main run
    assert list(state["experiments"]) == ["E1", "E2", "E3"]
    assert [(x.kind, x.task_id) for x in state["experiments"].values()] == [("main", None), ("baseline", "T1"),
                                                                          ("main", None)]
    assert [r.id for r in state["reviews"]] == ["R1", "R2", "R3"]
    assert state["closed_task_ids"] == ["T1"]
    assert state["round"] == 3 and state["stop_reason"] == "reached 3 rounds"
    # budget: three runs at 0.10 each
    assert state["budget_left"] == pytest.approx(0.7)
    # D.1 tracker recorded every action as a workflow task
    assert {t: state["tasks"][t].status for t in state["tasks"]} == {
        "W-run_experiment-main-1": "done", "W-add_baseline-T1": "done", "W-run_experiment-main-2": "done"}
    # D.3: two decisions, both rewarded (the second at the final controller step) and used to update the policy
    steps = list(state["rl_log"].values())
    assert [s.action.type for s in steps] == ["add_baseline", "run_experiment"]
    assert all(s.reward is not None for s in steps) and len(m.the_policy.updates) == 2
    assert "add_baseline" in steps[0].allowed and "revise_hypothesis" not in steps[0].allowed
    # belief from literature (P1, P2) and all three experiments
    assert {"H1:P1", "H1:P2", "H1:E1", "H1:E2", "H1:E3"} <= set(state["evidence"])
    # ledger: every module wrote it; the reviewer was given the hypothesis's excerpt
    ids = {e.id for e in state["ledger"]}
    assert {"L-H1", "L-PR1", "L-reject-H2", "L-EV-H1:P1", "L-E1", "L-belief-H1", "L-H1-simulated",
            "L-RL-1"} <= ids
    assert all(n > 0 for n in m.calls["ledger_sizes"])
    report = Path(state["report_path"]).read_text()
    assert "H1 [selected]" in report and "rejected H2" in report and "E2 [baseline] ok for T1" in report


def test_reviewer_is_told_every_issued_task_id(tmp_path):
    m = stub_modules(tmp_path)
    run_lab(REQUEST, m)
    assert m.calls["used_task_ids"] == [[], ["T1"], ["T1"]]     # closed T1 still counts as used


def test_default_modules_bind_the_csp_license_policy():
    assert Modules().build_proposals.keywords == {"allow_unknown_license": True}


def test_max_rounds_stops_the_loop(tmp_path):
    state = run_lab(REQUEST, stub_modules(tmp_path), max_rounds=1)
    assert list(state["experiments"]) == ["E1"] and state["stop_reason"] == "reached 1 rounds"
    assert not state.get("rl_log")


def test_failed_run_is_requeued_masked_when_exhausted_and_review_skipped(tmp_path):
    m = stub_modules(tmp_path, policy=ScriptedPolicy("add_baseline", "run_experiment"),
                     sim_params=lambda rng_seed: SimParams(p_fail=0.0 if rng_seed == 1 else 1.0, rng_seed=rng_seed))
    state = run_lab(REQUEST, m, max_rounds=4)
    assert [x.status for x in state["experiments"].values()] == ["ok", "failed", "failed", "failed"]
    w = state["tasks"]["W-add_baseline-T1"]
    assert (w.status, w.attempts, w.params.get("reduced_batch")) == ("failed", 2, True)   # retried once, then gave up
    assert "L-W-add_baseline-T1-requeue" in {e.id for e in state["ledger"]}
    assert [r.id for r in state["reviews"]] == ["R1"]                    # failed runs: reviewer skipped
    steps = list(state["rl_log"].values())
    assert [s.action.type for s in steps] == ["add_baseline", "add_baseline", "run_experiment"]
    assert "add_baseline" not in steps[-1].allowed                       # exhausted task is masked


def test_read_paper_branch_labels_unread_papers(tmp_path):
    m = stub_modules(tmp_path, policy=ScriptedPolicy("read_paper"),
                     candidate_paper_ids=lambda h, kb, conflicts, k=5, exclude=(): [
                         p for p in (["P1", "P2"] if not exclude else ["P1", "P2", "P3", "P4"]) if p not in set(exclude)])
    state = run_lab(REQUEST, m)
    assert {"H1:P3", "H1:P4"} <= set(state["evidence"])
    assert [s.action.type for s in state["rl_log"].values()] == ["read_paper", "read_paper"]
    assert state["budget_left"] == pytest.approx(1.0 - 0.10 - 2 * 0.02)


def test_revise_and_address_branches(tmp_path):
    def review(hypothesis, proposal, results, belief, open_tasks, review_id, used_task_ids=(), ledger=()):
        tasks = [RevisionTask(id="T1", text="Narrow the claim to TruthfulQA", type="revise_hypothesis",
                              severity="major"),
                 RevisionTask(id="T2", text="Explain the setting", type="other", severity="minor")]
        return Review(id=review_id, hypothesis_id=hypothesis.id, weaknesses=["claim too broad"],
                      revision_tasks=tasks if review_id == "R1" else [], scores={"overall": 5.0})

    def revise(h, task_text, weaknesses, kb, request, embed_fn=None):
        assert task_text == "Narrow the claim to TruthfulQA" and weaknesses == ["claim too broad"]
        return h.model_copy(update={"statement": "A verifier improves accuracy on TruthfulQA.",
                                    "status": "revised"})

    m = stub_modules(tmp_path, policy=ScriptedPolicy("revise_hypothesis", "address_comment"),
                     review=review, revise_hypothesis=revise)
    state = run_lab(REQUEST, m)
    h = state["hypotheses"]["H1"]
    assert (h.status, h.statement) == ("revised", "A verifier improves accuracy on TruthfulQA.")
    assert state["closed_task_ids"] == ["T1", "T2"]
    assert state["evidence"]["H1:E1"].direction == "neutral"            # old run no longer tests the claim
    ids = {e.id for e in state["ledger"]}
    assert "L-T2-addressed" in ids and any(i.startswith("L-H1-rev") for i in ids)


def test_no_proposal_goes_straight_to_report(tmp_path):
    state = run_lab(REQUEST, stub_modules(tmp_path, proposals=[]))
    assert not state["experiments"] and not state["reviews"]
    assert state["stop_reason"] == "no hypothesis passed the CSP"
    assert Path(state["report_path"]).exists()


def test_checkpoint_resumes_after_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(orch, "run_dir", lambda rid: tmp_path)
    request = REQUEST.model_copy(update={"id": "RQ-resume-test"})
    m = stub_modules(tmp_path)
    real = m.run_experiment

    def crash_once(*a, **kw):
        if not m.calls.get("crashed"):
            m.calls["crashed"] = True
            raise RuntimeError("power cut")
        return real(*a, **kw)

    m.run_experiment = crash_once
    with pytest.raises(RuntimeError, match="power cut"):
        run_lab(request, m, checkpoint=True)
    state = run_lab(request, m, checkpoint=True)          # resumes at E_experiment, B is not run again
    assert m.calls["b_count"] == 1 and state["stop_reason"] == "reached 3 rounds"
    with pytest.raises(ContractError, match="already finished"):
        run_lab(request, m, checkpoint=True)


def test_wrong_output_shape_names_the_module(tmp_path):
    m = stub_modules(tmp_path, run_module_b=lambda request: {"reviews": [], "conflicts": []})
    with pytest.raises(ContractError, match="Module B run_module_b .*ModuleBResult"):
        run_lab(REQUEST, m)


def test_rejected_proposal_in_wrong_format(tmp_path):
    m = stub_modules(tmp_path)
    m.build_proposals = lambda hyps, kb, resources: ([PROPOSAL], [{"hypothesis_id": "H2", "rejection_reasons": ["x"]}])
    with pytest.raises(ContractError, match="Module D build_proposals \\(rejected\\)"):
        run_lab(REQUEST, m)


def test_missing_entry_point_is_reported(tmp_path):
    m = stub_modules(tmp_path, mine_gaps=_entry("module_C_hypothesis.no_such_file:mine_gaps"))
    with pytest.raises(ContractError, match="cannot load module_C_hypothesis.no_such_file:mine_gaps"):
        run_lab(REQUEST, m)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
