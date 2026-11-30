# Offline tests for Module A's report rules (module_A_tooling/report.py): LaTeX safety, the citation check,
# the preliminary-wording rule, and a full render + compile from a small run state.
# Run from the repo root: "pytest tests/test_report.py"
import json
import shutil

import numpy as np
import networkx as nx
import pytest

from module_A_tooling import ledger as L
from module_A_tooling.report import Checker, check_citations, generate_report, render_tex, soften, tex
from module_A_tooling.schemas import (BeliefState, ConstraintReport, ExperimentResult, LedgerEntry, Proposal,
                                      ResearchRequest, Resources)
from module_B_literature_kg.interface import KBHandle, save_graph
from module_E_experimenter.samples import HYPOTHESIS, PAPER_REVIEWS, PAPERS


def test_tex_escapes_specials_and_folds_unicode():
    assert tex("50% of A&B cost $3 #1 a_b {x} ~ ^ \\") == \
        r"50\% of A\&B cost \$3 \#1 a\_b \{x\} \textasciitilde{} \textasciicircum{} \textbackslash{}"
    assert tex("“Café” – α ≥ 0.5") == r'"Cafe" - alpha \textgreater{}= 0.5'
    assert tex(None) == ""


def test_check_citations_splits_valid_and_invalid():
    c = check_citations("P1 and P7 disagree; see E2 and E9.", {"P1", "E2"})
    assert c.valid == ["P1", "E2"] and c.invalid == ["P7", "E9"]


def test_checker_removes_invalid_citations_and_logs_them():
    chk = Checker({"P1", "E1"})
    assert chk.text("P1 beats P99 (E1)", "L-x") == "P1 beats [citation removed] (E1)"
    assert chk.ids(["P1", "P42", "L-H1"], "L-y") == ["P1", "L-H1"]
    assert chk.removed == [("P99", "L-x"), ("P42", "L-y")]


def test_preliminary_claims_are_never_worded_as_settled():
    text, hits = soften("The gain is established and Proven; this confirms H1.")
    assert text == "The gain is suggested and Suggested; this indicates H1." and len(hits) == 3
    chk = Checker(set())
    assert "established" in chk.text("an established effect", "a", preliminary=False)
    assert "established" not in chk.text("an established effect", "b", preliminary=True)
    assert chk.softened == [("established", "b")]


def _state(tmp_path, preliminary=True):
    ids = [p.paper_id for p in PAPERS]
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(ids, type="paper")
    graph.add_node("dataset:truthfulqa", type="dataset", name="TruthfulQA")
    graph.add_edge("P1", "dataset:truthfulqa", kind="has_dataset")
    save_graph(graph, str(tmp_path / "graph.json"))
    np.save(tmp_path / "embeddings.npy", np.eye(len(ids)))
    np.save(tmp_path / "topic.npy", np.full(len(ids), 0.5))
    (tmp_path / "ids.json").write_text(json.dumps(ids))
    (tmp_path / "papers.json").write_text(json.dumps({p.paper_id: p.model_dump() for p in PAPERS}))
    (tmp_path / "reviews.json").write_text(json.dumps({k: r.model_dump() for k, r in PAPER_REVIEWS.items()}))
    kb = KBHandle(graph_path=str(tmp_path / "graph.json"), emb_path=str(tmp_path / "embeddings.npy"),
                  ids_path=str(tmp_path / "ids.json"), meta_path=str(tmp_path / "papers.json"),
                  reviews_path=str(tmp_path / "reviews.json"), topic_emb_path=str(tmp_path / "topic.npy"))
    belief = BeliefState(hypothesis_id="H1", alpha=3, beta=1.5, mean=0.67, ci_low=0.3, ci_high=0.93,
                         total_weight=2.5, preliminary=preliminary)
    proposal = Proposal(id="PR-H1", hypothesis_id="H1", research_question="q", dataset="TruthfulQA",
                        method="verifier_agent & co", baselines=["self-verification"], metric="accuracy",
                        constraint_report=ConstraintReport(satisfied=["novelty"]))
    run = ExperimentResult(id="E1", proposal_id="PR-H1", hypothesis_id="H1", design="d", mode="simulated",
                           metrics={"accuracy": [0.62, 0.61, 0.63]}, baseline_metrics={"accuracy": [0.6, 0.6, 0.6]},
                           seeds=[0, 1, 2], status="ok")
    ledger = [*L.hypothesis_entries(HYPOTHESIS), L.belief_entry(belief),
              LedgerEntry(id="L-claim", claim="It is established that P1 and P99 agree (100% sure).", tag="fact",
                          source_ids=["P1", "P99"], produced_by="test", hypothesis_id="H1"),
              LedgerEntry(id="L-CF", claim="P1 and P4 conflict.", tag="fact", source_ids=["P1", "P4"],
                          produced_by="B.conflicts")]
    request = ResearchRequest(id="RQ-test", topic="Verification & QA: 100% reliable?", seed_papers=["2309.11495"],
                              resources=Resources(compute_budget_gpu_hours=5, time_budget_hours=5,
                                                  licenses_allowed=["mit"]))
    return {"request": request, "kb": kb, "round": 1, "stop_reason": "reached 1 rounds", "budget_left": 0.9,
            "hypotheses": {"H1": HYPOTHESIS}, "beliefs": {"H1": belief}, "proposals": {"PR-H1": proposal},
            "experiments": {"E1": run}, "ledger": ledger, "selected_hypothesis_id": "H1", "reviews": [],
            "revision_tasks": {}, "closed_task_ids": [], "rejections": [], "rl_log": {}, "gaps": {}}


def test_render_applies_the_rules(tmp_path):
    out = render_tex(_state(tmp_path))
    assert r"Verification \& QA: 100\% reliable?" in out
    assert "[citation removed]" in out and "P99" in out.split("Report integrity")[1]   # only in the log section
    assert "It is suggested that P1" in out and "established" not in out.split("Report integrity")[0]
    assert "PRELIMINARY" in out and r"verifier\_agent \& co" in out
    assert r"\item[P1]" in out and r"\item[P4]" in out                     # references: cited papers only
    assert r"\item[P3]" not in out


def test_not_preliminary_keeps_wording(tmp_path):
    out = render_tex(_state(tmp_path, preliminary=False))
    assert "It is established that P1" in out


@pytest.mark.skipif(shutil.which("latexmk") is None, reason="no TeX installation")
def test_generate_report_compiles_a_pdf(tmp_path):
    path = generate_report(_state(tmp_path), out_dir=tmp_path / "report")
    assert path.suffix == ".pdf" and path.read_bytes()[:4] == b"%PDF"
    assert (tmp_path / "report" / "report.tex").exists()


def test_generate_report_without_compile_returns_tex(tmp_path):
    path = generate_report(_state(tmp_path), out_dir=tmp_path / "r", compile=False)
    assert path.name == "report.tex"
