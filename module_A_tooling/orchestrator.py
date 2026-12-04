"""
LangGraph orchestration of Modules A to F (DESIGN.md Section 6).sys

    START → B → C → D.CSP ─(no proposal)────────────────────────────────────────────→ A.report → END
                      └──→ F.Belief → E ──→ F.Reviewer → D.RL ─(stop)──────────────→ A.report
                                      ↑                     │
                     E / F.read_paper / C.revise / D.address ←┘ (action chosen by LinUCB, masked by D.1)

Each node calls module steps through `Modules`, checks every output against its contract (`conform`,
INTEGRATION.md), writes the evidence ledger, and returns only the LabState keys it owns.

D.RL (the `controller` node): builds one workflow Task per action type (D.1 tracker), masks the actions whose
preconditions or budget fail, featurizes the state (9-dim, DESIGN D.3), lets LinUCB pick the action type,
picks the target task by rule, and rewards the previous decision once its effect has been reviewed.
A failed run is re-queued by the tracker with a reduced batch size (replanning). The reviewer is skipped when
the last action produced nothing new (DESIGN 9.1 #3).

Run from the repo root:
    python -m module_A_tooling.orchestrator --topic "..." --seed 2309.11495 --seed 2303.17651 --max-papers 20
"""
import argparse
import functools
import importlib
import operator
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Iterator, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from module_A_tooling import ledger as L
from module_A_tooling.llm_client import LLMConfigError
from module_A_tooling.config import (ACTION_COSTS, BELIEF_K_CLOSEST, CHECKPOINT_DB, DEFAULT_LICENSES,
                                     EXPERIMENT_MODE, MAX_ROUNDS, RL_ONLINE_UPDATE, run_dir)
from module_A_tooling.schemas import (Action, BeliefState, Budget, Evidence, ExperimentResult, Gap,
                                      Hypothesis, LedgerEntry, Proposal, ProposalRejection, ResearchRequest,
                                      Resources, Review, RevisionTask, RLStep, Task, upsert)
from module_B_literature_kg.interface import (Conflict, KBHandle, ModuleBResult, PaperReview,
                                              open_kb)

SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}
DOC = "INTEGRATION.md"                                       # what each module must return


# --------------------------------------------------------------------------- contracts


class ContractError(RuntimeError):
    """A module's output does not match its contract, or its entry point cannot be loaded."""


def conform(value: Any, model: type[BaseModel], producer: str) -> BaseModel:
    """Checks a module's output at the hand-off, before it goes into LabState.

    The output is dumped to a dict and re-validated as `model`, so fields are compared, not classes.
    Extra fields are dropped; missing or invalid ones stop the run with a ContractError naming the
    producer, the expected type and the field that failed.
    """
    data = value.model_dump() if isinstance(value, BaseModel) else value
    try:
        return model.model_validate(data)
    except ValidationError as e:
        raise ContractError(f"{producer} returned {type(value).__name__}, which does not match "
                            f"{model.__name__} (see {DOC}):\n{e}") from e


def conform_list(values: Any, model: type[BaseModel], producer: str) -> list:
    if not isinstance(values, (list, tuple)):
        raise ContractError(f"{producer} must return a list of {model.__name__}, "
                            f"got {type(values).__name__} (see {DOC})")
    return [conform(v, model, producer) for v in values]


# --------------------------------------------------------------------------- state


class LabState(TypedDict, total=False):
    """Graph state. Collections are dicts keyed by ID (merged with upsert); lists are append-only."""
    request: ResearchRequest
    round: int                                                    # finished review rounds
    stop_reason: Optional[str]
    budget_left: float                                            # run-budget units (Resources.run_budget)
    # B
    kb: KBHandle
    paper_reviews: Annotated[dict[str, PaperReview], upsert]      # keyed by paper_id
    conflicts: Annotated[dict[str, Conflict], upsert]
    # C
    gaps: Annotated[dict[str, Gap], upsert]
    hypotheses: Annotated[dict[str, Hypothesis], upsert]
    # D.CSP
    proposals: Annotated[dict[str, Proposal], upsert]
    rejections: Annotated[list[ProposalRejection], operator.add]
    # F.Belief
    evidence: Annotated[dict[str, Evidence], upsert]
    beliefs: Annotated[dict[str, BeliefState], upsert]            # keyed by hypothesis_id
    selected_hypothesis_id: Optional[str]
    selected_proposal_id: Optional[str]
    # E
    experiments: Annotated[dict[str, ExperimentResult], upsert]
    # F.Reviewer
    reviews: Annotated[list[Review], operator.add]
    revision_tasks: Annotated[dict[str, RevisionTask], upsert]
    closed_task_ids: Annotated[list[str], operator.add]
    # D.1 tracker + D.3 controller
    facts: Annotated[dict[str, bool], upsert]
    tasks: Annotated[dict[str, Task], upsert]                     # workflow tasks W-...
    next_action: Optional[dict]                                   # {"type", "target_id", "task_id"}
    last_outcome: Optional[dict]                                  # {"valid": 0/1, "new_info": bool, "note": str}
    rl_log: Annotated[dict[str, RLStep], upsert]                  # "S1", "S2", ...: reward filled in later
    # A
    ledger: Annotated[list[LedgerEntry], operator.add]
    report_path: Optional[str]


# --------------------------------------------------------------------------- module steps


def _entry(path: str) -> Callable:
    """`package.module:name`, imported on first call so one broken module does not stop the
    graph from being built; the error names the entry point instead."""
    module_name, name = path.split(":")

    def call(*args, **kwargs):
        try:
            fn = getattr(importlib.import_module(module_name), name)
        except Exception as e:
            raise ContractError(f"cannot load {path} ({type(e).__name__}: {e}); see {DOC}") from e
        return fn(*args, **kwargs)
    call.__name__ = path
    return call


@functools.cache
def _embedder():
    from module_B_literature_kg.b0.embed import Embedder
    return Embedder()


def embed_text(text: str):
    """Text -> unit vector with the KB's embedding model (open_kb's embed_fn)."""
    return _embedder().embed_texts([text])[0]


def _default_policy():
    from module_D_workflow_csp_rl.rl_controller import load_policy
    return load_policy()


def _default_report(state):
    from module_A_tooling.report import generate_report
    return generate_report(state)


@dataclass
class Modules:
    """One callable per module step; the signatures are the contracts in INTEGRATION.md.
    Defaults are the real entry points. Tests pass stubs."""
    run_module_b: Callable = _entry("module_B_literature_kg.module_b:run_module_b")
    mine_gaps: Callable = _entry("module_C_hypothesis.hypothesizer:mine_gaps")
    hypothesise: Callable = _entry("module_C_hypothesis.hypothesizer:hypothesise")
    revise_hypothesis: Callable = _entry("module_C_hypothesis.hypothesizer:revise_hypothesis")
    # simulated runs download nothing, so a dataset whose license is unknown is accepted (and reported)
    build_proposals: Callable = functools.partial(_entry("module_D_workflow_csp_rl.csp:build_proposals"),
                                                  allow_unknown_license=EXPERIMENT_MODE == "simulated")
    embed_text: Callable = embed_text
    candidate_paper_ids: Callable = _entry("module_F_reviewer_belief.belief:candidate_paper_ids")
    literature_evidence: Callable = _entry("module_F_reviewer_belief.belief:literature_evidence")
    compute_belief: Callable = _entry("module_F_reviewer_belief.belief:compute_belief")
    rank: Callable = _entry("module_F_reviewer_belief.belief:rank")
    experiment_evidence: Callable = _entry("module_F_reviewer_belief.belief:experiment_evidence")
    paired_interval: Callable = _entry("module_F_reviewer_belief.belief:paired_interval")
    sim_params: Callable = _entry("module_E_experimenter.runner:SimParams")
    run_experiment: Callable = _entry("module_E_experimenter.runner:run_experiment")
    review: Callable = _entry("module_F_reviewer_belief.reviewer:review")
    policy: Callable = _default_policy          # () -> object with select(x, allowed_idx) and update(a, x, r)
    generate_report: Callable = _default_report


# --------------------------------------------------------------------------- helpers


def _by_id(items: list) -> dict:
    return {x.id: x for x in items}


def _open_tasks(state: LabState) -> list[RevisionTask]:
    closed = set(state.get("closed_task_ids", []))
    return [t for t in state.get("revision_tasks", {}).values() if t.id not in closed]


def _labelled_papers(state: LabState, hid: str) -> set[str]:
    return {e.source_id for e in state.get("evidence", {}).values()
            if e.hypothesis_id == hid and not e.source_id.startswith("E")}


def _belief_update(m: Modules, hid: str, evidence: dict) -> tuple[BeliefState, LedgerEntry]:
    b = conform(m.compute_belief(hid, list(evidence.values())), BeliefState, "Module F compute_belief")
    return b, L.belief_entry(b)


# --------------------------------------------------------------------------- D.1 tracker: action tasks

ACTION_NODES = {"run_experiment": "E_experiment", "add_baseline": "E_experiment", "ablation": "E_experiment",
                "analyse_errors": "E_experiment", "read_paper": "F_read_paper",
                "revise_hypothesis": "C_revise", "address_comment": "D_address"}


def derive_facts(state: LabState) -> dict[str, bool]:
    """Facts the tracker checks preconditions against, recomputed from the state."""
    pid, hid = state.get("selected_proposal_id"), state.get("selected_hypothesis_id")
    proposal_ready = bool(pid and pid in state.get("proposals", {}))
    open_types = {t.type for t in _open_tasks(state)}
    facts = {"proposal_ready": proposal_ready, "dataset_selected": proposal_ready, "metric_selected": proposal_ready,
             "evidence_obtained": any(r.status == "ok" and r.proposal_id == pid
                                      for r in state.get("experiments", {}).values())}
    facts.update({f"open_task:{t}": t in open_types for t in ("baseline", "ablation", "analysis",
                                                              "revise_hypothesis", "other")})
    if hid and state.get("kb"):
        n_papers = len(open_kb(state["kb"]).ids)
        facts["unread_paper_available"] = len(_labelled_papers(state, hid)) < n_papers
    return facts


def action_task(state: LabState, action: str, target: Optional[RevisionTask]) -> Task:
    """The workflow task for (action, target). Repeatable actions get a fresh task once the last one is done;
    a failed task keeps its ID, attempts and overrides (so retries count and exhausted ones stay masked)."""
    from module_D_workflow_csp_rl.rl_controller import ACTION_TASK_TYPE
    tasks = state.get("tasks", {})
    if target is not None:
        task_id = f"W-{action}-{target.id}"
    else:
        n = 1 + sum(1 for t in tasks.values() if t.id.startswith(f"W-{action}-main-") and t.status == "done")
        task_id = f"W-{action}-main-{n}"
    if task_id in tasks:
        return tasks[task_id]
    pre = {"read_paper": ["unread_paper_available"]}.get(action, [])
    if action in ("run_experiment", "add_baseline", "ablation", "analyse_errors"):
        pre = ["proposal_ready"] + (["evidence_obtained"] if action == "analyse_errors" else [])
    if action in ACTION_TASK_TYPE:
        pre = pre + [f"open_task:{ACTION_TASK_TYPE[action]}"]
    effects = {"read_paper": ["belief_updated"], "revise_hypothesis": ["hypothesis_revised"],
               "address_comment": ["comment_addressed"]}.get(action, ["evidence_obtained"])
    return Task(id=task_id, node=ACTION_NODES[action], preconditions=pre, effects=effects,
                params={"action_type": action, "est_cost": ACTION_COSTS[action],
                        "target_id": target.id if target else None})


def _start(state: LabState, task: Task, facts: dict) -> Task:
    from module_D_workflow_csp_rl.tracker import start_task
    view = {"tasks": {**state.get("tasks", {}), task.id: task}, "facts": {**state.get("facts", {}), **facts},
            "budget_left": state.get("budget_left", 0.0)}
    return start_task(view, task.id)["tasks"][task.id]


def _finish(state: LabState, task_id: str, success: bool, error: Optional[str] = None) -> dict:
    """finish_task, then (on failure, attempts left) requeue_task with a reduced batch size: the replanning step."""
    from module_D_workflow_csp_rl.tracker import finish_task, requeue_task
    view = {"tasks": dict(state.get("tasks", {})), "facts": dict(state.get("facts", {}))}
    upd = finish_task(view, task_id, success=success, error=error)
    task = upd["tasks"][task_id]
    if not success and task.attempts < task.max_attempts:
        view["tasks"][task_id] = task
        task = requeue_task(view, task_id, overrides={"reduced_batch": True})["tasks"][task_id]
    return {"tasks": {task_id: task}, "facts": upd["facts"]}


# --------------------------------------------------------------------------- graph


def build_lab_graph(modules: Optional[Modules] = None, max_rounds: int = MAX_ROUNDS, checkpointer=None):
    m = modules or Modules()
    policy_cache: dict[str, Any] = {}

    def policy():
        if "p" not in policy_cache:
            policy_cache["p"] = m.policy()
        return policy_cache["p"]

    def kb_of(state):
        return open_kb(state["kb"], embed_fn=m.embed_text)

    # ---------------------------------------------------------------- B, C, D.CSP
    def literature(state: LabState) -> dict:
        out = conform(m.run_module_b(state["request"]), ModuleBResult, "Module B run_module_b")
        return {"kb": out.kb,
                "paper_reviews": {r.paper_id: r for r in out.reviews},
                "conflicts": _by_id(out.conflicts),
                "ledger": conform_list(out.ledger_entries, LedgerEntry, "Module B ledger_entries")}

    def hypotheses(state: LabState) -> dict:
        args = (state["kb"], list(state.get("paper_reviews", {}).values()),
                list(state.get("conflicts", {}).values()), state["request"])
        gaps = conform_list(m.mine_gaps(*args), Gap, "Module C mine_gaps")
        hyps = conform_list(m.hypothesise(*args, gaps, embed_fn=m.embed_text), Hypothesis,
                            "Module C hypothesise")
        return {"gaps": _by_id(gaps), "hypotheses": _by_id(hyps),
                "ledger": [e for h in hyps for e in L.hypothesis_entries(h)]}

    def csp(state: LabState) -> dict:
        out = m.build_proposals(list(state.get("hypotheses", {}).values()), kb_of(state),
                                state["request"].resources)
        if not (isinstance(out, tuple) and len(out) == 2):
            raise ContractError("Module D build_proposals must return "
                                f"(accepted: list[Proposal], rejected: list[ProposalRejection]) (see {DOC})")
        accepted = conform_list(out[0], Proposal, "Module D build_proposals (accepted)")
        rejected = conform_list(out[1], ProposalRejection, "Module D build_proposals (rejected)")
        rejected_h = {r.hypothesis_id: state["hypotheses"][r.hypothesis_id].model_copy(update={"status": "rejected"})
                      for r in rejected if r.hypothesis_id in state.get("hypotheses", {})}
        return {"proposals": _by_id(accepted), "rejections": rejected, "hypotheses": rejected_h,
                "ledger": [e for p in accepted for e in L.proposal_entries(p)] + [L.rejection_entry(r) for r in rejected]}

    # ---------------------------------------------------------------- F.Belief (literature pass + ranking)
    def belief(state: LabState) -> dict:
        kb = kb_of(state)
        reviews = state.get("paper_reviews", {})
        conflicts = list(state.get("conflicts", {}).values())
        proposal_for: dict[str, Proposal] = {}
        for p in state["proposals"].values():
            proposal_for.setdefault(p.hypothesis_id, p)
        evidence = dict(state.get("evidence", {}))
        beliefs, ledger = {}, []
        for hid, proposal in proposal_for.items():
            h = state["hypotheses"][hid]
            for pid in m.candidate_paper_ids(h, kb, conflicts):
                e = m.literature_evidence(h, kb.get_paper(pid), reviews.get(pid) or kb.get_review(pid), proposal)
                if e is not None:
                    e = conform(e, Evidence, "Module F literature_evidence")
                    evidence[e.id] = e
                    ledger.append(L.evidence_entry(e, kb.get_paper(pid).title))
            beliefs[hid], entry = _belief_update(m, hid, evidence)
            ledger.append(entry)
        top = conform(m.rank(list(beliefs.values()))[0], BeliefState, "Module F rank").hypothesis_id
        return {"evidence": evidence, "beliefs": beliefs, "ledger": ledger,
                "selected_hypothesis_id": top, "selected_proposal_id": proposal_for[top].id,
                "hypotheses": {top: state["hypotheses"][top].model_copy(update={"status": "selected"})},
                "facts": {"proposal_ready": True, "dataset_selected": True, "metric_selected": True}}

    # ---------------------------------------------------------------- action nodes
    def experiment(state: LabState) -> dict:
        hid, pid = state["selected_hypothesis_id"], state["selected_proposal_id"]
        action = state.get("next_action") or {}
        update: dict = {"next_action": None}
        if action:                                   # chosen by the controller: its task is running
            task = state["tasks"][action["task_id"]]
        else:                                        # the first, main run straight after F.Belief
            task = _start(state, action_task(state, "run_experiment", None), derive_facts(state))
            update["budget_left"] = state.get("budget_left", 0.0) - ACTION_COSTS["run_experiment"]
        target = state["revision_tasks"].get(action.get("target_id")) if action.get("target_id") else None
        n = len(state.get("experiments", {})) + 1
        sim = m.sim_params(rng_seed=n)
        ledger = []
        if task.params.get("reduced_batch"):        # replanning after a failed run (DESIGN 7.8)
            sim = sim.model_copy(update={"p_fail": sim.p_fail * 0.5})
            ledger.append(L.note(f"L-{task.id}-requeue", f"{task.id} re-queued after a failed run, with a reduced "
                                 "batch size (replanning by the workflow tracker).", produced_by="D.tracker",
                                 hypothesis_id=hid))
        result = conform(m.run_experiment(state["proposals"][pid], state["hypotheses"][hid], task=target,
                                          sim=sim, result_id=f"E{n}"),
                         ExperimentResult, "Module E run_experiment")
        evidence = dict(state.get("evidence", {}))
        e = m.experiment_evidence(result)
        if e is not None:
            e = conform(e, Evidence, "Module F experiment_evidence")
            evidence[e.id] = e
            update["evidence"] = {e.id: e}
        b, b_entry = _belief_update(m, hid, evidence)
        interval = m.paired_interval(result)
        ledger += [L.experiment_entry(result, interval), b_entry]
        if result.mode == "simulated" and not state.get("experiments"):
            ledger.append(L.simulation_assumption(hid))
        tracker = _finish({**state, "tasks": {**state.get("tasks", {}), task.id: task}}, task.id,
                          success=result.status == "ok", error=result.error)
        update.update({"experiments": {result.id: result}, "beliefs": {hid: b}, "ledger": ledger,
                       "tasks": tracker["tasks"], "facts": tracker["facts"],
                       "last_outcome": {"valid": float(result.status == "ok"),
                                        "new_info": result.status == "ok", "note": result.id}})
        return update

    def read_paper(state: LabState) -> dict:
        hid, pid = state["selected_hypothesis_id"], state["selected_proposal_id"]
        action, kb = state["next_action"], kb_of(state)
        h, labelled = state["hypotheses"][hid], _labelled_papers(state, hid)
        candidates = m.candidate_paper_ids(h, kb, list(state.get("conflicts", {}).values()),
                                           k=BELIEF_K_CLOSEST + len(labelled) + 1, exclude=labelled)
        candidates = candidates or [p for p in kb.ids if p not in labelled]
        update, ledger, evidence, new = {"next_action": None}, [], dict(state.get("evidence", {})), False
        if candidates:
            paper = kb.get_paper(candidates[0])
            e = m.literature_evidence(h, paper, state.get("paper_reviews", {}).get(paper.paper_id)
                                      or kb.get_review(paper.paper_id), state["proposals"][pid])
            if e is not None:
                e = conform(e, Evidence, "Module F literature_evidence")
            else:                                     # unusable label: record the paper as read, no weight
                e = Evidence(id=f"{hid}:{paper.paper_id}", hypothesis_id=hid, source_id=paper.paper_id,
                             direction="neutral", type="indirect", reliability=0.0, similarity=0.0)
            evidence[e.id] = e
            new = e.direction != "neutral"
            ledger.append(L.evidence_entry(e, paper.title))
            b, b_entry = _belief_update(m, hid, evidence)
            update.update({"evidence": {e.id: e}, "beliefs": {hid: b}})
            ledger.append(b_entry)
        tracker = _finish(state, action["task_id"], success=bool(candidates))
        update.update({"ledger": ledger, **tracker,
                       "last_outcome": {"valid": float(bool(candidates)), "new_info": new, "note": "read_paper"}})
        return update

    def revise(state: LabState) -> dict:
        hid, action = state["selected_hypothesis_id"], state["next_action"]
        h, task = state["hypotheses"][hid], state["revision_tasks"][action["target_id"]]
        weaknesses = state["reviews"][-1].weaknesses if state.get("reviews") else []
        update: dict = {"next_action": None}
        try:
            new_h = conform(m.revise_hypothesis(h, task.text, weaknesses, state["kb"], state["request"],
                                                embed_fn=m.embed_text), Hypothesis, "Module C revise_hypothesis")
        except (ContractError, LLMConfigError):
            raise
        except Exception as e:                       # the model kept failing: the task stays open
            tracker = _finish(state, action["task_id"], success=False, error=str(e)[:200])
            return {**update, **tracker, "ledger": [L.note(f"L-{task.id}-revise-failed", f"Revision for {task.id} "
                                                         f"failed ({type(e).__name__}).", produced_by="C.revise",
                                                         hypothesis_id=hid)],
                    "last_outcome": {"valid": 0.0, "new_info": False, "note": "revision failed"}}
        new_h = new_h.model_copy(update={"id": hid, "status": "revised"})
        kb, proposal = kb_of(state), state["proposals"][state["selected_proposal_id"]]
        # DESIGN F.1 update triggers: re-label all literature for the new statement; experiments no longer
        # test the revised prediction, so their evidence is neutralised (kept on record, no weight)
        evidence, ledger = dict(state.get("evidence", {})), [L.note(
            f"L-{hid}-rev{len(state.get('reviews', []))}", f"{hid} revised for {task.id}: '{h.statement}' -> "
            f"'{new_h.statement}'.", tag="hypothesis", produced_by="C.revise", hypothesis_id=hid)]
        for ev_id, e in list(evidence.items()):
            if e.hypothesis_id != hid:
                continue
            if e.source_id.startswith("E"):
                evidence[ev_id] = e.model_copy(update={"direction": "neutral"})
            else:
                label = m.literature_evidence(new_h, kb.get_paper(e.source_id),
                                              state.get("paper_reviews", {}).get(e.source_id), proposal)
                evidence[ev_id] = conform(label, Evidence, "Module F literature_evidence") if label is not None \
                    else e.model_copy(update={"direction": "neutral"})
                ledger.append(L.evidence_entry(evidence[ev_id], kb.get_paper(e.source_id).title))
        b, b_entry = _belief_update(m, hid, evidence)
        tracker = _finish(state, action["task_id"], success=True)
        return {**update, **tracker, "hypotheses": {hid: new_h}, "evidence": evidence, "beliefs": {hid: b},
                "closed_task_ids": [task.id], "ledger": ledger + L.hypothesis_entries(new_h) + [b_entry],
                "last_outcome": {"valid": 1.0, "new_info": True, "note": f"revised for {task.id}"}}

    def address(state: LabState) -> dict:
        action = state["next_action"]
        task = state["revision_tasks"][action["target_id"]]
        tracker = _finish(state, action["task_id"], success=True)
        return {"next_action": None, **tracker, "closed_task_ids": [task.id],
                "ledger": [L.note(f"L-{task.id}-addressed", f"Comment {task.id} ('{task.text}') was addressed in "
                                  "the write-up, without new evidence.", tag="assumption", produced_by="D.address",
                                  hypothesis_id=state["selected_hypothesis_id"])],
                "last_outcome": {"valid": 1.0, "new_info": True, "note": f"addressed {task.id}"}}

    # ---------------------------------------------------------------- F.Reviewer
    def reviewer(state: LabState) -> dict:
        hid, pid = state["selected_hypothesis_id"], state["selected_proposal_id"]
        outcome = state.get("last_outcome") or {}
        if state.get("reviews") and not outcome.get("new_info", True):
            return {"round": state.get("round", 0) + 1,          # nothing new: no call to the reviewer model
                    "ledger": [L.note(f"L-R-skip-{state.get('round', 0) + 1}", "Review skipped: the last action "
                                      f"({outcome.get('note')}) produced no new evidence.", produced_by="F.reviewer",
                                      hypothesis_id=hid)]}
        results = [r for r in state.get("experiments", {}).values() if r.proposal_id == pid]
        n = len(state.get("reviews", [])) + 1
        known = state.get("revision_tasks", {})
        rv = conform(m.review(state["hypotheses"][hid], state["proposals"][pid], results,
                              state["beliefs"][hid], open_tasks=_open_tasks(state),
                              review_id=f"R{n}", used_task_ids=sorted(known),
                              ledger=L.get(state.get("ledger", []), hypothesis_id=hid, include_general=True)),
                     Review, "Module F review")
        reused = [t.id for t in rv.revision_tasks if t.id in known]
        if reused:
            raise ContractError(f"Module F review {rv.id} reused revision task IDs {reused}; "
                                f"task IDs must be unique across the run (see {DOC})")
        closed = set(state.get("closed_task_ids", []))
        return {"reviews": [rv], "revision_tasks": _by_id(rv.revision_tasks),
                "closed_task_ids": [i for i in rv.closed_task_ids if i not in closed],
                "round": state.get("round", 0) + 1, "ledger": L.review_entries(rv)}

    # ---------------------------------------------------------------- D.RL controller
    def controller(state: LabState) -> dict:
        from module_D_workflow_csp_rl.rl_controller import (ACTIONS, featurize, observation, pick_target,
                                                            reward)
        from module_D_workflow_csp_rl.tracker import allowed_actions
        hid = state["selected_hypothesis_id"]
        run_budget = state["request"].resources.run_budget
        open_tasks = _open_tasks(state)
        last_score = state["reviews"][-1].scores.get("overall") if state.get("reviews") else None
        obs = observation(state["beliefs"].get(hid), state.get("budget_left", 0.0), run_budget, last_score,
                          open_tasks)
        update: dict = {}

        # reward the previous decision now that its effect has been reviewed (online update, DESIGN D.3)
        log = state.get("rl_log", {})
        prev_key = f"S{len(log)}"
        if log and log[prev_key].reward is None:
            prev = log[prev_key]
            prev_obs = _obs_from_vector(prev.observation)
            r = reward(prev_obs, obs, prev.cost, (state.get("last_outcome") or {}).get("valid", 0.0))
            if RL_ONLINE_UPDATE and hasattr(policy(), "update"):
                policy().update(ACTIONS.index(prev.action.type), featurize(prev_obs), r)
            update["rl_log"] = {prev_key: prev.model_copy(update={"reward": round(r, 4)})}

        b = state["beliefs"].get(hid)
        stop = None
        if state.get("round", 0) >= max_rounds:
            stop = f"reached {max_rounds} rounds"
        elif state.get("budget_left", 0.0) < min(ACTION_COSTS.values()) - 1e-9:
            stop = "budget exhausted"
        elif b is not None and not b.preliminary and not any(t.severity == "critical" for t in open_tasks):
            stop = "no open critical task and the top hypothesis is not preliminary"
        facts = derive_facts(state)
        candidates = {a: action_task(state, a, pick_target(a, open_tasks)) for a in ACTIONS}
        allowed = allowed_actions({"tasks": {t.id: t for t in candidates.values()},
                                   "facts": {**state.get("facts", {}), **facts},
                                   "budget_left": state.get("budget_left", 0.0)})
        if stop is None and not allowed:
            stop = "no action is allowed (preconditions, budget or retries exhausted)"
        if stop:
            return {**update, "facts": facts, "next_action": None, "stop_reason": stop}

        x = featurize(obs)
        choice = ACTIONS[policy().select(x, [ACTIONS.index(a) for a in allowed])]
        target = pick_target(choice, open_tasks)
        task = _start(state, candidates[choice], facts)
        cost = ACTION_COSTS[choice]
        step = RLStep(round=state.get("round", 0), policy=type(policy()).__name__.lower(),
                      observation=[round(v, 4) for v in x.tolist()], allowed=allowed,
                      action=Action(type=choice, target_id=target.id if target else None), cost=cost)
        return {**update, "facts": facts, "tasks": {task.id: task},
                "rl_log": {**update.get("rl_log", {}), f"S{len(log) + 1}": step},
                "budget_left": state.get("budget_left", 0.0) - cost,
                "next_action": {"type": choice, "target_id": target.id if target else None, "task_id": task.id},
                "ledger": [L.note(f"L-RL-{len(log) + 1}", f"Round {state.get('round', 0)}: the controller chose "
                                  f"{choice}" + (f" for {target.id}" if target else "") + f" (allowed: "
                                  f"{', '.join(allowed)}).", produced_by="D.RL", hypothesis_id=hid)]}

    def route(state: LabState) -> str:
        action = state.get("next_action")
        return ACTION_NODES[action["type"]] if action else "A_report"

    # ---------------------------------------------------------------- A.report
    def report(state: LabState) -> dict:
        stop = state.get("stop_reason") or ("no hypothesis passed the CSP" if not state.get("proposals") else None)
        return {"report_path": str(m.generate_report({**state, "stop_reason": stop})), "stop_reason": stop}

    g = StateGraph(LabState)
    for name, fn in [("B_literature", literature), ("C_hypotheses", hypotheses), ("D_csp", csp),
                     ("F_belief", belief), ("E_experiment", experiment), ("F_read_paper", read_paper),
                     ("C_revise", revise), ("D_address", address), ("F_review", reviewer),
                     ("D_controller", controller), ("A_report", report)]:
        g.add_node(name, fn)
    g.add_edge(START, "B_literature")
    g.add_edge("B_literature", "C_hypotheses")
    g.add_edge("C_hypotheses", "D_csp")
    g.add_conditional_edges("D_csp", lambda s: "F_belief" if s.get("proposals") else "A_report",
                            ["F_belief", "A_report"])
    g.add_edge("F_belief", "E_experiment")
    for node in ("E_experiment", "F_read_paper", "C_revise", "D_address"):
        g.add_edge(node, "F_review")
    g.add_edge("F_review", "D_controller")
    g.add_conditional_edges("D_controller", route,
                            ["E_experiment", "F_read_paper", "C_revise", "D_address", "A_report"])
    g.add_edge("A_report", END)
    return g.compile(checkpointer=checkpointer)


def _obs_from_vector(v: list[float]):
    from module_A_tooling.schemas import TASK_TYPES, Observation
    return Observation(ci_width=v[0], budget_left=v[1], last_review_score=v[2],
                       open_tasks_by_type={t: int(c) for t, c in zip(TASK_TYPES, v[3:3 + len(TASK_TYPES)])})


# --------------------------------------------------------------------------- running


def initial_state(request: ResearchRequest) -> dict:
    return {"request": request, "round": 0, "budget_left": request.resources.run_budget}


def _run_config(request: ResearchRequest) -> dict:
    return {"configurable": {"thread_id": request.id}, "recursion_limit": 200}


def _state_types() -> list[tuple[str, str]]:
    """(module, class) of every Pydantic type LabState holds: the only classes the checkpoint may rebuild."""
    import inspect

    import module_A_tooling.schemas as A
    import module_B_literature_kg.interface as B
    return [(mod.__name__, name) for mod in (A, B) for name, cls in vars(mod).items()
            if inspect.isclass(cls) and issubclass(cls, BaseModel) and cls.__module__ == mod.__name__]


def sqlite_checkpointer(request_id: str):
    """SQLite checkpointer in runs/<request id>/checkpoints.db (resume a crashed run with the same request).
    Deserialization is limited to the lab's own state types (LangGraph's msgpack allow-list)."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite import SqliteSaver
    conn = sqlite3.connect(str(run_dir(request_id) / CHECKPOINT_DB), check_same_thread=False)
    return SqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=_state_types()))


def _graph_input(graph, config: dict, request: ResearchRequest, checkpointed: bool):
    """Fresh start, or None to resume a checkpointed run of the same request that stopped half-way.
    A finished run is not restarted (its append-only lists would be duplicated): use a new request ID."""
    if checkpointed:
        snap = graph.get_state(config)
        if snap.values and snap.next:
            print(f"[graph] resuming {request.id} at {', '.join(snap.next)}")
            return None
        if snap.values:
            raise ContractError(f"run {request.id} already finished; start a new request to run again")
    return initial_state(request)


def run_lab(request: ResearchRequest, modules: Optional[Modules] = None,
            max_rounds: int = MAX_ROUNDS, checkpoint: bool = False) -> LabState:
    saver = sqlite_checkpointer(request.id) if checkpoint else None
    graph, config = build_lab_graph(modules, max_rounds, saver), _run_config(request)
    return graph.invoke(_graph_input(graph, config, request, checkpoint), config)


def stream_lab(request: ResearchRequest, modules: Optional[Modules] = None, max_rounds: int = MAX_ROUNDS,
               checkpoint: bool = True) -> Iterator[tuple[str, dict, dict]]:
    """Yields (node name, that node's update, accumulated state so far) after every node: for progress UIs.
    The accumulated state needs the checkpointer (it is {} without one)."""
    saver = sqlite_checkpointer(request.id) if checkpoint else None
    graph, config = build_lab_graph(modules, max_rounds, saver), _run_config(request)
    for chunk in graph.stream(_graph_input(graph, config, request, checkpoint), config, stream_mode="updates"):
        for node, upd in chunk.items():
            yield node, upd or {}, graph.get_state(config).values if saver else {}


# --------------------------------------------------------------------------- report fallback


def write_placeholder_report(state: LabState, out_dir: Optional[Path] = None) -> Path:
    """Plain Markdown dump of a run (tests, and a fallback when the LaTeX report cannot be written)."""
    request = state["request"]
    beliefs = state.get("beliefs", {})
    lines = [f"# Research report (summary): {request.topic}", "",
             f"Request {request.id}. Rounds: {state.get('round', 0)}. "
             f"Stopped: {state.get('stop_reason') or 'n/a'}.", "", "## Hypotheses"]
    for h in state.get("hypotheses", {}).values():
        b = beliefs.get(h.id)
        belief = (f" Belief {b.mean:.2f}, 90% CI [{b.ci_low:.2f}, {b.ci_high:.2f}]"
                  f"{', PRELIMINARY' if b.preliminary else ''}." if b else "")
        lines.append(f"- {h.id} [{h.status}] {h.statement}{belief}")
    lines += ["", "## Proposals"]
    lines += [f"- {p.id} for {p.hypothesis_id}: '{p.method}' vs {p.baselines} on {p.dataset}, "
              f"metric {p.metric}" for p in state.get("proposals", {}).values()]
    lines += [f"- rejected {r.hypothesis_id}: {'; '.join(r.reasons)}" for r in state.get("rejections", [])]
    lines += ["", "## Experiments"]
    lines += [f"- {x.id} [{x.kind}] {x.status}" + (f" for {x.task_id}" if x.task_id else "")
              + (f": {x.error}" if x.error else "") for x in state.get("experiments", {}).values()]
    lines += ["", "## Reviews"]
    for rv in state.get("reviews", []):
        lines.append(f"- {rv.id}: overall {rv.scores.get('overall')}/10"
                     + (f", closed {rv.closed_task_ids}" if rv.closed_task_ids else ""))
        lines += [f"  - {t.id} [{t.type}, {t.severity}] {t.text}" for t in rv.revision_tasks]
    lines += ["", "## Controller"]
    lines += [f"- {k} round {s.round}: {s.action.type}" + (f" -> {s.action.target_id}" if s.action.target_id else "")
              + (f", reward {s.reward:+.3f}" if s.reward is not None else "") for k, s in state.get("rl_log", {}).items()]
    path = Path(out_dir or run_dir(request.id)) / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- command line


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m module_A_tooling.orchestrator",
                                 description="Run the research lab graph (B -> C -> D -> F -> E -> F -> D.RL -> report).")
    ap.add_argument("--topic", required=True)
    ap.add_argument("--seed", action="append", required=True, help="seed paper: arXiv id, DOI or title (repeatable)")
    ap.add_argument("--gpu-hours", type=float, default=10.0)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--license", action="append", help=f"allowed dataset license (repeatable, default {DEFAULT_LICENSES})")
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--max-papers", type=int, default=None,
                    help="KB size cap (default: Module B's formula, 40 + 50 per seed; each paper costs one LLM review)")
    ap.add_argument("--max-depth", type=int, default=Budget().max_depth, help="citation search depth")
    ap.add_argument("--request-id", help="reuse a request ID (resumes B's finished steps and the graph checkpoint)")
    args = ap.parse_args(argv)
    extra = {"id": args.request_id} if args.request_id else {}
    request = ResearchRequest(topic=args.topic, seed_papers=args.seed, **extra,
                              budget=Budget(max_papers=args.max_papers, max_depth=args.max_depth),
                              resources=Resources(compute_budget_gpu_hours=args.gpu_hours,
                                                  time_budget_hours=args.hours,
                                                  licenses_allowed=args.license or DEFAULT_LICENSES))
    print(f"Request {request.id}: files in {run_dir(request.id)}")
    state: dict = {}
    try:
        for node, _, state in stream_lab(request, max_rounds=args.max_rounds, checkpoint=True):
            print(f"[graph] {node} done", flush=True)
    except ContractError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Report: {state.get('report_path')} (stopped: {state.get('stop_reason')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
