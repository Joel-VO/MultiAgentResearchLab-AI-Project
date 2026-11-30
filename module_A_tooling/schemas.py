"""
Shared types (DESIGN.md Section 3 and Appendix). Single source of truth.

Every module imports its cross-module types from here. Paper types (KBHandle, PaperMeta,
PaperReview, Conflict) are defined by Module B in module_B_literature_kg/interface.py and are
re-exported by the root `schemas.py` for convenience.

Conventions
- Objects refer to each other by ID (H1, PR-H1, E1, R1, T1, P1, ...), never by embedding.
- LabState collections are dicts keyed by ID and merged with `upsert`; lists are append-only.
"""
import uuid
from typing import Literal, Optional, get_args

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def upsert(old: Optional[dict], new: Optional[dict]) -> dict:
    """LangGraph reducer for dict-valued state keys: merge by ID."""
    return {**(old or {}), **(new or {})}


Tag = Literal["fact", "hypothesis", "assumption", "speculation"]
Direction = Literal["support", "contradict", "neutral"]
EvidenceType = Literal["direct", "indirect"]
TaskType = Literal["baseline", "ablation", "analysis", "revise_hypothesis", "other"]
Severity = Literal["minor", "major", "critical"]
ActionType = Literal["read_paper", "run_experiment", "add_baseline", "ablation",
                     "analyse_errors", "revise_hypothesis", "address_comment"]

TASK_TYPES: tuple[str, ...] = get_args(TaskType)
ACTION_TYPES: tuple[str, ...] = get_args(ActionType)


# --------------------------------------------------------------------------- request (graph input)


class Budget(BaseModel):
    max_papers: Optional[int] = None  # None = B1 decides: PAPERS_BASE + PAPERS_PER_SEED * number of seeds
    max_depth: int = 2
    fanout_per_node: int = 20


class Resources(BaseModel):
    compute_budget_gpu_hours: float
    time_budget_hours: float
    licenses_allowed: list[str]
    run_budget: float = 1.0           # abstract cost units spent by the RL controller's actions


class ResearchRequest(BaseModel):
    id: str = Field(default_factory=lambda: new_id("RQ"))
    topic: str
    seed_papers: list[str]            # DOI, arXiv ID, or title
    budget: Budget = Field(default_factory=Budget)
    resources: Resources


# --------------------------------------------------------------------------- common


class LedgerEntry(BaseModel):
    id: str
    claim: str
    tag: Tag
    source_ids: list[str] = Field(default_factory=list)   # paper IDs or experiment IDs
    produced_by: str                                       # module / agent name
    confidence: float = 1.0
    hypothesis_id: Optional[str] = None


class RevisionTask(BaseModel):
    id: str
    text: str
    type: TaskType
    severity: Severity
    est_cost: float = 0.1


# --------------------------------------------------------------------------- C


class Gap(BaseModel):
    id: str
    source: Literal["sparse_region", "missing_combination", "conflict", "future_work"]
    description: str
    paper_ids: list[str] = Field(default_factory=list)


class Hypothesis(BaseModel):
    id: str
    gap_ids: list[str] = Field(default_factory=list)
    statement: str
    testable_prediction: str
    rationale: str = ""
    supporting_paper_ids: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    score_parts: dict[str, float] = Field(default_factory=dict)  # novelty, evidence_support, feasibility, llm_judge
    score: float = 0.0
    status: Literal["candidate", "selected", "rejected", "revised"] = "candidate"


# --------------------------------------------------------------------------- D.CSP


class ConstraintReport(BaseModel):
    satisfied: list[str] = Field(default_factory=list)
    violated: list[str] = Field(default_factory=list)


class Proposal(BaseModel):
    id: str
    hypothesis_id: str
    research_question: str
    dataset: str
    method: str
    baselines: list[str]
    metric: str
    higher_is_better: bool = True          # E flips the sign of paired differences when False
    setting: str = ""
    est_compute_gpu_hours: float = 0.0
    constraint_report: ConstraintReport = Field(default_factory=ConstraintReport)


class ProposalRejection(BaseModel):
    """D.CSP output for a hypothesis it cannot turn into a feasible proposal (DESIGN 10, D.2)."""
    hypothesis_id: str
    reasons: list[str]


# --------------------------------------------------------------------------- D.1 tracker, D.3 RL


class Task(BaseModel):
    id: str = Field(default_factory=lambda: new_id("W"))
    node: str                              # graph node that executes the task
    preconditions: list[str] = Field(default_factory=list)   # facts that must be True in LabState.facts
    effects: list[str] = Field(default_factory=list)         # facts set True on success
    status: Literal["pending", "ready", "running", "done", "failed"] = "pending"
    params: dict = Field(default_factory=dict)               # target IDs, est_cost, action_type, overrides
    attempts: int = 0
    max_attempts: int = 2
    error: Optional[str] = None


class Observation(BaseModel):
    ci_width: float
    budget_left: float                     # normalized by Resources.run_budget
    last_review_score: float               # overall / 10
    open_tasks_by_type: dict[str, int] = Field(default_factory=dict)

    def to_vector(self) -> list[float]:
        return [self.ci_width, self.budget_left, self.last_review_score,
                *(float(self.open_tasks_by_type.get(t, 0)) for t in TASK_TYPES), 1.0]


class Action(BaseModel):
    type: ActionType
    target_id: Optional[str] = None


class RLStep(BaseModel):
    """One controller decision; reward is filled in after the action's effect has been reviewed."""
    round: int
    policy: str                            # "linucb" or a baseline name
    observation: list[float]
    allowed: list[str]
    action: Action
    cost: float
    reward: Optional[float] = None


# --------------------------------------------------------------------------- E


class ExperimentResult(BaseModel):
    id: str
    proposal_id: str
    hypothesis_id: str
    kind: Literal["main", "baseline", "ablation", "analysis"] = "main"
    design: str
    mode: Literal["real", "simulated"]
    metrics: dict[str, list[float]] = Field(default_factory=dict)            # per seed
    baseline_metrics: dict[str, list[float]] = Field(default_factory=dict)   # per seed
    higher_is_better: bool = True
    n_samples: int = 0
    seeds: list[int] = Field(default_factory=list)
    status: Literal["ok", "failed"]
    error: Optional[str] = None
    task_id: Optional[str] = None          # RevisionTask this run addresses, if any
    artifacts: list[str] = Field(default_factory=list)


class Scenario(BaseModel):
    name: str
    kb_fixture: Optional[str] = None       # prebuilt KB to skip live search
    resources: Optional[Resources] = None
    simulator_params: dict[str, float] = Field(default_factory=dict)   # true_effect, noise, p_fail, ...


class ScenarioReport(BaseModel):
    scenario: str
    metrics: dict[str, float]
    traces: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- F


class Evidence(BaseModel):
    id: str                                # "{hypothesis_id}:{source_id}"
    hypothesis_id: str
    source_id: str                         # paper ID or experiment ID
    direction: Direction
    type: EvidenceType
    reliability: float                     # 0-1
    similarity: float                      # 0-1, setting similarity
    quote: Optional[str] = None            # literature evidence only


class EvidenceLabel(BaseModel):
    direction: Direction
    type: EvidenceType
    quote: str                             # sentence from the abstract that justifies the label


class BeliefState(BaseModel):
    hypothesis_id: str
    alpha: float
    beta: float
    mean: float
    ci_low: float                          # 90% credible interval
    ci_high: float
    total_weight: float
    preliminary: bool


class Review(BaseModel):
    id: str
    hypothesis_id: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)       # each states why the weakness matters
    questions: list[str] = Field(default_factory=list)
    revision_tasks: list[RevisionTask] = Field(default_factory=list)
    closed_task_ids: list[str] = Field(default_factory=list)  # open tasks this review judges addressed
    scores: dict[str, float] = Field(default_factory=dict)    # novelty, soundness, evidence, clarity, overall (0-10)


# --------------------------------------------------------------------------- A tool I/O (real runs; not built yet)


class DatasetRequest(BaseModel):
    name: str
    source_url: str
    license: str
    size_bytes: Optional[int] = None
    reason: str                            # shown to the user at the permission gate
    requested_by: str


class DatasetRecord(BaseModel):
    name: str
    url: str
    size: Optional[int] = None
    license: str
    path: Optional[str] = None
    approved: bool


class CodeResult(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    files: list[str] = Field(default_factory=list)


class CitationCheck(BaseModel):
    valid: list[str]
    invalid: list[str]                     # cited IDs not present in the KB
