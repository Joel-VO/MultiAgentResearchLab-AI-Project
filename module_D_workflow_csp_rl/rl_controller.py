"""
D.3: RL controller (DESIGN.md Module D.3). A contextual bandit (LinUCB) picks the next action TYPE each
round; a fixed rule picks its target (the most severe open revision task of the matching type); the
workflow tracker (D.1) masks actions whose preconditions fail.

    featurize(obs)                 Observation -> 9-dim vector [ci_width, budget, review/10, 5 task counts, 1]
    LinUCB.select(x, allowed)      action index with the highest upper confidence bound
    pick_target(action, tasks)     RevisionTask the action works on (None for run_experiment / read_paper)
    reward(prev, obs, cost, valid) the immediate reward from config.RL_REWARD_WEIGHTS
    load_policy()                  the LinUCB trained on LabSim (train_rl.py), with deployment alpha

Shared by the real loop (module_A_tooling/orchestrator.py) and the simulator (labsim.py), so both see the
same features, targets and rewards.
"""
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from module_A_tooling.config import (ACTION_COSTS, RL_ALPHA_DEPLOY, RL_ALPHA_TRAIN, RL_REWARD_WEIGHTS,
                                     RL_WEIGHTS_FILE)
from module_A_tooling.schemas import ACTION_TYPES, TASK_TYPES, BeliefState, Observation, RevisionTask

ACTIONS: list[str] = list(ACTION_TYPES)            # arm index = position in this list
DIM = 3 + len(TASK_TYPES) + 1                      # 9
WEIGHTS_PATH = Path(__file__).resolve().parent / RL_WEIGHTS_FILE

# action -> the revision-task type it addresses (run_experiment and read_paper need no task)
ACTION_TASK_TYPE: dict[str, str] = {"add_baseline": "baseline", "ablation": "ablation",
                                    "analyse_errors": "analysis", "revise_hypothesis": "revise_hypothesis",
                                    "address_comment": "other"}
TASK_ACTION: dict[str, str] = {t: a for a, t in ACTION_TASK_TYPE.items()}
EXPERIMENT_ACTIONS = ("run_experiment", "add_baseline", "ablation", "analyse_errors")   # executed by Module E
SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}


# --------------------------------------------------------------------------- features


def observation(belief: Optional[BeliefState], budget_left: float, run_budget: float,
                last_review_score: Optional[float], open_tasks: Iterable[RevisionTask]) -> Observation:
    """Observation of the top hypothesis (DESIGN D.3). No belief yet -> CI width 1; no review yet -> score 0."""
    counts = {t: 0 for t in TASK_TYPES}
    for task in open_tasks:
        counts[task.type] += 1
    return Observation(
        ci_width=(belief.ci_high - belief.ci_low) if belief else 1.0,
        budget_left=max(0.0, budget_left) / (run_budget or 1.0),
        last_review_score=(last_review_score or 0.0) / 10.0,
        open_tasks_by_type=counts)


def featurize(obs: Observation) -> np.ndarray:
    return np.asarray(obs.to_vector(), dtype=float)


def pick_target(action: str, open_tasks: Iterable[RevisionTask]) -> Optional[RevisionTask]:
    """Fixed rule: the most severe open task of the action's type (lowest ID on ties)."""
    kind = ACTION_TASK_TYPE.get(action)
    if kind is None:
        return None
    matching = [t for t in open_tasks if t.type == kind]
    return min(matching, key=lambda t: (SEVERITY_RANK[t.severity], _num(t.id))) if matching else None


def reward(prev: Observation, obs: Observation, cost: float, valid: float,
           weights: dict[str, float] = RL_REWARD_WEIGHTS) -> float:
    """r = w_q*d(review/10) + w_u*(ci width reduction) + w_v*validity - w_c*cost - w_t*time (one step)."""
    return (weights["review"] * (obs.last_review_score - prev.last_review_score)
            + weights["uncertainty"] * (prev.ci_width - obs.ci_width)
            + weights["validity"] * valid - weights["cost"] * cost - weights["time"])


def _num(task_id: str) -> int:
    digits = "".join(c for c in task_id if c.isdigit())
    return int(digits) if digits else 0


# --------------------------------------------------------------------------- LinUCB


class LinUCB:
    """One ridge-regression model per action (DESIGN 10, D.3)."""

    def __init__(self, n_actions: int = len(ACTIONS), dim: int = DIM, alpha: float = RL_ALPHA_TRAIN):
        self.A = np.stack([np.eye(dim) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, dim))
        self.alpha = alpha
        self.trained_steps = 0

    def scores(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(len(self.A))
        for a in range(len(self.A)):
            a_inv = np.linalg.inv(self.A[a])
            theta = a_inv @ self.b[a]
            out[a] = theta @ x + self.alpha * np.sqrt(max(0.0, float(x @ a_inv @ x)))
        return out

    def select(self, x: np.ndarray, allowed: Iterable[int]) -> int:
        allowed = list(allowed)
        if not allowed:
            raise ValueError("no allowed action")
        s = self.scores(x)
        return max(allowed, key=lambda a: (s[a], -a))

    def update(self, a: int, x: np.ndarray, r: float) -> None:
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
        self.trained_steps += 1

    def save(self, path: Path = WEIGHTS_PATH) -> None:
        np.savez(path, A=self.A, b=self.b, alpha=self.alpha, trained_steps=self.trained_steps,
                 actions=np.array(ACTIONS))

    @classmethod
    def load(cls, path: Path = WEIGHTS_PATH, alpha: Optional[float] = None) -> "LinUCB":
        data = np.load(path, allow_pickle=False)
        if list(data["actions"]) != ACTIONS:
            raise ValueError(f"{path} was trained for actions {list(data['actions'])}, not {ACTIONS}")
        policy = cls(len(ACTIONS), data["A"].shape[1], float(data["alpha"]) if alpha is None else alpha)
        policy.A, policy.b = data["A"].copy(), data["b"].copy()
        policy.trained_steps = int(data["trained_steps"])
        return policy


def load_policy(path: Path = WEIGHTS_PATH, alpha: float = RL_ALPHA_DEPLOY) -> LinUCB:
    """The LabSim-trained bandit with deployment alpha. Untrained (prints a warning) if the file is missing:
    run `python -m module_D_workflow_csp_rl.train_rl` once."""
    if Path(path).exists():
        return LinUCB.load(path, alpha)
    print(f"[Module D] {path.name} not found: using an UNTRAINED LinUCB (run module_D_workflow_csp_rl.train_rl)")
    return LinUCB(alpha=alpha)


# --------------------------------------------------------------------------- baseline policies (evaluation)
# Each takes (allowed action names, open tasks in the order they were raised) and returns one action name.

def cheapest_first(allowed: list[str], open_tasks: list[RevisionTask]) -> str:
    return min(allowed, key=lambda a: (ACTION_COSTS[a], ACTIONS.index(a)))


def reviewer_order(allowed: list[str], open_tasks: list[RevisionTask]) -> str:
    """Work through reviewer comments in the order they were raised; run the main experiment otherwise."""
    for t in open_tasks:
        if TASK_ACTION.get(t.type) in allowed:
            return TASK_ACTION[t.type]
    return "run_experiment" if "run_experiment" in allowed else allowed[0]


def largest_gain(allowed: list[str], open_tasks: list[RevisionTask]) -> str:
    """Experiments first (they move the belief most), the most severe task's experiment before others."""
    for t in sorted(open_tasks, key=lambda t: SEVERITY_RANK[t.severity]):
        a = TASK_ACTION.get(t.type)
        if a in allowed and a in EXPERIMENT_ACTIONS:
            return a
    for a in ("run_experiment", "read_paper"):
        if a in allowed:
            return a
    return allowed[0]


BASELINES: dict[str, Callable[[list[str], list[RevisionTask]], str]] = {
    "cheapest_first": cheapest_first, "reviewer_order": reviewer_order, "largest_gain": largest_gain}
