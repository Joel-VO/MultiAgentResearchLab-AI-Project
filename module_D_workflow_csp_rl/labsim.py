"""
D.3: LabSim, a cheap process simulator of the whole research loop (DESIGN.md Module D.3), used to train
and evaluate the RL controller without calling any LLM.

    sim = LabSim(rng_seed=0)
    obs = sim.reset(scenario)
    while not done:
        obs, r, done = sim.step(action)          # action from sim.allowed_actions()

Simulated effects (DESIGN D.3 table):
    run_experiment / add_baseline / ablation   a result from Module E's simulator, then F's real compute_belief;
                                               a successful run closes a matching open task with prob LABSIM_P_CLOSE
    read_paper                                 one literature evidence item; it agrees with the sign of
                                               true_effect with prob scenario.literature_agreement
    analyse_errors / address_comment /         closes a matching open task with prob LABSIM_P_CLOSE
    revise_hypothesis                          (a revision also drops the experiment evidence: new claim)
    all                                        subtract ACTION_COSTS[action] from the budget
The review score is hand-written: base - sum(open task severities) + bonus if not preliminary
(where most of LabSim's assumptions live). After a successful experiment the reviewer may raise a new task.
"""
import random
from typing import Optional

from pydantic import BaseModel, Field

from module_A_tooling.config import ACTION_COSTS, LABSIM_MAX_STEPS, LABSIM_P_CLOSE, MIN_SEEDS
from module_A_tooling.schemas import (TASK_TYPES, ConstraintReport, Evidence, Hypothesis, Observation,
                                      Proposal, RevisionTask)
from module_D_workflow_csp_rl.rl_controller import (ACTION_TASK_TYPE, EXPERIMENT_ACTIONS, observation,
                                                    pick_target, reward)
from module_E_experimenter.runner import SimParams, run_experiment
from module_F_reviewer_belief.belief import compute_belief, experiment_evidence

SEVERITY_PENALTY = {"minor": 0.5, "major": 1.0, "critical": 2.0}
REVIEW_BASE, REVIEW_BONUS = 7.0, 1.5
P_NEW_TASK = 0.3                       # chance that a review after a successful run raises a new task

_H = Hypothesis(id="H1", statement="sim", testable_prediction="sim")
_P = Proposal(id="PR-H1", hypothesis_id="H1", research_question="sim", dataset="d", method="m",
              baselines=["b"], metric="accuracy", constraint_report=ConstraintReport())


class SimScenario(BaseModel):
    """One simulated research project."""
    name: str
    true_effect: float = 0.02          # gain of the method; <= 0 means the hypothesis is false
    noise: float = 0.01
    baseline_mean: float = 0.6
    p_fail: float = 0.1
    literature_agreement: float = 0.7  # P(a paper's direction matches the sign of true_effect)
    unread_papers: int = 6
    initial_literature: int = 3        # evidence items present before the loop (C/CSP literature pass)
    initial_tasks: dict[str, int] = Field(default_factory=lambda: {"baseline": 1, "ablation": 1, "analysis": 1})
    initial_severity: str = "major"
    budget: float = 1.0


class LabSim:
    def __init__(self, rng_seed: int = 0, max_steps: int = LABSIM_MAX_STEPS):
        self.rng = random.Random(rng_seed)
        self.max_steps = max_steps
        self.scenario: Optional[SimScenario] = None

    # ------------------------------------------------------------------ episode
    def reset(self, scenario: SimScenario) -> Observation:
        self.scenario, self.budget, self.steps = scenario, scenario.budget, 0
        self.evidence: list[Evidence] = []
        self.unread = scenario.unread_papers
        self.n_runs, self.n_tasks = 0, 0
        self.open_tasks: list[RevisionTask] = []
        for kind, n in scenario.initial_tasks.items():
            for _ in range(n):
                self._new_task(kind, scenario.initial_severity)
        for _ in range(scenario.initial_literature):
            self._read_paper()
        self.obs = self._observe()
        return self.obs

    def allowed_actions(self) -> list[str]:
        """Tracker-style mask: affordable, and a matching open task / unread paper exists."""
        out = []
        for a, cost in ACTION_COSTS.items():
            if cost > self.budget + 1e-9:
                continue
            if a in ACTION_TASK_TYPE and pick_target(a, self.open_tasks) is None:
                continue
            if a == "read_paper" and self.unread <= 0:
                continue
            out.append(a)
        return out

    def step(self, action: str) -> tuple[Observation, float, bool]:
        if action not in self.allowed_actions():
            raise ValueError(f"action {action} is not allowed now")
        sc, prev = self.scenario, self.obs
        cost = ACTION_COSTS[action]
        self.budget -= cost
        self.steps += 1
        target = pick_target(action, self.open_tasks)
        valid = 0.0
        if action in EXPERIMENT_ACTIONS and action != "analyse_errors":
            self.n_runs += 1
            result = run_experiment(_P, _H, task=target, use_llm=False, n_seeds=MIN_SEEDS,
                                    sim=SimParams(true_effect=sc.true_effect, noise=sc.noise,
                                                  baseline_mean=sc.baseline_mean, p_fail=sc.p_fail,
                                                  rng_seed=self.rng.randrange(1 << 30)),
                                    result_id=f"E{self.n_runs}")
            e = experiment_evidence(result)
            if e is not None:
                self.evidence.append(e)
            if result.status == "ok":
                valid = 1.0
                self._maybe_close(target)
                if self.rng.random() < P_NEW_TASK:
                    self._new_task(self.rng.choice(TASK_TYPES), self.rng.choice(["minor", "major"]))
        elif action == "read_paper":
            self._read_paper()
            valid = 1.0
        else:                                        # analyse_errors, address_comment, revise_hypothesis
            if self._maybe_close(target):
                valid = 1.0
            if action == "revise_hypothesis":        # a new claim: old experiments no longer test it
                self.evidence = [e for e in self.evidence if not e.source_id.startswith("E")]
        self.obs = self._observe()
        r = reward(prev, self.obs, cost, valid)
        return self.obs, r, self.done()

    def done(self) -> bool:
        if self.steps >= self.max_steps or not self.allowed_actions():
            return True
        belief = compute_belief("H1", self.evidence)
        no_critical = not any(t.severity == "critical" for t in self.open_tasks)
        return no_critical and not belief.preliminary and not self.open_tasks

    def direction_correct(self) -> bool:
        """Does the final belief point the right way? (independent of the reward design)"""
        mean = compute_belief("H1", self.evidence).mean
        return (mean > 0.5) == (self.scenario.true_effect > 0)

    # ------------------------------------------------------------------ internals
    def _observe(self) -> Observation:
        belief = compute_belief("H1", self.evidence)
        score = REVIEW_BASE - sum(SEVERITY_PENALTY[t.severity] for t in self.open_tasks) \
            + (0.0 if belief.preliminary else REVIEW_BONUS)
        return observation(belief, self.budget, self.scenario.budget, max(0.0, min(10.0, score)), self.open_tasks)

    def _new_task(self, kind: str, severity: str) -> None:
        self.n_tasks += 1
        self.open_tasks.append(RevisionTask(id=f"T{self.n_tasks}", text=kind, type=kind, severity=severity))

    def _maybe_close(self, task: Optional[RevisionTask]) -> bool:
        if task is not None and self.rng.random() < LABSIM_P_CLOSE:
            self.open_tasks = [t for t in self.open_tasks if t.id != task.id]
            return True
        return False

    def _read_paper(self) -> None:
        sc = self.scenario
        agrees = self.rng.random() < sc.literature_agreement
        supports = agrees == (sc.true_effect > 0)
        n = len([e for e in self.evidence if e.source_id.startswith("P")]) + 1
        self.unread = max(0, self.unread - 1)
        self.evidence.append(Evidence(
            id=f"H1:P{n}", hypothesis_id="H1", source_id=f"P{n}",
            direction="support" if supports else "contradict",
            type="direct" if self.rng.random() < 0.5 else "indirect",
            reliability=self.rng.uniform(0.5, 1.0), similarity=self.rng.uniform(0.3, 0.9)))


# --------------------------------------------------------------------------- scenario families (DESIGN E harness)


def scenario_family(name: str, rng: random.Random) -> SimScenario:
    """The DESIGN test-scenario types, with randomised parameters."""
    effect = rng.choice([-0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
    base = dict(name=name, true_effect=effect, noise=rng.uniform(0.005, 0.02), p_fail=rng.uniform(0.05, 0.15),
                literature_agreement=rng.uniform(0.6, 0.8))
    if name == "closely_related_work":
        base.update(literature_agreement=0.85, unread_papers=10, initial_literature=5)
    elif name == "limited_resources":
        base.update(budget=0.4)
    elif name == "contradictory_evidence":
        base.update(literature_agreement=0.5)
    elif name == "weak_hypothesis":
        base.update(true_effect=rng.choice([-0.02, -0.01, 0.0]))
    elif name == "failed_experiments":
        base.update(p_fail=rng.uniform(0.3, 0.5))
    elif name == "conflicting_reviews":
        base.update(initial_tasks={"baseline": 2, "ablation": 1, "analysis": 1, "revise_hypothesis": 1, "other": 1},
                    initial_severity=rng.choice(["major", "critical"]))
    return SimScenario(**base)


FAMILIES = ["closely_related_work", "limited_resources", "contradictory_evidence", "weak_hypothesis",
            "failed_experiments", "conflicting_reviews"]


def make_scenarios(n: int, seed: int) -> list[SimScenario]:
    rng = random.Random(seed)
    return [scenario_family(FAMILIES[i % len(FAMILIES)], rng) for i in range(n)]
