# Offline tests for D.3 (rl_controller.py, labsim.py, train_rl.py). No LLM. Run: "pytest tests/test_rl.py"
import numpy as np
import pytest

from module_A_tooling.config import ACTION_COSTS
from module_A_tooling.schemas import BeliefState, RevisionTask
from module_D_workflow_csp_rl.labsim import LabSim, SimScenario, make_scenarios
from module_D_workflow_csp_rl.rl_controller import (ACTIONS, DIM, LinUCB, cheapest_first, featurize,
                                                    largest_gain, observation, pick_target, reviewer_order,
                                                    reward)
from module_D_workflow_csp_rl.train_rl import compare, train

TASKS = [RevisionTask(id="T1", text="a", type="ablation", severity="major"),
         RevisionTask(id="T2", text="b", type="baseline", severity="major"),
         RevisionTask(id="T3", text="c", type="analysis", severity="minor"),
         RevisionTask(id="T4", text="d", type="baseline", severity="critical")]


def test_featurize_matches_design_section_7_8():
    # DESIGN 7.8 round 1: [0.674, 0.80, 0.50, 1, 1, 1, 0, 0, 1]
    b = BeliefState(hypothesis_id="H1", alpha=2.785, beta=1.68, mean=0.62, ci_low=0.253, ci_high=0.927,
                    total_weight=2.8, preliminary=True)
    x = featurize(observation(b, 0.8, 1.0, 5.0, TASKS[:3]))
    assert x.shape == (DIM,) == (9,)
    assert np.allclose(x, [0.674, 0.80, 0.50, 1, 1, 1, 0, 0, 1])


def test_target_rule_picks_the_most_severe_task_of_the_type():
    assert pick_target("add_baseline", TASKS).id == "T4"
    assert pick_target("ablation", TASKS).id == "T1"
    assert pick_target("revise_hypothesis", TASKS) is None and pick_target("run_experiment", TASKS) is None


def test_reward_formula():
    b0 = BeliefState(hypothesis_id="H", alpha=1, beta=1, mean=.5, ci_low=.2, ci_high=.874, total_weight=1, preliminary=True)
    b1 = b0.model_copy(update={"ci_low": .3, "ci_high": .921})
    prev, now = observation(b0, 1, 1, 5, []), observation(b1, .9, 1, 6, [])
    # DESIGN 7.8 round 1: 0.10 + 0.053 - 0.5*0.10 (validity weight applies on top)
    assert reward(prev, now, 0.1, 0.0) == pytest.approx(0.10 + 0.053 - 0.05, abs=1e-3)


def test_linucb_respects_mask_and_round_trips(tmp_path):
    bandit = LinUCB(alpha=1.0)
    x = np.ones(DIM)
    for _ in range(20):
        bandit.update(ACTIONS.index("ablation"), x, 1.0)
    assert ACTIONS[bandit.select(x, range(len(ACTIONS)))] != "ablation"   # untried arms win on exploration bonus
    bandit.alpha = 0.0
    assert ACTIONS[bandit.select(x, range(len(ACTIONS)))] == "ablation"   # pure exploitation
    assert ACTIONS[bandit.select(x, [ACTIONS.index("read_paper")])] == "read_paper"
    bandit.save(tmp_path / "w.npz")
    loaded = LinUCB.load(tmp_path / "w.npz", alpha=0.1)
    assert np.allclose(loaded.A, bandit.A) and loaded.alpha == 0.1 and loaded.trained_steps == 20
    with pytest.raises(ValueError):
        bandit.select(x, [])


def test_baselines_choose_allowed_actions():
    allowed = ["run_experiment", "add_baseline", "read_paper", "analyse_errors"]
    assert cheapest_first(allowed, TASKS) == "read_paper"
    assert reviewer_order(allowed, TASKS) == "add_baseline"          # T1 ablation not allowed, T2 baseline is
    assert largest_gain(allowed, TASKS) == "add_baseline"            # critical T4


def test_labsim_masks_spends_and_ends():
    sim = LabSim(rng_seed=3)
    obs = sim.reset(SimScenario(name="t", initial_tasks={"baseline": 1}, budget=0.25))
    allowed = sim.allowed_actions()
    assert "add_baseline" in allowed and "ablation" not in allowed and "revise_hypothesis" not in allowed
    assert obs.budget_left == 1.0
    obs, r, done = sim.step("add_baseline")
    assert sim.budget == pytest.approx(0.25 - ACTION_COSTS["add_baseline"]) and isinstance(r, float)
    with pytest.raises(ValueError):
        sim.step("ablation")
    while not done:
        obs, r, done = sim.step(sim.allowed_actions()[0])
    assert sim.budget < max(ACTION_COSTS.values()) or sim.steps == sim.max_steps or not sim.open_tasks


def test_labsim_is_deterministic():
    def run(seed):
        sim, out = LabSim(rng_seed=seed), []
        sim.reset(make_scenarios(1, seed=7)[0])
        done = False
        while not done:
            obs, r, done = sim.step(sim.allowed_actions()[0])
            out.append(round(r, 6))
        return out
    assert run(1) == run(1)


def test_trained_bandit_beats_random_on_held_out_scenarios():
    bandit = train(episodes=300, seed=0)
    results = compare(bandit, n_eval=60, seed=999)
    assert results["linucb"]["mean_reward"] > results["random"]["mean_reward"]
    assert 0.0 <= results["linucb"]["direction_correct"] <= 1.0
