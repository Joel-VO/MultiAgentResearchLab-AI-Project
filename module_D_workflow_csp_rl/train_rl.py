"""
D.3: train the LinUCB controller on LabSim and evaluate it against the three DESIGN baselines on held-out
scenarios. Writes module_D_workflow_csp_rl/linucb_weights.npz (loaded by the real loop) and rl_eval.json.

    python -m module_D_workflow_csp_rl.train_rl                     # config.RL_EPISODES episodes
    python -m module_D_workflow_csp_rl.train_rl --episodes 500 --eval 200

Metrics per policy (held-out scenarios): mean cumulative reward, mean cost spent, share of episodes whose
final belief points the right way (independent of the reward design), mean steps.
"""
import argparse
import json
import random
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from module_A_tooling.config import ACTION_COSTS, RL_ALPHA_DEPLOY, RL_ALPHA_TRAIN, RL_EPISODES
from module_D_workflow_csp_rl.labsim import LabSim, SimScenario, make_scenarios
from module_D_workflow_csp_rl.rl_controller import ACTIONS, BASELINES, WEIGHTS_PATH, LinUCB, featurize

EVAL_PATH = Path(__file__).resolve().parent / "rl_eval.json"
Policy = Callable[[LabSim], str]


def train(episodes: int = RL_EPISODES, seed: int = 0, alpha: float = RL_ALPHA_TRAIN) -> LinUCB:
    bandit = LinUCB(alpha=alpha)
    scenarios = make_scenarios(max(60, episodes // 10), seed=seed)
    rng = random.Random(seed)
    sim = LabSim(rng_seed=seed)
    for _ in range(episodes):
        obs, done = sim.reset(rng.choice(scenarios)), False
        while not done:
            x = featurize(obs)
            a = bandit.select(x, [ACTIONS.index(n) for n in sim.allowed_actions()])
            obs, r, done = sim.step(ACTIONS[a])
            bandit.update(a, x, r)
    return bandit


def bandit_policy(bandit: LinUCB) -> Policy:
    def choose(sim: LabSim) -> str:
        allowed = [ACTIONS.index(n) for n in sim.allowed_actions()]
        return ACTIONS[bandit.select(featurize(sim.obs), allowed)]
    return choose


def baseline_policy(name: str) -> Policy:
    fn = BASELINES[name]
    return lambda sim: fn(sim.allowed_actions(), list(sim.open_tasks))


def random_policy(seed: int) -> Policy:
    rng = random.Random(seed)
    return lambda sim: rng.choice(sim.allowed_actions())


def evaluate(policy: Policy, scenarios: list[SimScenario], seed: int = 1) -> dict[str, float]:
    sim = LabSim(rng_seed=seed)
    rewards, costs, correct, steps = [], [], [], []
    for sc in scenarios:
        sim.reset(sc)
        total, spent, done = 0.0, 0.0, not sim.allowed_actions()
        while not done:
            action = policy(sim)
            _, r, done = sim.step(action)
            total += r
            spent += ACTION_COSTS[action]
        rewards.append(total), costs.append(spent), correct.append(sim.direction_correct()), steps.append(sim.steps)
    return {"mean_reward": float(np.mean(rewards)), "mean_cost": float(np.mean(costs)),
            "direction_correct": float(np.mean(correct)), "mean_steps": float(np.mean(steps))}


def compare(bandit: LinUCB, n_eval: int = 300, seed: int = 12345) -> dict[str, dict[str, float]]:
    """Held-out scenarios (a different seed than training). The bandit is evaluated frozen, deploy alpha."""
    held_out = make_scenarios(n_eval, seed=seed)
    frozen = LinUCB(alpha=RL_ALPHA_DEPLOY)
    frozen.A, frozen.b = bandit.A.copy(), bandit.b.copy()
    out = {"linucb": evaluate(bandit_policy(frozen), held_out)}
    for name in BASELINES:
        out[name] = evaluate(baseline_policy(name), held_out)
    out["random"] = evaluate(random_policy(seed), held_out)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train LinUCB on LabSim and compare it with the baselines.")
    ap.add_argument("--episodes", type=int, default=RL_EPISODES)
    ap.add_argument("--eval", type=int, default=300, help="held-out evaluation scenarios")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    bandit = train(args.episodes, args.seed)
    bandit.save(WEIGHTS_PATH)
    results = compare(bandit, args.eval)
    EVAL_PATH.write_text(json.dumps({"episodes": args.episodes, "eval_scenarios": args.eval,
                                     "results": results}, indent=2))
    print(f"trained {bandit.trained_steps} steps over {args.episodes} episodes -> {WEIGHTS_PATH.name}")
    print(f"{'policy':<16}{'reward':>10}{'cost':>8}{'right dir':>11}{'steps':>8}")
    for name, m in sorted(results.items(), key=lambda kv: -kv[1]["mean_reward"]):
        print(f"{name:<16}{m['mean_reward']:>10.3f}{m['mean_cost']:>8.3f}{m['direction_correct']:>11.2f}"
              f"{m['mean_steps']:>8.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
