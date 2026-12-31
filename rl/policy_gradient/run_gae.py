"""Train actor-critic with GAE grades on CartPole-v1 for several values of lambda, and set them beside
the one-step grade and REINFORCE with a learned baseline.

    uv run python -m rl.policy_gradient.run_gae                               # 5 seeds of each lambda
    uv run python -m rl.policy_gradient.run_gae --seeds 1 --iterations 50     # quick look
    uv run python -m rl.policy_gradient.run_gae --lambdas 0.9 1               # only some values

Everything is as in run_actor_critic's actor-critic setting: the same seeds, so the same starting
policy and the same first batch as REINFORCE; Adam at 0.01 for the actor and for the critic, 150
updates of 10 episodes, gamma 0.99, 20 critic steps per batch, and bootstrapping from the critic at
the time limit. The critic learns exactly as there. Only the actor's grade changes: from the
one-step TD error to gae(deltas, episode_ends, gamma, lam), for lam = 0.5, 0.9, 0.95 and 1.

Printed beside lambda = 0 (actor-critic, from results/actor_critic_run.json) and reward-to-go - V(s)
(results/baselines_run.json), if those files are there: the mean return of the last 10 batches
(still drawing actions), the greedy score over 20 evaluation episodes, the first update whose batch
averaged 475 or more, and how many batches had every episode at 500. Then the critic's value of the
20 evaluation episodes' first states once training is over, next to the 99.3 a 500-step episode is
worth there with gamma 0.99.

Writes rl/policy_gradient/results/gae_run.json.
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.dqn.q_net import QNet
from rl.policy_gradient.actor_critic import train_actor_critic
from rl.policy_gradient.run_actor_critic import CRITIC_LR, CRITIC_STEPS, FULL, GAMMA, describe, mean_se, start_values
from rl.policy_gradient.run_reinforce import BATCH, EVAL_EPISODES, EVAL_SEED, ITERATIONS, LR, greedy_returns

LAMBDAS = (0.5, 0.9, 0.95, 1.0)
RESULTS = pathlib.Path(__file__).parent / "results"


def run(seed, iterations, batch, lr, lam):
    """Trains one actor and one critic from seed with GAE grades, and scores them. Returns a dict for
    the results file. Built exactly like run_actor_critic.run, so lam = 0 trains the same networks
    on the same episodes as its actor-critic setting."""
    torch.manual_seed(seed)
    actor = QNet(4, 2)   # logits, the same network and starting weights as run_reinforce's policy
    critic = QNet(4, 1)  # V(s), the same shape and starting weights as run_actor_critic's critic
    env = gym.make("CartPole-v1")
    mean_grade = []

    def on_iteration(i, episodes, grades):
        mean_grade.append(float(grades.mean()))

    history = train_actor_critic(env, actor, critic, torch.optim.Adam(actor.parameters(), lr=lr),
                                 torch.optim.Adam(critic.parameters(), lr=CRITIC_LR), iterations, batch,
                                 seed=seed, gamma=GAMMA, lam=lam, critic_steps=CRITIC_STEPS,
                                 bootstrap_at_time_limit=True, on_iteration=on_iteration)
    env.close()
    return {
        "seed": seed,
        "lam": lam,
        "returns": history,
        "steps": int(sum(sum(it) for it in history)),  # CartPole pays 1 per step
        "greedy": greedy_returns(actor, EVAL_EPISODES, EVAL_SEED),
        "mean_grade": mean_grade,                       # per iteration, over every push of the batch
        "start_values": start_values(critic),
    }


def label(lam):
    return f"λ = {lam:g}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=ITERATIONS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    args = p.parse_args()

    out = {}
    for lam in args.lambdas:
        out[label(lam)] = []
        for seed in range(args.seeds):
            t0 = time.time()
            out[label(lam)].append(run(seed, args.iterations, args.batch, args.lr, lam))
            print(f"{label(lam)}, seed {seed} done in {time.time() - t0:.0f} s", flush=True)

    print("\nmean ± 1 SE over seeds")
    references = {}
    baselines = RESULTS / "baselines_run.json"
    if baselines.exists():
        ref = json.loads(baselines.read_text()).get("runs", {}).get("reward-to-go - V(s)")
        if ref:
            references["REINFORCE, reward-to-go - V(s)"] = ref
    one_step = RESULTS / "actor_critic_run.json"
    if one_step.exists():
        ref = json.loads(one_step.read_text()).get("runs", {}).get("actor-critic")
        if ref:
            references["λ = 0 (actor-critic)"] = ref
    for name, runs in references.items():
        describe(name, runs)
    for name, runs in out.items():
        describe(name, runs)

    print(f"\nthe critic's value of the evaluation starts after training (a 500-step episode is worth "
          f"{(1 - GAMMA ** FULL) / (1 - GAMMA):.1f} there)")
    for name, runs in {**references, **out}.items():
        if "start_values" in runs[0]:
            v, se = mean_se([np.mean(r["start_values"]) for r in runs])
            print(f"  {name:32s} {v:6.1f} ± {se:4.1f}")

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "gae_run.json"
    config = {"env": "CartPole-v1", "actor_lr": args.lr, "critic_lr": CRITIC_LR, "gamma": GAMMA,
              "critic_steps": CRITIC_STEPS, "bootstrap_at_time_limit": True, "batch_episodes": args.batch,
              "iterations": args.iterations, "eval_episodes": EVAL_EPISODES, "eval_seed": EVAL_SEED,
              "lambdas": args.lambdas}
    path.write_text(json.dumps({"config": config, "runs": out}))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
