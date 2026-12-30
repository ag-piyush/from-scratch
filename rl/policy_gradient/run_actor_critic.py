"""Train one-step actor-critic on CartPole-v1 and set it beside REINFORCE with a learned baseline.

    uv run python -m rl.policy_gradient.run_actor_critic                             # 5 seeds of each setting
    uv run python -m rl.policy_gradient.run_actor_critic --seeds 1 --iterations 50   # quick look

Three settings, each trained from the same seeds as run_reinforce and run_baselines, so from the
same starting policy and the same first batch: Adam at 0.01 for the actor, 150 updates of 10
episodes, gamma 0.99. The critic is QNet(4, 1), the same shape as the baselines' V, with its own
Adam at 0.01:

    actor-critic                 20 critic steps per batch; an episode cut off at 500 steps
                                 bootstraps from the critic's value of the state it stopped in
    time limit counted as a fall the same, but the last push of a cut-off episode is graded as if
                                 the pole fell there (bootstrap_at_time_limit=False)
    one critic step per batch    the same as actor-critic, with critic_steps=1

Printed beside reward-to-go - V(s) from results/baselines_run.json, if that file is there: the
mean return of the last 10 batches (still drawing actions), the greedy score over 20 evaluation
episodes, the first update whose batch averaged 475 or more, and how many batches had every
episode at 500.

Then two things about the grades and the critic, per setting, averaged over seeds:

    the grades at the ends of perfect episodes  the mean delta of the first 50 pushes, the last 50
                                                pushes and the very last push of every episode that
                                                lasted the full 500 steps
    the critic at the start                     its value of the 20 evaluation episodes' first
                                                states once training is over, next to what a
                                                500-step episode is worth there with gamma 0.99,
                                                (1 - 0.99^500) / (1 - 0.99) = 99.3

Writes rl/policy_gradient/results/actor_critic_run.json.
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
from rl.policy_gradient.run_reinforce import BATCH, EVAL_EPISODES, EVAL_SEED, ITERATIONS, LR, greedy_returns

CRITIC_LR, CRITIC_STEPS, GAMMA = 1e-2, 20, 0.99
FULL, EDGE = 500, 50  # CartPole's time limit, and how many pushes at each end of a full episode to look at
RESULTS = pathlib.Path(__file__).parent / "results"

SETTINGS = {  # name: keyword arguments for train_actor_critic
    "actor-critic": dict(critic_steps=CRITIC_STEPS, bootstrap_at_time_limit=True),
    "time limit counted as a fall": dict(critic_steps=CRITIC_STEPS, bootstrap_at_time_limit=False),
    "one critic step per batch": dict(critic_steps=1, bootstrap_at_time_limit=True),
}


def full_episode_edges(episodes, deltas, length=FULL, n=EDGE):
    """The deltas of the first n and the last n pushes of every episode in the batch that lasted
    exactly `length` steps; `deltas` holds one per row, episodes in order. Returns two lists of
    floats, empty if no episode lasted that long."""
    first, last, start = [], [], 0
    for e in episodes:
        T = len(e.actions)
        if T == length:
            d = deltas[start:start + T]
            first += d[:n].tolist()
            last += d[-n:].tolist()
        start += T
    return first, last


def start_values(critic, n_episodes=EVAL_EPISODES, seed=EVAL_SEED):
    """The critic's value of the first state of each evaluation episode, as a list of floats."""
    env = gym.make("CartPole-v1")
    starts = [env.reset(seed=seed)[0]] + [env.reset()[0] for _ in range(n_episodes - 1)]
    env.close()
    with torch.no_grad():
        return critic(torch.as_tensor(np.array(starts), dtype=torch.float32))[:, 0].tolist()


def run(seed, iterations, batch, lr, critic_steps=CRITIC_STEPS, bootstrap_at_time_limit=True):
    """Trains one actor and one critic from seed and scores them. Returns a dict for the results file.
    The actor is built first, exactly as in run_reinforce, so every setting starts from the same
    policy as REINFORCE and plays the same first batch."""
    torch.manual_seed(seed)
    actor = QNet(4, 2)   # logits, the same network and starting weights as run_reinforce's policy
    critic = QNet(4, 1)  # V(s), the same shape and starting weights as run_baselines' value network
    env = gym.make("CartPole-v1")
    first, last, final, mean_delta = [], [], [], []

    def on_iteration(i, episodes, deltas):
        f, l = full_episode_edges(episodes, deltas)
        first.extend(f)
        last.extend(l)
        final.extend(full_episode_edges(episodes, deltas, n=1)[1])
        mean_delta.append(float(deltas.mean()))

    history = train_actor_critic(env, actor, critic, torch.optim.Adam(actor.parameters(), lr=lr),
                                 torch.optim.Adam(critic.parameters(), lr=CRITIC_LR), iterations, batch,
                                 seed=seed, gamma=GAMMA, critic_steps=critic_steps,
                                 bootstrap_at_time_limit=bootstrap_at_time_limit, on_iteration=on_iteration)
    env.close()
    return {
        "seed": seed,
        "returns": history,
        "steps": int(sum(sum(it) for it in history)),  # CartPole pays 1 per step
        "greedy": greedy_returns(actor, EVAL_EPISODES, EVAL_SEED),
        "mean_delta": mean_delta,                       # per iteration, over every push of the batch
        "full_first_delta": float(np.mean(first)) if first else None,
        "full_last_delta": float(np.mean(last)) if last else None,
        "full_final_delta": float(np.mean(final)) if final else None,
        "full_episodes": len(last) // EDGE,
        "start_values": start_values(critic),
    }


def mean_se(xs):
    xs = np.asarray([x for x in xs if x is not None], dtype=float)
    if len(xs) == 0:
        return float("nan"), float("nan")
    return xs.mean(), (xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else float("nan"))


def first_reaching(returns, level=475):
    for i, batch in enumerate(returns):
        if np.mean(batch) >= level:
            return i + 1
    return None


def describe(name, runs):
    last = [np.mean(r["returns"][-10:]) for r in runs]
    greedy = [np.mean(r["greedy"]) for r in runs]
    m, se = mean_se(last)
    gm, gse = mean_se(greedy)
    firsts = [first_reaching(r["returns"]) for r in runs]
    reached = sorted(f for f in firsts if f is not None)
    when = f"{reached[0]} to {reached[-1]}" if reached else "never"
    if reached and len(reached) < len(firsts):
        when += f"; never for {len(firsts) - len(reached)} seed(s)"
    perfect = [sum(min(b) >= FULL for b in r["returns"]) for r in runs]
    print(f"  {name:32s} last 10 {m:6.1f} ± {se:5.1f} | greedy {gm:6.1f} ± {gse:5.1f} | "
          f"first 475+ batch: {when} | all-500 batches {min(perfect)} to {max(perfect)}")
    print(f"  {'':32s} per seed, last 10: " + " ".join(f"{x:6.1f}" for x in last))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=ITERATIONS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    args = p.parse_args()

    out = {}
    for name, kwargs in SETTINGS.items():
        out[name] = []
        for seed in range(args.seeds):
            t0 = time.time()
            out[name].append(run(seed, args.iterations, args.batch, args.lr, **kwargs))
            print(f"{name}, seed {seed} done in {time.time() - t0:.0f} s", flush=True)

    print("\nmean ± 1 SE over seeds")
    baselines = RESULTS / "baselines_run.json"
    if baselines.exists():
        d = json.loads(baselines.read_text())
        ref = d.get("runs", {}).get("reward-to-go - V(s)")
        if ref:
            describe("REINFORCE, reward-to-go - V(s)", ref)
    for name, runs in out.items():
        describe(name, runs)

    print(f"\nthe grades at the ends of perfect episodes: mean delta of the first {EDGE} pushes, the last {EDGE}"
          f" and the very last")
    for name, runs in out.items():
        n = sum(r["full_episodes"] for r in runs)
        f, _ = mean_se([r["full_first_delta"] for r in runs])
        l, _ = mean_se([r["full_last_delta"] for r in runs])
        v, _ = mean_se([r["full_final_delta"] for r in runs])
        print(f"  {name:32s} first {f:7.2f} | last {l:7.2f} | very last {v:7.2f}   ({n} full episodes over all seeds)")

    print(f"\nthe critic's value of the evaluation starts after training (a 500-step episode is worth "
          f"{(1 - GAMMA ** FULL) / (1 - GAMMA):.1f} there)")
    for name, runs in out.items():
        v, se = mean_se([np.mean(r["start_values"]) for r in runs])
        print(f"  {name:32s} {v:6.1f} ± {se:4.1f}")

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "actor_critic_run.json"
    config = {"env": "CartPole-v1", "actor_lr": args.lr, "critic_lr": CRITIC_LR, "gamma": GAMMA,
              "batch_episodes": args.batch, "iterations": args.iterations, "eval_episodes": EVAL_EPISODES,
              "eval_seed": EVAL_SEED, "settings": SETTINGS}
    path.write_text(json.dumps({"config": config, "runs": out}))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
