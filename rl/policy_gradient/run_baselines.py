"""Train REINFORCE on CartPole-v1 with reward-to-go and with two baselines, and measure how much the
policy gradient varies from batch to batch under each way of weighting the steps.

    uv run python -m rl.policy_gradient.run_baselines                             # 5 seeds of each
    uv run python -m rl.policy_gradient.run_baselines --seeds 1 --iterations 50   # quick look

Training. Three ways of weighting the steps, each trained exactly as run_reinforce trains (the same
seeds, so the same starting policy and the same first batch; Adam at 0.01; 150 updates of 10
episodes):

    reward-to-go                every step weighted by the reward still to come
    reward-to-go - batch mean   the same, minus the mean of those weights over the batch
    reward-to-go - V(s)         the same, minus a learned value of the state: a second network,
                                QNet(4, 1), predicts each batch's rows first and is then fitted to
                                their reward-to-go with 20 Adam steps at 0.01

They're printed side by side, after the return weights of run_reinforce if its results file
(results/reinforce_run.json) is there: the mean return of the last 10 batches (still drawing
actions), the greedy score over 20 evaluation episodes, and the first update whose batch averaged
475 or more.

The spread. Replays seed 0's reward-to-go - V(s) training and keeps three of the policies it passes
through: the one it starts from, the first to play a batch averaging 100 steps or more, and the
first to play a batch where every episode lasts 500 steps. For each, it fits a fresh V to that
policy on 50 episodes, plays 100 new batches of 10 episodes, and measures on those same batches how
much the gradient varies under five weightings: return, reward-to-go, return - batch mean,
reward-to-go - batch mean, and reward-to-go - V(s). Prints each spread as a multiple of the return
weights' spread; the cosine between each weighting's average gradient and reward-to-go - V(s)'s
(near 1 if they point the same way on average, which is the claim that a baseline adds no bias);
and how much of the reward-to-go's variation that policy's V accounts for.

Writes rl/policy_gradient/results/baselines_run.json.
"""

import argparse
import copy
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.dqn.q_net import QNet
from rl.policy_gradient.baselines import ValueBaseline, batch_mean, gradient_spread
from rl.policy_gradient.reinforce import play_episode, return_weights, reward_to_go_weights, train_reinforce
from rl.policy_gradient.run_reinforce import BATCH, ITERATIONS, LR, run

V_LR, V_STEPS = 1e-2, 20                 # the value network during training: Adam, steps per batch
SPREAD_BATCHES, SPREAD_SEED = 100, 40_000
V_FIT_EPISODES, V_FIT_STEPS = 50, 500    # the value network fitted to each kept policy before measuring
RESULTS = pathlib.Path(__file__).parent / "results"


def make_value_baseline():
    vnet = QNet(4, 1)  # the policy's shape with one output: V(s)
    return ValueBaseline(vnet, torch.optim.Adam(vnet.parameters(), lr=V_LR), fit_steps=V_STEPS)


VARIANTS = {  # name: (weight_fn, make_baseline)
    "reward-to-go": (reward_to_go_weights, None),
    "reward-to-go - batch mean": (reward_to_go_weights, lambda: batch_mean),
    "reward-to-go - V(s)": (reward_to_go_weights, make_value_baseline),
}


def keep_policies(seed, iterations, batch, lr):
    """Replays run()'s reward-to-go - V(s) training for one seed and returns the policies it passes
    through: {"start": net, "100+": net, "all 500": net}, each the network exactly as it was when it
    played the batch that qualified it. A threshold never reached is left out."""
    torch.manual_seed(seed)
    net = QNet(4, 2)
    baseline = make_value_baseline()
    env = gym.make("CartPole-v1")
    kept = {"start": copy.deepcopy(net)}
    before = [copy.deepcopy(net)]  # the policy as it was when it played the batch on_iteration sees

    def on_iteration(i, episodes, loss):
        returns = [float(e.rewards.sum()) for e in episodes]
        if "100+" not in kept and np.mean(returns) >= 100:
            kept["100+"] = before[0]
        if "all 500" not in kept and min(returns) >= 500:
            kept["all 500"] = before[0]
        before[0] = copy.deepcopy(net)

    train_reinforce(env, net, torch.optim.Adam(net.parameters(), lr=lr), iterations, batch, seed=seed,
                    weight_fn=reward_to_go_weights, on_iteration=on_iteration, baseline=baseline)
    env.close()
    return kept


def weightings(v):
    """The five weightings the spread is measured under; v is a ValueBaseline already fitted."""
    frozen_v = lambda obs, targets: v.predict(obs)  # no fitting while measuring
    return {
        "return": (return_weights, None),
        "reward-to-go": (reward_to_go_weights, None),
        "return - batch mean": (return_weights, batch_mean),
        "reward-to-go - batch mean": (reward_to_go_weights, batch_mean),
        "reward-to-go - V(s)": (reward_to_go_weights, frozen_v),
    }


def measure_spread(policy, n_batches, batch, seed):
    """Fits a fresh V to `policy`, plays n_batches new batches with it and measures the gradient's
    spread on them under every weighting. Returns a dict: mean episode length, how much of the
    reward-to-go's variation V accounts for on those batches, and per weighting its spread and the
    cosine between its average gradient and reward-to-go - V(s)'s."""
    env = gym.make("CartPole-v1")
    generator = torch.Generator().manual_seed(seed)
    fit_eps = [play_episode(env, policy, generator, seed=seed) if k == 0 else play_episode(env, policy, generator)
               for k in range(V_FIT_EPISODES)]
    torch.manual_seed(seed)
    vnet = QNet(4, 1)
    v = ValueBaseline(vnet, torch.optim.Adam(vnet.parameters(), lr=V_LR), fit_steps=V_FIT_STEPS)
    v.fit(torch.cat([e.obs for e in fit_eps]), torch.cat([reward_to_go_weights(e) for e in fit_eps]))
    batches = [[play_episode(env, policy, generator) for _ in range(batch)] for _ in range(n_batches)]
    env.close()

    obs = torch.cat([e.obs for b in batches for e in b])
    g = torch.cat([reward_to_go_weights(e) for b in batches for e in b])
    explained = 1.0 - float(((g - v.predict(obs)) ** 2).mean() / g.var()) if g.var() > 0 else float("nan")

    out = {}
    for name, (weight_fn, baseline) in weightings(v).items():
        mean, spread = gradient_spread(policy, batches, weight_fn, baseline)
        out[name] = {"spread": spread, "mean": mean}
    ref = out["reward-to-go - V(s)"]["mean"]  # the steadiest estimate of the same direction
    for r in out.values():
        norms = float(r["mean"].norm() * ref.norm())
        r["cos_with_v"] = float(r["mean"] @ ref) / norms if norms > 0 else float("nan")
        r["mean_norm"] = float(r.pop("mean").norm())
    return {"mean_length": float(np.mean([float(e.rewards.sum()) for b in batches for e in b])),
            "v_explains": explained, "weightings": out}


def first_at(returns, level=475):
    """The first update (counting from 1) whose batch averaged `level` or more, else None."""
    return next((i + 1 for i, r in enumerate(returns) if np.mean(r) >= level), None)


def mean_se(xs):
    xs = np.asarray(xs, dtype=float)
    return xs.mean(), (xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else float("nan"))


def print_training(results):
    names = list(results)
    seeds = [r["seed"] for r in results[names[0]]]
    print("\nlast 10 batches (drawing) | greedy over 20 eval episodes | first update averaging 475+")
    print("  " + " " * 8 + "".join(f"{n:>30}" for n in names))
    for k, seed in enumerate(seeds):
        cells = []
        for n in names:
            r = results[n][k]
            first = first_at(r["returns"])
            cells.append(f"{np.mean(r['returns'][-10:]):6.1f} | {np.mean(r['greedy']):5.1f} | {first or '-':>4}")
        print(f"  seed {seed}:" + "".join(f"{c:>30}" for c in cells))
    rows = []
    for n in names:
        m, se = mean_se([np.mean(r["returns"][-10:]) for r in results[n]])
        gm, gse = mean_se([np.mean(r["greedy"]) for r in results[n]])
        rows.append(f"{m:5.1f}±{se:4.1f} | {gm:5.1f}±{gse:4.1f}")
    print("  mean:  " + "".join(f"{c:>30}" for c in rows) + "   (± 1 SE over seeds)")


def print_spread(spread):
    for label, s in spread.items():
        print(f"\npolicy '{label}': episodes average {s['mean_length']:.1f} steps;"
              f" V accounts for {100 * s['v_explains']:.0f}% of the reward-to-go's variation")
        base = s["weightings"]["return"]["spread"]
        print(f"  {'weighting':<27}{'spread':>12}{'x return':>10}{'cos with rtg - V':>18}")
        for name, w in s["weightings"].items():
            ratio = w["spread"] / base if base > 0 else float("nan")
            print(f"  {name:<27}{w['spread']:12.4g}{ratio:10.3f}{w['cos_with_v']:18.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=ITERATIONS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--spread-batches", type=int, default=SPREAD_BATCHES)
    args = p.parse_args()

    results = {}
    old = RESULTS / "reinforce_run.json"
    if old.exists():
        d = json.loads(old.read_text())
        if d["config"]["iterations"] == args.iterations and d["config"]["batch_episodes"] == args.batch:
            results["return (run_reinforce)"] = d["runs"][:args.seeds]
    for name, (weight_fn, make_baseline) in VARIANTS.items():
        results[name] = []
        for seed in range(args.seeds):
            t0 = time.time()
            results[name].append(run(seed, args.iterations, args.batch, args.lr, weight_fn=weight_fn,
                                     make_baseline=make_baseline))
            print(f"{name}, seed {seed} done in {time.time() - t0:.0f} s", flush=True)
    print_training(results)

    t0 = time.time()
    kept = keep_policies(0, args.iterations, args.batch, args.lr)
    spread = {label: measure_spread(net, args.spread_batches, args.batch, SPREAD_SEED) for label, net in kept.items()}
    print(f"\nspread measured in {time.time() - t0:.0f} s")
    print_spread(spread)
    missing = [k for k in ("100+", "all 500") if k not in kept]
    if missing:
        print(f"\n(seed 0's reward-to-go - V(s) run never reached: {', '.join(missing)})")

    RESULTS.mkdir(exist_ok=True)
    config = {"env": "CartPole-v1", "lr": args.lr, "batch_episodes": args.batch, "iterations": args.iterations,
              "value_lr": V_LR, "value_steps": V_STEPS, "spread_batches": args.spread_batches,
              "spread_seed": SPREAD_SEED, "v_fit_episodes": V_FIT_EPISODES, "v_fit_steps": V_FIT_STEPS}
    out = RESULTS / "baselines_run.json"
    out.write_text(json.dumps({"config": config, "runs": {n: r for n, r in results.items() if n in VARIANTS},
                               "spread": spread}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
