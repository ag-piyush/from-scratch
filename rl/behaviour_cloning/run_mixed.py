"""Behaviour cloning on CartPole-v1 when not every recording is the expert's: plain behaviour cloning
on everything, next to filtered behaviour cloning on the best episodes only.

    uv run python -m rl.behaviour_cloning.run_mixed                     # both weak drivers, 5 seeds
    uv run python -m rl.behaviour_cloning.run_mixed --drivers swing     # one weak driver
    uv run python -m rl.behaviour_cloning.run_mixed --weak 0,1,2,4,8    # more mixes

The expert's recording is run.py's: the same 5 training episodes, the same 5 held-out episodes.
Each weak driver plays its own episodes from WEAK_SEED on:

    lean     pushes toward the side the pole leans (mixed.lean_driver)
    swing    pushes toward the side the pole is turning (mixed.swing_driver)

For each weak driver and each --weak multiple m, the training data is the expert's 5 episodes
followed by the driver's first episodes, as many as it takes for its rows to reach m times the
expert's (so m = 0 is the expert alone, and m = 1 gives each driver about half the rows). Every
--keep fraction f is trained on, for every seed:

    f = 1        plain behaviour cloning: every row, whoever drove
    f < 1        filtered behaviour cloning: the best whole episodes by return, taken until they
                 hold at least f of the rows (mixed.best_episodes)

Each copy is the same network as run.py's, trained the same way, and scored by its mean return over
--eval greedy episodes on the evaluation seeds and its accuracy on the expert's held-out episodes.
The table also shows how many rows each copy trained on and what share of them came from the expert.

Writes rl/behaviour_cloning/results/mixed_run.json.
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.dagger as dg
import rl.behaviour_cloning.expert as expert
import rl.behaviour_cloning.mixed as mx
from rl.behaviour_cloning.run import DEMO_SEED, DEMOS, EPOCHS, EVAL_EPISODES, EVAL_SEED, SPLIT_SEED, VAL, clone, record
from rl.behaviour_cloning.run_dagger import first_episodes, mean_se

DRIVERS = {"lean": mx.lean_driver, "swing": mx.swing_driver}
DESCRIBE = {"lean": "pushes toward the side the pole leans",
            "swing": "pushes toward the side the pole is turning"}
WEAK = (0, 1, 4)             # weak driver's rows, as a multiple of the expert's training rows
KEEP = (1.0, 0.5, 0.25, 0.1)  # share of rows kept; 1 is plain behaviour cloning
WEAK_SEED = 5_000            # the weak drivers' episodes are played from here on


def record_rows(act, n_rows, seed):
    """Play act on CartPole-v1, one episode after another, until the recording holds at least n_rows
    rows. Only the first reset is seeded, so this is bc.rollout's recording for however many
    episodes it took."""
    env = gym.make("CartPole-v1")
    d = bc.rollout(env, act, 1, seed=seed)
    while len(d.actions) < n_rows:
        d = dg.aggregate(d, bc.rollout(env, act, 1))  # the same env carries on, unseeded
    env.close()
    return d


def first_rows(demos, n_rows):
    """The fewest first episodes of demos that hold at least n_rows rows between them (none if
    n_rows <= 0). Raises ValueError if demos doesn't hold that many rows."""
    if n_rows > len(demos.actions):
        raise ValueError(f"wanted {n_rows} rows, the recording has {len(demos.actions)}")
    if n_rows <= 0:
        return first_episodes(demos, 0)
    lengths = torch.bincount(demos.episode, minlength=len(demos.returns))
    m = int(torch.searchsorted(torch.cumsum(lengths, 0), n_rows)) + 1  # first episode count reaching n_rows
    return first_episodes(demos, m)


def filtered(expert_demos, weak_demos, keep):
    """(data, expert_rows): the expert's episodes followed by the weak driver's, filtered with
    mixed.best_episodes(…, keep), and how many of the rows kept are the expert's."""
    mix = dg.aggregate(expert_demos, weak_demos)
    data = mx.best_episodes(mix, keep)
    # the same filter on a copy whose only column says who drove each row: the rows it keeps are
    # the rows above, so its sum counts the expert's
    who = torch.cat([torch.ones(len(expert_demos.actions)), torch.zeros(len(weak_demos.actions))])
    expert_rows = int(mx.best_episodes(mix._replace(obs=who.unsqueeze(1)), keep).obs.sum())
    return data, expert_rows


def evaluate(net, val, n_eval):
    returns = record(bc.greedy(net), n_eval, EVAL_SEED).returns
    return {"returns": returns, "return": float(np.mean(returns)),
            "val_acc": bc.accuracy(net, val.obs, val.actions)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drivers", default=",".join(DRIVERS), help=f"comma-separated, from {list(DRIVERS)}")
    ap.add_argument("--weak", default=",".join(map(str, WEAK)), help="weak rows as multiples of the expert's")
    ap.add_argument("--keep", default=",".join(map(str, KEEP)), help="shares of rows kept; 1 = plain BC")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--eval", type=int, default=EVAL_EPISODES, help="episodes to score each copy over")
    args = ap.parse_args()
    drivers = args.drivers.split(",")
    multiples = [float(x) for x in args.weak.split(",")]
    keeps = [float(x) for x in args.keep.split(",")]

    if not expert.PATH.exists():
        raise SystemExit(f"no saved expert at {expert.PATH}; run `uv run python -m rl.behaviour_cloning.expert` first")
    teacher = expert.load()
    all_demos = record(bc.greedy(teacher), DEMOS + VAL, DEMO_SEED)
    train, val = bc.split_episodes(all_demos, VAL, SPLIT_SEED)  # exactly run.py's split
    expert_returns = record(bc.greedy(teacher), args.eval, EVAL_SEED).returns
    n_expert = len(train.actions)
    print(f"expert: {n_expert} training rows ({DEMOS} episodes), {len(val.actions)} held-out rows; "
          f"its own return on the {args.eval} evaluation episodes: {np.mean(expert_returns):.1f}")

    cache = {}  # m = 0 trains on the expert alone, the same for every driver

    def cell(weak, m, keep):
        key = (0.0, keep) if m == 0 else None
        if key in cache:
            return cache[key]
        data, expert_rows = filtered(train, weak, keep)
        seeds = []
        for seed in range(args.seeds):
            net, _ = clone(data, val, seed, args.epochs)
            seeds.append(evaluate(net, val, args.eval))
        ret, ret_se = mean_se([s["return"] for s in seeds])
        out = {"weak": m, "keep": keep, "rows": len(data.actions), "expert_rows": expert_rows,
               "episodes": len(data.returns), "return": ret, "return_se": ret_se,
               "val_acc": float(np.mean([s["val_acc"] for s in seeds])), "seeds": seeds}
        if key:
            cache[key] = out
        return out

    results = {}
    for name in drivers:
        t0 = time.time()
        act = DRIVERS[name]
        weak_all = record_rows(act, int(max(multiples) * n_expert), WEAK_SEED)
        own = record(act, args.eval, EVAL_SEED).returns
        cells = []
        for m in multiples:
            weak = first_rows(weak_all, int(m * n_expert))
            for keep in keeps:
                cells.append({"weak_episodes": len(weak.returns), "weak_rows": len(weak.actions),
                              **cell(weak, m, keep)})
        results[name] = {"own_returns": own, "cells": cells}

        print(f"\n{name} driver, which {DESCRIBE[name]} ({time.time() - t0:.0f}s): its own return on the "
              f"evaluation episodes is {np.mean(own):.1f}")
        print(f"each cell: mean return ± 1 SE over {args.seeds} copies, then rows trained on and the share of them "
              f"from the expert")
        heads = [f"keep {k:.0%}" + (" (plain BC)" if k == 1 else "") for k in keeps]
        print(f"{'weak rows':>9}" + "".join(f"   {h:<25}" for h in heads))
        for m in multiples:
            row = [c for c in cells if c["weak"] == m]
            print(f"{format(m, 'g') + 'x':>9}" + "".join(
                f"   {c['return']:5.1f} ± {c['return_se']:4.1f} {c['rows']:6d} {c['expert_rows'] / c['rows']:4.0%}"
                for c in row))

    out = pathlib.Path(__file__).parent / "results" / "mixed_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "config": {"drivers": drivers, "weak": multiples, "keep": keeps, "seeds": args.seeds,
                   "epochs": args.epochs, "eval": args.eval, "demos": DEMOS, "val": VAL,
                   "demo_seed": DEMO_SEED, "split_seed": SPLIT_SEED, "eval_seed": EVAL_SEED,
                   "weak_seed": WEAK_SEED},
        "expert": {"returns": expert_returns, "training_rows": n_expert},
        "drivers": results,
    }))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
