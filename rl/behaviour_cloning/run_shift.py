"""Where does a behaviour-cloning copy go wrong? The same copies as run.py, measured on two sets of
states: the expert's held-out episodes, and the copy's own episodes.

    uv run python -m rl.behaviour_cloning.run_shift              # 5 demonstration episodes, 5 seeds
    uv run python -m rl.behaviour_cloning.run_shift --demos 1    # copy a single episode

Every copy is trained exactly as in run.py (same demonstrations, same split, same seeds), so these
are the same copies whose accuracy and return run.py reports. Then, for each copy:

    expert's states   the held-out expert episodes: at every step, does the copy's top action differ
                      from the expert's? (one minus run.py's held-out accuracy)
    copy's states     the copy plays --eval greedy episodes on the evaluation seeds; at every step it
                      actually reached, the expert is asked what it would have done there, and the
                      step counts as a disagreement when the answers differ

Then two breakdowns, pooled over all seeds:

    steps before the end   the copy's own steps, by how many steps were left in the episode, split
                           into episodes that failed (pole down or cart off the track before 500)
                           and episodes that lasted all 500 steps
    distance to the data   both sets of states, by distance to the nearest training row, in training
                           standard deviations per feature: 0 is a state the copy trained on, and a
                           large distance is somewhere the expert's recordings never went

Writes rl/behaviour_cloning/results/shift_run.json.
"""

import argparse
import json
import math
import pathlib

import gymnasium as gym
import numpy as np
import torch

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.expert as expert
import rl.behaviour_cloning.shift as shift
from rl.behaviour_cloning.run import (DEMO_SEED, DEMOS, EPOCHS, EVAL_EPISODES, EVAL_SEED, SPLIT_SEED, VAL,
                                      clone, record)

MAX_STEPS = 500  # CartPole-v1's time limit; an episode that ends sooner has failed
LEFT_EDGES = [0, 10, 25, 50, 100, 200, MAX_STEPS]
DISTANCE_EDGES = [0, 1, 2, float("inf")]


def measure(net, teacher, train, val, n_eval, eval_seed):
    """Per-row measurements of one copy, as a dict with one entry per row:

        val_disagree     (held-out expert rows) the copy's top action differs from the expert's
        val_distance     (held-out expert rows) distance to the nearest training row
        own_disagree     (rows of the copy's own episodes) the expert would have acted differently
        own_distance     (rows of the copy's own episodes) distance to the nearest training row
        own_steps_left   (rows of the copy's own episodes) steps left in the episode after this one
        own_failed       (rows of the copy's own episodes) the episode ended before MAX_STEPS

    plus "returns", the copy's return in each of its own episodes (a list of floats). Distances are
    in units of the training rows' standard deviation per feature.
    """
    scale = train.obs.std(dim=0)
    with torch.no_grad():
        val_choice = net(val.obs).argmax(dim=1)
    env = gym.make("CartPole-v1")
    own = bc.rollout(env, bc.greedy(net), n_eval, seed=eval_seed)
    env.close()
    asked = bc.relabel(teacher, own)
    lasted = torch.tensor(own.returns)[own.episode]  # CartPole pays 1 per step, so return = length
    return {
        "val_disagree": val_choice != val.actions,
        "val_distance": shift.distance_to_data(val.obs, train.obs, scale),
        "own_disagree": asked.actions != own.actions,
        "own_distance": shift.distance_to_data(own.obs, train.obs, scale),
        "own_steps_left": shift.steps_to_end(own.episode),
        "own_failed": lasted < MAX_STEPS,
        "returns": own.returns,
    }


def table(title, edges, columns):
    """Print one line per bin; columns is a list of (header, (rates, counts))."""
    def label(lo, hi):
        return f"{lo:g}+" if hi == float("inf") else f"{lo:g}-{hi:g}"

    print(title)
    print(f"  {'':>8}" + "".join(f"   {h:>30}" for h, _ in columns))
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        cells = []
        for _, (rates, counts) in columns:
            rate = "     -" if counts[k] == 0 else f"{100 * rates[k]:5.1f}%"
            cells.append(f"   {counts[k]:>8} steps, {rate} disagree")
        print(f"  {label(lo, hi):>8}" + "".join(cells))
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=int, default=DEMOS, help="expert episodes to train on")
    ap.add_argument("--val", type=int, default=VAL, help="expert episodes held out")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--eval", type=int, default=EVAL_EPISODES, help="episodes each copy plays")
    args = ap.parse_args()

    if not expert.PATH.exists():
        raise SystemExit(f"no saved expert at {expert.PATH}; run `uv run python -m rl.behaviour_cloning.expert` first")
    teacher = expert.load()
    all_demos = record(bc.greedy(teacher), args.demos + args.val, DEMO_SEED)
    train, val = bc.split_episodes(all_demos, args.val, SPLIT_SEED)

    per_seed, pooled = {}, {}
    for seed in range(args.seeds):
        net, _ = clone(train, val, seed, args.epochs)
        m = measure(net, teacher, train, val, args.eval, EVAL_SEED)
        for key, value in m.items():
            if key != "returns":
                pooled.setdefault(key, []).append(value)
        row = {"expert_states_disagree": float(m["val_disagree"].float().mean()),
               "own_states_disagree": float(m["own_disagree"].float().mean()),
               "returns": m["returns"]}
        per_seed[str(seed)] = row
        print(f"seed {seed}: the expert disagrees with the copy on {100 * row['expert_states_disagree']:4.1f}% "
              f"of its own held-out steps and {100 * row['own_states_disagree']:4.1f}% of the copy's steps   "
              f"(copy's return {np.mean(m['returns']):.1f}, {sum(r >= MAX_STEPS for r in m['returns'])} of "
              f"{args.eval} reach {MAX_STEPS})")

    se = lambda v: np.std(v) / np.sqrt(len(v))
    on_expert = [r["expert_states_disagree"] for r in per_seed.values()]
    on_own = [r["own_states_disagree"] for r in per_seed.values()]
    print(f"\nover {args.seeds} seeds (mean +/- 1 SE): the expert disagrees with the copy on "
          f"{100 * np.mean(on_expert):.1f}% +/- {100 * se(on_expert):.1f}% of the expert's held-out steps, "
          f"{100 * np.mean(on_own):.1f}% +/- {100 * se(on_own):.1f}% of the copy's own steps\n")

    p = {k: torch.cat(v) for k, v in pooled.items()}
    failed = p["own_failed"]
    left_failed = shift.rate_by_bin(p["own_steps_left"][failed], p["own_disagree"][failed], LEFT_EDGES)
    left_full = shift.rate_by_bin(p["own_steps_left"][~failed], p["own_disagree"][~failed], LEFT_EDGES)
    val_by_distance = shift.rate_by_bin(p["val_distance"], p["val_disagree"], DISTANCE_EDGES)
    own_by_distance = shift.rate_by_bin(p["own_distance"], p["own_disagree"], DISTANCE_EDGES)
    table("the copy's own steps, by steps left in the episode (all seeds pooled)", LEFT_EDGES,
          [("episodes that failed", left_failed), (f"episodes that reached {MAX_STEPS}", left_full)])
    table("by distance to the nearest training row, in training standard deviations (all seeds pooled)",
          DISTANCE_EDGES, [("expert's held-out steps", val_by_distance), ("copy's own steps", own_by_distance)])

    def rates_and_counts(binned):
        rates, counts = binned
        return {"rates": [None if math.isnan(r) else r for r in rates], "counts": counts}  # JSON has no NaN

    out = pathlib.Path(__file__).parent / "results" / "shift_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "config": {"demos": args.demos, "val": args.val, "seeds": args.seeds, "epochs": args.epochs,
                   "eval": args.eval, "demo_seed": DEMO_SEED, "split_seed": SPLIT_SEED, "eval_seed": EVAL_SEED},
        "seeds": per_seed,
        "pooled": {
            "steps_left_edges": LEFT_EDGES,
            "failed_by_steps_left": rates_and_counts(left_failed),
            "full_by_steps_left": rates_and_counts(left_full),
            "distance_edges": DISTANCE_EDGES[:-1] + [None],  # the last edge is infinity
            "expert_states_by_distance": rates_and_counts(val_by_distance),
            "own_states_by_distance": rates_and_counts(own_by_distance),
        },
    }, allow_nan=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
