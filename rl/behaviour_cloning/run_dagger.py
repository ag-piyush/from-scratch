"""DAgger on CartPole-v1, next to plain behaviour cloning given more expert episodes.

    uv run python -m rl.behaviour_cloning.run_dagger                          # 5 demos, 5 rounds of 2 episodes
    uv run python -m rl.behaviour_cloning.run_dagger --demos 1                # start from a single episode
    uv run python -m rl.behaviour_cloning.run_dagger --rounds 8 --episodes 1  # more, smaller rounds
    uv run python -m rl.behaviour_cloning.run_dagger --seeds 1 --trace        # step through the last copy's updates

Both methods start from the same copies as run.py: the same expert episodes, the same split and
the same seeds, so round 0 reproduces run.py's numbers. Then, for each seed:

    DAgger         each round, the latest copy plays --episodes episodes. The expert is asked what
                   it would have done at every step the copy reached, those steps join the training
                   data with the expert's answers as labels, and a fresh copy trains on all of it.
    more demos     each round, the expert plays --episodes more episodes of its own, they join the
                   training data, and a fresh copy trains on all of it. This is behaviour cloning
                   with a bigger recording.

Every expert answer is one label, so each round both methods get the same number of new episodes
from the expert. An expert episode always lasts 500 steps and a copy's episode may end sooner, so
DAgger never has more labels than the more-demos copy in the same round, and often has fewer.

Every copy, from both methods and every round, is scored three ways:

    return       its mean return over --eval greedy episodes on the evaluation seeds
    disagree     on those same episodes, how often the expert would have pushed the other way at
                 a step the copy reached
    held-out     how often its top action matches the expert's on the held-out expert episodes

Writes rl/behaviour_cloning/results/dagger_run.json.

--trace records seed 0's last DAgger copy, the one trained on the expert's episodes and every
round's labelled steps, into runs/bc_dagger_seed0.jsonl (see viz.py), and opens the nnviz viewer on
it. Its panel says who played the row being followed, the expert or the copy in some round; the
expert labelled them all. A traced run writes its results JSON to runs/ instead of results/.
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.dagger as dg
import rl.behaviour_cloning.expert as expert
from rl.behaviour_cloning.run import (DEMO_SEED, DEMOS, EPOCHS, EVAL_EPISODES, EVAL_SEED, SPLIT_SEED, VAL,
                                      clone, record)

ROUNDS = 5
EPISODES = 2
EXTRA_SEED = 1_500    # the more-demos copies' extra expert episodes are played from here on
ROLLOUT_SEED = 2_000  # DAgger with seed k plays its rounds from ROLLOUT_SEED + 100 * k on


def first_episodes(demos, m):
    """The first m episodes of demos, as Demos."""
    keep = demos.episode < m
    return bc.Demos(obs=demos.obs[keep], actions=demos.actions[keep], episode=demos.episode[keep],
                    returns=list(demos.returns[:m]))


def dagger_who(n_demos, rounds, episodes):
    """Who played and who labelled each episode of the last round's data, one (played by, labelled
    by) pair per episode for the trace's panel: the expert's n_demos episodes, then `episodes`
    episodes per round, each played by the copy of the round before and labelled by the expert."""
    return [("Expert", "Expert")] * n_demos + [(f"Copy, round {r}", "Expert")
                                               for r in range(1, rounds + 1) for _ in range(episodes)]


def score(net, teacher, val, n_eval, eval_seed):
    """{"returns", "return", "disagree", "val_acc"} for one copy: its returns over n_eval greedy
    episodes from env.reset(seed=eval_seed) on, their mean, the fraction of the steps in those
    episodes where the teacher's top action differs from the copy's, and the copy's accuracy on
    val's rows."""
    env = gym.make("CartPole-v1")
    own = bc.rollout(env, bc.greedy(net), n_eval, seed=eval_seed)
    env.close()
    asked = bc.relabel(teacher, own)
    return {
        "returns": own.returns,
        "return": float(np.mean(own.returns)),
        "disagree": float((asked.actions != own.actions).float().mean()),
        "val_acc": bc.accuracy(net, val.obs, val.actions),
    }


def mean_se(values):
    return float(np.mean(values)), float(np.std(values) / np.sqrt(len(values)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=int, default=DEMOS, help="expert episodes both methods start from")
    ap.add_argument("--val", type=int, default=VAL, help="expert episodes held out for accuracy")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--episodes", type=int, default=EPISODES, help="episodes added per round, per method")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--eval", type=int, default=EVAL_EPISODES, help="episodes to score each copy over")
    ap.add_argument("--trace", action="store_true", help="record seed 0's last DAgger copy and open the nnviz viewer")
    ap.add_argument("--trace-every", type=int, default=None,
                    help="updates between recorded ones (default: the first update of every epoch)")
    ap.add_argument("--port", type=int, default=8766, help="first port to try for the nnviz viewer")
    args = ap.parse_args()

    if not expert.PATH.exists():
        raise SystemExit(f"no saved expert at {expert.PATH}; run `uv run python -m rl.behaviour_cloning.expert` first")
    teacher = expert.load()
    act = bc.greedy(teacher)

    all_demos = record(act, args.demos + args.val, DEMO_SEED)
    train, val = bc.split_episodes(all_demos, args.val, SPLIT_SEED)  # exactly run.py's split
    extra = record(act, args.rounds * args.episodes, EXTRA_SEED) if args.rounds else None
    expert_returns = record(act, args.eval, EVAL_SEED).returns
    print(f"expert: starts from {len(train.actions)} rows ({args.demos} episodes), {len(val.actions)} "
          f"held-out rows ({args.val} episodes); {args.rounds} rounds of {args.episodes} episodes each, "
          f"{args.seeds} seeds\n")

    trace = None
    if args.trace:
        from nnviz.server import serve
        trace = pathlib.Path("runs") / "bc_dagger_seed0.jsonl"
        trace.unlink(missing_ok=True)
        print(f"nnviz viewer: {serve(trace, port=args.port)}  (fills in once seed 0 reaches round {args.rounds})\n")

    per_seed = {}
    for seed in range(args.seeds):
        t0 = time.time()

        def fit(data, seed=seed):
            net, _ = clone(data, val, seed, args.epochs)
            return net

        def fit_dagger(data, seed=seed):
            # dagger() calls this once per round; with --trace, seed 0's last call is recorded
            last = len(data.returns) == len(train.returns) + args.rounds * args.episodes
            if not (trace and seed == 0 and last):
                return fit(data)
            net, _ = clone(data, val, seed, args.epochs, trace=trace, trace_every=args.trace_every,
                           who=dagger_who(len(train.returns), args.rounds, args.episodes),
                           title=f"DAgger, round {args.rounds} \u00b7 CartPole-v1")
            return net

        env = gym.make("CartPole-v1")
        rounds = dg.dagger(env, teacher, train, fit_dagger, args.rounds, args.episodes, seed=ROLLOUT_SEED + 100 * seed)
        env.close()

        rows = {"dagger": [], "more_demos": []}
        for r, (net, data) in enumerate(rounds):
            rows["dagger"].append({"labels": len(data.actions), "episodes": len(data.returns),
                                   **score(net, teacher, val, args.eval, EVAL_SEED)})
            if r:
                data = dg.aggregate(train, first_episodes(extra, r * args.episodes))
                net = fit(data)  # round 0 is the same copy for both methods
            rows["more_demos"].append({"labels": len(data.actions), "episodes": len(data.returns),
                                       **score(net, teacher, val, args.eval, EVAL_SEED)})
        per_seed[str(seed)] = rows
        by_round = {k: " ".join(f"{x['return']:.0f}" for x in v) for k, v in rows.items()}
        print(f"seed {seed} ({time.time() - t0:.0f}s): return by round, DAgger {by_round['dagger']}   "
              f"more demos {by_round['more_demos']}")

    print(f"\nmean +/- 1 SE over {args.seeds} seeds; labels = rows trained on (mean over seeds); disagree = "
          f"how often the expert would have pushed the other way on the copy's own steps; held-out = "
          f"accuracy on the held-out expert episodes\n")
    head = f"{'labels':>7} {'return':>13} {'disagree':>9} {'held-out':>9}"
    print(f"{'round':>5}   {'DAgger':^41}   {'more expert demos':^41}")
    print(f"{'':>5}   {head}   {head}")
    summary = []
    for r in range(args.rounds + 1):
        line, cells = {}, []
        for method in ("dagger", "more_demos"):
            vals = [per_seed[s][method][r] for s in per_seed]
            ret, ret_se = mean_se([v["return"] for v in vals])
            dis, _ = mean_se([v["disagree"] for v in vals])
            acc, _ = mean_se([v["val_acc"] for v in vals])
            labels = float(np.mean([v["labels"] for v in vals]))
            line[method] = {"labels": labels, "return": ret, "return_se": ret_se, "disagree": dis, "val_acc": acc}
            cells.append(f"{labels:7.0f} {ret:6.1f} ± {ret_se:4.1f} {100 * dis:8.1f}% {100 * acc:8.1f}%")
        summary.append(line)
        print(f"{r:>5}   " + "   ".join(cells))
    print(f"\nexpert's own return on the evaluation episodes: mean {np.mean(expert_returns):.1f}, "
          f"min {min(expert_returns):.0f}. Round 0 is plain behaviour cloning on the first {args.demos} "
          f"episodes: the same copies as run.py")

    # a traced run is a look, not a result: keep it out of results/ (runs/ is gitignored)
    out = (pathlib.Path("runs") if trace else pathlib.Path(__file__).parent / "results") / "dagger_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "config": {"demos": args.demos, "val": args.val, "rounds": args.rounds, "episodes": args.episodes,
                   "seeds": args.seeds, "epochs": args.epochs, "eval": args.eval, "demo_seed": DEMO_SEED,
                   "split_seed": SPLIT_SEED, "eval_seed": EVAL_SEED, "extra_seed": EXTRA_SEED,
                   "rollout_seed": ROLLOUT_SEED},
        "expert": {"returns": expert_returns},
        "summary": summary,
        "seeds": per_seed,
    }))
    print(f"saved {out}")
    if trace:
        print(f"trace saved: {trace}  (reopen later: uv run python -m nnviz {trace})")
        input("The viewer stays up until you press Enter here... ")


if __name__ == "__main__":
    main()
