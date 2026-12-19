"""Run DQN with a replay buffer and a target network on CartPole-v1, same seeds and settings as
run_replay.py, so the three curves (online, replay, replay + target network) compare directly.

    uv run python -m rl.dqn.run_target                      # 5 seeds x 300 episodes
    uv run python -m rl.dqn.run_target --live               # same, and watch it in your browser
    uv run python -m rl.dqn.run_target --target-every 100   # refresh the target more often
    uv run python -m rl.dqn.run_target --seeds 1 --trace    # step through training steps (nnviz)

Prints per-seed 25-episode blocks and last-50 averages, with the online and replay results beside
them when results/online_run.json and results/replay_run.json exist, and writes
rl/dqn/results/target_run.json.

--trace records seed 0's network every --trace-every env steps (499 by default, so the records
spread over the refresh cycle; from learning_starts on) into
runs/dqn_target_seed0.jsonl and opens the nnviz viewer on it, as run_replay.py --trace does, with
the Target stage drawn through the target network (see viz.py). Reopen it later with:
uv run python -m nnviz runs/dqn_target_seed0.jsonl
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.dqn.q_net import QNet
from rl.dqn.replay import ReplayBuffer
from rl.dqn.run_online import EPS_DECAY_STEPS, EPS_END, EPS_START, GAMMA, LR, greedy_episode
from rl.dqn.run_replay import BATCH_SIZE, BUFFER_SIZE, LEARNING_STARTS
from rl.dqn.target import TargetNetwork, train_target
from rl.dqn.train import linear_epsilon
from rl.dqn.viz import make_tracer

TARGET_EVERY = 500
# prime, so the recorded steps land at different points of the refresh cycle; at 500 every record
# would catch the copy one update after a refresh, and staleness would never show
TRACE_EVERY = 499


def run(seed, n_episodes, every, target_every, live=None, trace=None, trace_every=TRACE_EVERY):
    """Same chunking as run_online.run (it changes nothing about training); the buffer and the
    target network live across chunks."""
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    target = TargetNetwork(net, every=target_every)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    buf = ReplayBuffer(BUFFER_SIZE, 4, np.random.default_rng(1_000 + seed))
    eval_seed = 10_000 + seed
    tracer = make_tracer(net, trace, trace_every, title="DQN with a target network · CartPole-v1") if trace else None

    before = greedy_episode(net, eval_seed)
    if live:
        live.send({"type": "replay", "seed": seed, "ep": 0, **before})

    returns, steps = [], 0
    while len(returns) < n_episodes:
        k = min(every, n_episodes - len(returns))
        chunk = train_target(
            env, net, target, opt, buf, k, GAMMA,
            lambda t, off=steps: linear_epsilon(t + off, EPS_START, EPS_END, EPS_DECAY_STEPS),
            rng, BATCH_SIZE, LEARNING_STARTS, seed=seed if not returns else None, tracer=tracer,
        )
        for r in chunk:
            returns.append(r)
            if live:
                live.send({"type": "episode", "seed": seed, "ep": len(returns), "ret": r})
        steps += int(sum(chunk))
        if live:
            live.send({"type": "replay", "seed": seed, "ep": len(returns), **greedy_episode(net, eval_seed)})
    env.close()
    if tracer:
        tracer.close()
    after = greedy_episode(net, eval_seed)
    return returns, before, after


def last50(path, seeds):
    if not path.exists():
        return None
    returns = json.loads(path.read_text())["returns"]
    vals = [np.mean(returns[str(s)][-50:]) for s in seeds if str(s) in returns]
    return vals if len(vals) == len(seeds) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--target-every", type=int, default=TARGET_EVERY, help="updates between target refreshes")
    ap.add_argument("--live", action="store_true", help="watch training in your browser (WebGL)")
    ap.add_argument("--every", type=int, default=25, help="episodes between live replays")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--trace", action="store_true", help="record seed 0's training steps and open the nnviz viewer")
    ap.add_argument("--trace-every", type=int, default=TRACE_EVERY, help="env steps between recorded steps")
    args = ap.parse_args()

    trace = None
    if args.trace:
        from nnviz.server import serve
        trace = pathlib.Path("runs") / "dqn_target_seed0.jsonl"
        trace.unlink(missing_ok=True)
        print(f"nnviz viewer: {serve(trace, port=args.port + 1)}  (records seed 0 every {args.trace_every} steps)")
        if args.trace_every % args.target_every == 0:
            print(f"note: --trace-every {args.trace_every} is a multiple of --target-every {args.target_every}, so every "
                  "record sees the target at the same point of its refresh cycle")

    results = pathlib.Path(__file__).parent / "results"

    live = None
    if args.live:
        from rl.dqn.live import Live
        live = Live(args.port)
        live.send({"type": "config", "kind": "target network", "seeds": args.seeds, "episodes": args.episodes, "every": args.every})
        live.open()
        time.sleep(1.5)

    all_returns, episodes = {}, {}
    for seed in range(args.seeds):
        t0 = time.time()
        r, before, after = run(seed, args.episodes, args.every, args.target_every, live,
                               trace=trace if seed == 0 else None, trace_every=args.trace_every)
        all_returns[seed] = r
        episodes[str(seed)] = {"before": before, "after": after}
        blocks = [np.mean(r[i:i + 25]) for i in range(0, len(r), 25)]
        print(f"seed {seed} ({time.time() - t0:.0f}s)  per 25 eps: " + " ".join(f"{b:5.0f}" for b in blocks)
              + f"   max {max(r):.0f}")

    seeds = list(all_returns)
    mine = [np.mean(r[-50:]) for r in all_returns.values()]
    se = lambda v: np.std(v) / np.sqrt(len(v))
    print(f"\nlast-50 average per seed: " + " ".join(f"{x:.0f}" for x in mine))
    print(f"mean {np.mean(mine):.1f} +/- {se(mine):.1f} (1 SE over seeds)")
    for name, f in [("online", "online_run.json"), ("replay", "replay_run.json")]:
        b = last50(results / f, seeds)
        if b:
            print(f"{name}, same seeds: " + " ".join(f"{x:.0f}" for x in b) + f"   mean {np.mean(b):.1f} +/- {se(b):.1f}")

    # a traced run is a look, not a result: keep it out of results/ (runs/ is gitignored)
    out = (pathlib.Path("runs") if args.trace else results) / "target_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "kind": "target",
        "config": {"gamma": GAMMA, "lr": LR, "eps": [EPS_START, EPS_END, EPS_DECAY_STEPS],
                   "buffer": BUFFER_SIZE, "batch": BATCH_SIZE, "learning_starts": LEARNING_STARTS,
                   "target_every": args.target_every, "episodes": args.episodes, "seeds": args.seeds},
        "returns": {str(k): v for k, v in all_returns.items()},
        "episodes": episodes,
    }))
    print(f"saved {out}")

    if live:
        live.send({"type": "done", "text": f"Last-50 average per seed: {', '.join(f'{x:.0f}' for x in mine)}. Saved {out.name}."})
    if trace:
        print(f"trace saved: {trace}  (reopen later: uv run python -m nnviz {trace})")
    if live or trace:
        input("training done. The pages stay up until you press Enter here... ")


if __name__ == "__main__":
    main()
