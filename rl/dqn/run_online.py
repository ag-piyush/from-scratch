"""Run naive online DQN on CartPole-v1 over several seeds and summarise the returns.

    uv run python -m rl.dqn.run_online                      # 5 seeds x 300 episodes
    uv run python -m rl.dqn.run_online --live               # same, and watch it in your browser
    uv run python -m rl.dqn.run_online --seeds 2 --episodes 100 --live   # quick look
    uv run python -m rl.dqn.run_online --seeds 1 --episodes 100 --trace  # step through training steps (nnviz)

Prints, per seed, the average return in blocks of 25 episodes, plus the last-50 average across
seeds, and writes rl/dqn/results/online_run.json: every episode's return, plus one greedy episode
per seed played BEFORE training and one AFTER (cart states and actions, step by step).

--live opens a local WebGL page (http://127.0.0.1:8765/) that draws the learning curve as it
fills in and, every --every episodes, replays one greedy episode of the network as it is right
then. Training itself runs at full speed; the page catches up.

To replay a finished run later: DQN notes page, "Watch your agent", drop online_run.json on it.

--trace records seed 0's network every --trace-every env steps into runs/dqn_online_seed0.jsonl
(Act, Env step, Target, Loss, Backprop, Update; see viz.py) and opens the nnviz viewer on it, which
fills in as training runs. Reopen it later with: uv run python -m nnviz runs/dqn_online_seed0.jsonl
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.dqn.q_net import QNet
from rl.dqn.train import linear_epsilon, train_online
from rl.dqn.viz import make_tracer

GAMMA = 0.99
LR = 1e-3
EPS_START, EPS_END, EPS_DECAY_STEPS = 1.0, 0.05, 10_000


def greedy_episode(net, seed):
    """One episode with epsilon = 0. Returns {"obs": [[x, x_dot, theta, theta_dot], ...], "actions": [...]}."""
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    states, actions, done = [obs.round(4).tolist()], [], False
    while not done:
        with torch.no_grad():
            a = int(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())
        obs, _, terminated, truncated, _ = env.step(a)
        states.append(obs.round(4).tolist())
        actions.append(a)
        done = terminated or truncated
    env.close()
    return {"obs": states, "actions": actions}


def run(seed, n_episodes, every, live=None, trace=None, trace_every=500):
    """Trains in chunks of `every` episodes so the live view can show progress. Chunking changes
    nothing about training: only the first chunk seeds the env, and the epsilon schedule is offset
    by the steps already taken (CartPole pays +1 per step, so steps so far = sum of returns)."""
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    eval_seed = 10_000 + seed

    tracer = make_tracer(net, trace, trace_every) if trace else None

    before = greedy_episode(net, eval_seed)
    if live:
        live.send({"type": "replay", "seed": seed, "ep": 0, **before})

    returns, steps = [], 0
    while len(returns) < n_episodes:
        k = min(every, n_episodes - len(returns))
        chunk = train_online(
            env, net, opt, k, GAMMA,
            lambda t, off=steps: linear_epsilon(t + off, EPS_START, EPS_END, EPS_DECAY_STEPS),
            rng, seed=seed if not returns else None, tracer=tracer,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--live", action="store_true", help="watch training in your browser (WebGL)")
    ap.add_argument("--every", type=int, default=25, help="episodes between live replays")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--trace", action="store_true", help="record seed 0's training steps and open the nnviz viewer")
    ap.add_argument("--trace-every", type=int, default=500, help="env steps between recorded steps")
    args = ap.parse_args()

    trace = None
    if args.trace:
        from nnviz.server import serve
        trace = pathlib.Path("runs") / "dqn_online_seed0.jsonl"
        trace.unlink(missing_ok=True)
        print(f"nnviz viewer: {serve(trace, port=args.port + 1)}  (records seed 0 every {args.trace_every} steps)")

    live = None
    if args.live:
        from rl.dqn.live import Live
        live = Live(args.port)
        live.send({"type": "config", "seeds": args.seeds, "episodes": args.episodes, "every": args.every})
        live.open()
        time.sleep(1.5)  # give the browser a moment to connect

    all_returns, episodes = {}, {}
    for seed in range(args.seeds):
        t0 = time.time()
        r, before, after = run(seed, args.episodes, args.every, live,
                               trace=trace if seed == 0 else None, trace_every=args.trace_every)
        all_returns[seed] = r
        episodes[str(seed)] = {"before": before, "after": after}
        blocks = [np.mean(r[i:i + 25]) for i in range(0, len(r), 25)]
        print(f"seed {seed} ({time.time() - t0:.0f}s)  per 25 eps: " + " ".join(f"{b:5.0f}" for b in blocks)
              + f"   max {max(r):.0f}")

    last50 = [np.mean(r[-50:]) for r in all_returns.values()]
    print(f"\nlast-50 average per seed: " + " ".join(f"{x:.0f}" for x in last50))
    print(f"mean {np.mean(last50):.1f} +/- {np.std(last50) / np.sqrt(len(last50)):.1f} (1 SE over seeds)")

    # a traced run is a look, not a result: keep it out of results/ (runs/ is gitignored)
    out = (pathlib.Path("runs") if args.trace else pathlib.Path(__file__).parent / "results") / "online_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "kind": "online",
        "config": {"gamma": GAMMA, "lr": LR, "eps": [EPS_START, EPS_END, EPS_DECAY_STEPS],
                   "episodes": args.episodes, "seeds": args.seeds},
        "returns": {str(k): v for k, v in all_returns.items()},
        "episodes": episodes,
    }))
    print(f"saved {out}  (drop it on the DQN notes page, 'Watch your agent')")

    if live:
        live.send({"type": "done", "text": f"Last-50 average per seed: {', '.join(f'{x:.0f}' for x in last50)}. Saved {out.name}."})
    if trace:
        print(f"trace saved: {trace}  (reopen later: uv run python -m nnviz {trace})")
    if live or trace:
        input("training done. The pages stay up until you press Enter here... ")


if __name__ == "__main__":
    main()
