"""Run REINFORCE on CartPole-v1 over several seeds and summarise the returns.

    uv run python -m rl.policy_gradient.run_reinforce                          # 5 seeds
    uv run python -m rl.policy_gradient.run_reinforce --seeds 1 --iterations 50   # quick look
    uv run python -m rl.policy_gradient.run_reinforce --live                   # same, watched in your browser

Every iteration plays --batch episodes with the policy as it is (each action drawn from the
softmax of its logits), makes one update on them, and throws them away. Prints, per seed, the mean
return of the batches in blocks of 25 iterations, then two scores at the end: the mean return over
the last 10 batches (the policy still drawing its actions, as it trained) and the greedy score
(always its most likely action, over 20 evaluation episodes it never trained on). Also prints how
many episodes and steps each seed used, to set beside DQN's 300 episodes.

--live opens a local page (http://127.0.0.1:8765/, served by rl/dqn/live.py) that draws the
learning curve as it fills in, next to DQN's (target network refreshed every 100 updates) from
rl/dqn/results/target_every100_300ep.json, against episodes, environment steps or updates. Every
--every iterations it replays one episode of the policy as it is right then, from the same start,
with how likely it was to push right at every step. Watching changes nothing about training.

Writes rl/policy_gradient/results/reinforce_run.json: the settings, and per seed every batch's
returns, the greedy evaluation returns and the step count.
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.dqn.q_net import QNet
from rl.policy_gradient.reinforce import return_weights, train_reinforce

LR = 1e-2
BATCH = 10
ITERATIONS = 150
BLOCK = 25
EVAL_EPISODES, EVAL_SEED = 20, 30_000
REPLAY_SEED = 20_000  # the live replays start from the same position every time (one per seed)
DQN_RESULTS = pathlib.Path(__file__).parents[1] / "dqn" / "results" / "target_every100_300ep.json"


def greedy_returns(net, n_episodes, seed):
    """Returns of n_episodes played with the network's most likely action; only the first reset is seeded."""
    env = gym.make("CartPole-v1")
    out = []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed) if k == 0 else env.reset()
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                a = int(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())
            obs, r, terminated, truncated, _ = env.step(a)
            total += float(r)
            done = terminated or truncated
        out.append(total)
    env.close()
    return out


def playback(net, seed):
    """One episode for the live view, drawing actions the way training does, from a fixed start and
    with its own generator, so it never touches training's environment or random draws. Returns
    {"obs": [[x, x_dot, theta, theta_dot], ...] (one more than actions), "actions": [...],
    "probs": [p(push right) at each step]}."""
    env = gym.make("CartPole-v1")
    generator = torch.Generator().manual_seed(seed)
    obs, _ = env.reset(seed=REPLAY_SEED + seed)
    states, actions, probs, done = [np.round(obs, 4).tolist()], [], [], False
    while not done:
        with torch.no_grad():
            p = torch.softmax(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0], dim=0)
        a = int(torch.multinomial(p, 1, generator=generator).item())
        obs, _, terminated, truncated, _ = env.step(a)
        states.append(np.round(obs, 4).tolist())
        actions.append(a)
        probs.append(round(float(p[1]), 4))
        done = terminated or truncated
    env.close()
    return {"obs": states, "actions": actions, "probs": probs}


def run(seed, iterations, batch, lr, weight_fn=return_weights, live=None, every=10, make_baseline=None):
    """Trains one policy from seed and scores it. Returns a dict for the results file. With live, sends
    one event per update (the batch's returns, and how sure the policy now is on the states it just
    played) and a replay every `every` updates; none of that changes training. make_baseline, if
    given, is called once, after the policy network is built, so every weighting starts from the
    same policy; what it returns is train_reinforce's baseline."""
    torch.manual_seed(seed)
    net = QNet(4, 2)  # the same shape as DQN's Q-network; here its two outputs are logits
    baseline = make_baseline() if make_baseline is not None else None
    env = gym.make("CartPole-v1")

    on_iteration = None
    if live:
        live.send({"type": "replay", "seed": seed, "it": 0, "episodes": 0, **playback(net, seed)})
        played = [0]

        def on_iteration(i, episodes, loss):
            played[0] += len(episodes)
            with torch.no_grad():
                p = torch.softmax(net(torch.cat([e.obs for e in episodes])), dim=1)
            live.send({"type": "iteration", "seed": seed, "it": i + 1,
                       "rets": [float(e.rewards.sum()) for e in episodes],
                       "sure": round(float(p.max(dim=1).values.mean()), 4)})
            if (i + 1) % every == 0 or i + 1 == iterations:
                live.send({"type": "replay", "seed": seed, "it": i + 1, "episodes": played[0], **playback(net, seed)})

    history = train_reinforce(env, net, torch.optim.Adam(net.parameters(), lr=lr), iterations, batch,
                              seed=seed, weight_fn=weight_fn, on_iteration=on_iteration, baseline=baseline)
    env.close()
    return {
        "seed": seed,
        "returns": history,
        "steps": int(sum(sum(it) for it in history)),  # CartPole pays 1 per step
        "greedy": greedy_returns(net, EVAL_EPISODES, EVAL_SEED),
    }


def dqn_reference():
    """DQN's per-episode returns (target network refreshed every 100 updates), for the live view to
    draw beside REINFORCE; None if that results file isn't there."""
    if not DQN_RESULTS.exists():
        return None
    d = json.loads(DQN_RESULTS.read_text())
    return {"label": "DQN, target network refreshed every 100 updates",
            "learning_starts": d["config"]["learning_starts"],
            "returns": [d["returns"][k] for k in sorted(d["returns"], key=int)]}


def summarise(runs, block):
    def mean_se(xs):
        xs = np.asarray(xs, dtype=float)
        return xs.mean(), (xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else float("nan"))

    print(f"\nmean batch return per block of {block} iterations")
    for r in runs:
        means = [np.mean(r["returns"][i:i + block]) for i in range(0, len(r["returns"]), block)]
        print(f"  seed {r['seed']}: " + " ".join(f"{m:6.1f}" for m in means))

    last = [np.mean(r["returns"][-10:]) for r in runs]
    greedy = [np.mean(r["greedy"]) for r in runs]
    print("\nper seed: last-10 batches (drawing) | greedy over 20 eval episodes | episodes, steps")
    for r, l, g in zip(runs, last, greedy):
        n_eps = sum(len(it) for it in r["returns"])
        print(f"  seed {r['seed']}: {l:6.1f} | {g:6.1f} ({sum(x == 500 for x in r['greedy'])}/20 reach 500)"
              f" | {n_eps} episodes, {r['steps']:,} steps")
    m, se = mean_se(last)
    gm, gse = mean_se(greedy)
    print(f"\nlast-10 batches: {m:.1f} ± {se:.1f}   greedy: {gm:.1f} ± {gse:.1f}   (mean ± 1 SE over seeds)")
    return f"last 10 batches {m:.1f} ± {se:.1f} · greedy {gm:.1f} ± {gse:.1f} (mean ± 1 SE over {len(runs)} seeds)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=ITERATIONS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--live", action="store_true", help="watch training in your browser")
    p.add_argument("--every", type=int, default=10, help="updates between live replays")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    live = None
    if args.live:
        from rl.dqn.live import Live
        live = Live(args.port, page=pathlib.Path(__file__).with_name("live.html"))
        live.send({"type": "config", "seeds": args.seeds, "iterations": args.iterations, "batch": args.batch,
                   "lr": args.lr, "every": args.every, "dqn": dqn_reference()})
        live.open()
        time.sleep(1.5)  # give the browser a moment to connect

    runs = []
    for seed in range(args.seeds):
        t0 = time.time()
        runs.append(run(seed, args.iterations, args.batch, args.lr, live=live, every=args.every))
        print(f"seed {seed} done in {time.time() - t0:.0f} s")
        if live:
            live.send({"type": "greedy", "seed": seed, "returns": runs[-1]["greedy"]})
    text = summarise(runs, BLOCK)

    out = pathlib.Path(__file__).parent / "results" / "reinforce_run.json"
    out.parent.mkdir(exist_ok=True)
    config = {"env": "CartPole-v1", "lr": args.lr, "batch_episodes": args.batch, "iterations": args.iterations,
              "weights": "return_weights", "eval_episodes": EVAL_EPISODES, "eval_seed": EVAL_SEED}
    out.write_text(json.dumps({"config": config, "runs": runs}))
    print(f"wrote {out}")

    if live:
        live.send({"type": "done", "text": text})
        input("training done. The page stays up until you press Enter here... ")


if __name__ == "__main__":
    main()
