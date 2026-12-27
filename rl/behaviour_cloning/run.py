"""Behaviour cloning on CartPole-v1: record the saved DQN expert, train a copy on its (observation,
action) pairs, and score the copy two ways.

    uv run python -m rl.behaviour_cloning.expert           # once: train and save the expert
    uv run python -m rl.behaviour_cloning.run              # 5 demonstration episodes, 5 seeds
    uv run python -m rl.behaviour_cloning.run --demos 1    # copy a single episode
    uv run python -m rl.behaviour_cloning.run --live       # same, and watch it in your browser
    uv run python -m rl.behaviour_cloning.run --seeds 1 --trace  # step through training updates (nnviz)

The expert plays --demos + --val greedy episodes. --val of them are held out whole, and every seed
trains a fresh network on the rest: the same shape as the expert's Q-network, its two outputs read
as logits, trained with cross-entropy against the expert's action. Then each copy is scored:

    accuracy   how often its top action matches the expert's, on the training rows and on the
               held-out episodes' rows; next to it, how often always picking the expert's most
               common action would match (the floor)
    return     its total reward over --eval greedy episodes on seeds the expert never demonstrated
               on (30000, 30001, ...), next to the expert's own return on the same seeds

Writes rl/behaviour_cloning/results/bc_run.json.

--live serves live.html (through rl/dqn/live.py) at http://127.0.0.1:8765/. While each seed trains
it charts the loss and accuracy after every epoch; then it plays the copy's first evaluation episode
next to the expert's episode on the same seed. At every step of the copy's episode it also asks the
expert what it would do in that state, and marks the steps where the two disagree. Asking changes
nothing about the episode: the copy's action is always the one played.

--trace records seed 0's copy into runs/bc_seed0.jsonl, one update in every --trace-every (by
default the first update of every epoch): Batch, Loss, Backprop, Update (see viz.py). It opens the
nnviz viewer on it, which fills in as training runs. Reopen it later with:
uv run python -m nnviz runs/bc_seed0.jsonl. A traced run writes its results JSON to runs/ instead
of results/, so a quick look never overwrites a full run.
"""

import argparse
import json
import math
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.expert as expert
import rl.behaviour_cloning.viz as viz
from rl.dqn.q_net import QNet

DEMOS = 5
VAL = 5
EPOCHS = 50
BATCH_SIZE = 64
LR = 1e-3
EVAL_EPISODES = 20
DEMO_SEED = 1_000
SPLIT_SEED = 0
EVAL_SEED = 30_000
PAGE = pathlib.Path(__file__).with_name("live.html")


def record(act, n_episodes, seed):
    env = gym.make("CartPole-v1")
    d = bc.rollout(env, act, n_episodes, seed=seed)
    env.close()
    return d


def clone(train, val, seed, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, on_epoch=None,
          trace=None, trace_every=None, who=None, title=viz.TITLE):
    """Train a fresh copy on `train` with behaviour cloning. Returns (net, epoch losses from train_bc).

    on_epoch(epoch, loss, train_acc, val_acc) after each epoch, counted from 1: the cross-entropy
    and accuracy over all training rows, and the accuracy over `val`'s rows, measured with no
    gradients after the epoch's last update. Watching draws no random numbers and changes nothing.

    trace: a .jsonl path to record the copy's updates into for the nnviz viewer (viz.py), one in
    every trace_every (default: the first update of every epoch). who: one (played by, labelled
    by) pair per episode of `train`, for the viewer's panel (default: the expert, both). title: the
    viewer's heading. Tracing changes nothing either.
    """
    torch.manual_seed(seed)
    net = QNet(4, 2)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n_batches = math.ceil(len(train.actions) / batch_size)
    handles = []
    if on_epoch:
        updates = 0

        def after_update(optimizer, args, kwargs):
            nonlocal updates
            updates += 1
            if updates % n_batches == 0:
                with torch.no_grad():
                    logits = net(train.obs)
                    loss = F.cross_entropy(logits, train.actions).item()
                    train_acc = (logits.argmax(dim=1) == train.actions).float().mean().item()
                    val_acc = (net(val.obs).argmax(dim=1) == val.actions).float().mean().item()
                on_epoch(updates // n_batches, loss, train_acc, val_acc)

        handles.append(opt.register_step_post_hook(after_update))
    tracer = None
    if trace:
        tracer = viz.make_tracer(net, trace, trace_every or n_batches, title=title)
        handles.append(viz.watch(net, opt, tracer, train, batch_size, who))
    losses = bc.train_bc(net, train, epochs, batch_size, opt, seed=seed)
    for h in handles:
        h.remove()
    if tracer:
        tracer.close()
    return net, losses


def playback(net, teacher, seed):
    """One greedy episode of `net` on CartPole-v1 from env.reset(seed=seed), for the live view.

    Returns {"obs": every observation including the last, "actions": the action net played in each,
    "expert": the action teacher would have chosen in each of those same observations}.
    """
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    out = {"obs": [obs.round(4).tolist()], "actions": [], "expert": []}
    act, ask = bc.greedy(net), bc.greedy(teacher)
    done = False
    while not done:
        a = act(obs)
        out["actions"].append(a)
        out["expert"].append(ask(obs))
        obs, _, terminated, truncated, _ = env.step(a)
        out["obs"].append(obs.round(4).tolist())
        done = terminated or truncated
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=int, default=DEMOS, help="expert episodes to train on")
    ap.add_argument("--val", type=int, default=VAL, help="expert episodes held out for accuracy")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--eval", type=int, default=EVAL_EPISODES, help="episodes to measure return over")
    ap.add_argument("--live", action="store_true", help="watch the run in your browser (WebGL)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--trace", action="store_true", help="record seed 0's training updates and open the nnviz viewer")
    ap.add_argument("--trace-every", type=int, default=None,
                    help="updates between recorded ones (default: the first update of every epoch)")
    args = ap.parse_args()

    if not expert.PATH.exists():
        raise SystemExit(f"no saved expert at {expert.PATH}; run `uv run python -m rl.behaviour_cloning.expert` first")
    teacher = expert.load()

    all_demos = record(bc.greedy(teacher), args.demos + args.val, DEMO_SEED)
    train, val = bc.split_episodes(all_demos, args.val, SPLIT_SEED)
    expert_returns = record(bc.greedy(teacher), args.eval, EVAL_SEED).returns
    majority = int(torch.bincount(train.actions, minlength=2).argmax())
    floor = float((val.actions == majority).float().mean())
    print(f"expert: {len(train.actions)} training rows from {args.demos} episodes "
          f"(returns {', '.join(f'{r:.0f}' for r in train.returns)}), {len(val.actions)} held-out rows "
          f"from {args.val} episodes")
    print(f"expert return on the {args.eval} evaluation episodes: mean {np.mean(expert_returns):.1f}, "
          f"min {min(expert_returns):.0f}")
    print(f"always action {majority}: held-out accuracy {floor:.3f}\n")

    live = None
    if args.live:
        from rl.dqn.live import Live
        live = Live(args.port, page=PAGE)
        live.send({"type": "config", "seeds": args.seeds, "epochs": args.epochs, "demos": args.demos,
                   "val": args.val, "n_train": len(train.actions), "n_val": len(val.actions), "floor": floor,
                   "eval": args.eval, "eval_seed": EVAL_SEED, "expert": playback(teacher, teacher, EVAL_SEED)})
        live.open()
        time.sleep(1.5)

    trace = None
    if args.trace:
        from nnviz.server import serve
        trace = pathlib.Path("runs") / "bc_seed0.jsonl"
        trace.unlink(missing_ok=True)
        when = f"one update in every {args.trace_every}" if args.trace_every else "the first update of every epoch"
        print(f"nnviz viewer: {serve(trace, port=args.port + 1)}  (records seed 0's copy: {when})\n")

    per_seed = {}
    for seed in range(args.seeds):
        t0 = time.time()
        on_epoch = None
        if live:
            on_epoch = lambda e, loss, ta, va, s=seed: live.send(
                {"type": "epoch", "seed": s, "epoch": e, "loss": loss, "train_acc": ta, "val_acc": va})
        net, losses = clone(train, val, seed, args.epochs, on_epoch=on_epoch,
                            trace=trace if seed == 0 else None, trace_every=args.trace_every)
        train_acc = bc.accuracy(net, train.obs, train.actions)
        val_acc = bc.accuracy(net, val.obs, val.actions)
        rets = record(bc.greedy(net), args.eval, EVAL_SEED).returns
        per_seed[str(seed)] = {"losses": losses, "train_acc": train_acc, "val_acc": val_acc, "returns": rets}
        print(f"seed {seed} ({time.time() - t0:.0f}s): loss {losses[0]:.3f} -> {losses[-1]:.3f}   "
              f"accuracy train {train_acc:.3f}, held-out {val_acc:.3f}   "
              f"return mean {np.mean(rets):.1f}, min {min(rets):.0f}")
        if live:
            live.send({"type": "replay", "seed": seed, "val_acc": val_acc, "mean_return": float(np.mean(rets)),
                       **playback(net, teacher, EVAL_SEED)})

    se = lambda v: np.std(v) / np.sqrt(len(v))
    va = [r["val_acc"] for r in per_seed.values()]
    rm = [np.mean(r["returns"]) for r in per_seed.values()]
    summary = (f"held-out accuracy {np.mean(va):.3f} +/- {se(va):.3f}   "
               f"return {np.mean(rm):.1f} +/- {se(rm):.1f}   (mean +/- 1 SE over {args.seeds} seeds)")
    print("\n" + summary)

    # a traced run is a look, not a result: keep it out of results/ (runs/ is gitignored)
    out = (pathlib.Path("runs") if trace else pathlib.Path(__file__).parent / "results") / "bc_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "config": {"demos": args.demos, "val": args.val, "seeds": args.seeds, "epochs": args.epochs,
                   "batch": BATCH_SIZE, "lr": LR, "eval": args.eval, "demo_seed": DEMO_SEED,
                   "split_seed": SPLIT_SEED, "eval_seed": EVAL_SEED},
        "expert": {"returns": expert_returns, "train_returns": train.returns, "val_returns": val.returns},
        "floor": {"action": majority, "val_acc": floor},
        "seeds": per_seed,
    }))
    print(f"saved {out}")

    if trace:
        print(f"trace saved: {trace}  (reopen later: uv run python -m nnviz {trace})")
    if live:
        live.send({"type": "done", "text": f"Over {args.seeds} seeds: held-out accuracy {np.mean(va):.3f}, "
                                           f"return {np.mean(rm):.1f} (expert {np.mean(expert_returns):.1f}). "
                                           f"Saved {out.name}."})
    if live or trace:
        input("training done. The pages stay up until you press Enter here... ")


if __name__ == "__main__":
    main()
