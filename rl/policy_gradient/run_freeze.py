"""Freeze the body of a trained one-network actor-critic and keep fitting its value head, four ways,
on CartPole-v1, then check whether the "frozen" part moved and whether the policy still plays the same.

    uv run python -m rl.policy_gradient.run_freeze                  # 5 seeds, 20 value-head batches each
    uv run python -m rl.policy_gradient.run_freeze --seeds 1        # quick look
    uv run python -m rl.policy_gradient.run_freeze --seeds 1 --trace zeroed   # step through the fitting (nnviz)

For each seed, this first trains TwoHeads(4, 2) exactly as run_shared's "one combined step" setting
does (same seed, same code, same numbers), and keeps the network, the Adam optimizer it trained
with, and the gradients its last step left behind. Then, from that same point each time, it freezes
the body and the policy head with freeze() and fits the value head with fit_value_head() for 20
batches of 10 episodes, 20 steps each:

    same optimizer, gradients set to None   the training optimizer carries on; zero_grad() sets the
                                            gradients to None, as PyTorch does by default
    same optimizer, gradients zeroed        the training optimizer carries on; zero_grad(set_to_none=False)
                                            leaves tensors of zeros
    new optimizer on the value head         a fresh Adam over trainable(net) only; gradients zeroed
    fresh value head, new optimizer         as above, but the value head starts again from new weights,
                                            to see whether the frozen body is enough to learn V(s) again

Printed, mean ± SE over seeds: the largest change in any body weight and in any policy-head weight,
the share of body weights that changed at all, how far the policy moved (the mean KL from before to
after on the first value-head batch's observations), the greedy score over 20 evaluation episodes
before and after, and the value head's value of those episodes' first states before and after,
next to the 99.3 a 500-step episode is worth there with γ = 0.99.

Writes rl/policy_gradient/results/freeze_run.json.

--trace SETTING fits that setting only (set-to-none, zeroed, new-optimizer or fresh-head: the four above,
in order) and records seed 0's value-head fitting into runs/freeze_SETTING_seed0.jsonl, one batch in
every --trace-every (every batch by default), and opens the nnviz viewer on it (see viz.py). A traced
run writes its results JSON to runs/ instead of results/.
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.policy_gradient.freeze import fit_value_head, freeze, trainable
from rl.policy_gradient.run_actor_critic import CRITIC_STEPS, FULL, GAMMA, mean_se, start_values
from rl.policy_gradient.run_reinforce import BATCH, EVAL_EPISODES, EVAL_SEED, ITERATIONS, LR, greedy_returns
from rl.policy_gradient.run_shared import LAM, VALUE_COEF
from rl.policy_gradient.shared import TwoHeads, mean_kl, train_shared
import rl.policy_gradient.viz as viz

FIT_ITERATIONS, FIT_SEED, HEAD_SEED = 20, 40_000, 50_000
RESULTS = pathlib.Path(__file__).parent / "results"

SETTINGS = {  # name: how the value head is fitted once the body and the policy head are frozen
    "same optimizer, gradients set to None": dict(optimizer="same", set_to_none=True, fresh_head=False),
    "same optimizer, gradients zeroed": dict(optimizer="same", set_to_none=False, fresh_head=False),
    "new optimizer on the value head": dict(optimizer="new", set_to_none=False, fresh_head=False),
    "fresh value head, new optimizer": dict(optimizer="new", set_to_none=False, fresh_head=True),
}
TRACE = dict(zip(("set-to-none", "zeroed", "new-optimizer", "fresh-head"), SETTINGS))  # --trace's names for them


def train_policy(seed, iterations, batch, lr):
    """Trains TwoHeads(4, 2) from seed exactly as run_shared's "one combined step" setting. Returns the
    network, its optimizer and the history of episode totals; the last step's gradients stay on the
    network's parameters."""
    torch.manual_seed(seed)
    net = TwoHeads(4, 2)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    env = gym.make("CartPole-v1")
    history = train_shared(env, net, optimizer, iterations, batch, seed=seed, gamma=GAMMA, lam=LAM,
                           value_coef=VALUE_COEF, steps=1, critic_steps=0, bootstrap_at_time_limit=True)
    env.close()
    return net, optimizer, history


def carry_on(net, optimizer, lr, how, head_seed=HEAD_SEED):
    """A copy of the trained network, with the gradients its last training step left, and the
    optimizer that fits its value head, set up the way `how` says. The body and the policy head come
    back frozen."""
    copy = TwoHeads(4, 2)
    copy.load_state_dict(net.state_dict())
    for mine, theirs in zip(copy.parameters(), net.parameters()):
        mine.grad = None if theirs.grad is None else theirs.grad.clone()
    if how["fresh_head"]:
        torch.manual_seed(head_seed)
        copy.value_head.reset_parameters()
    if how["optimizer"] == "same":
        opt = torch.optim.Adam(copy.parameters(), lr=lr)
        opt.load_state_dict(optimizer.state_dict())  # Adam's memory of every weight, body included
    freeze(copy.body)
    freeze(copy.policy_head)
    if how["optimizer"] == "new":
        opt = torch.optim.Adam(trainable(copy), lr=lr)
    return copy, opt


def flat(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()]).clone()


def measure(trained, net, obs):
    """How far the copy moved from the trained network: body and policy head."""
    body = (flat(net.body) - flat(trained.body)).abs()
    head = (flat(net.policy_head) - flat(trained.policy_head)).abs()
    with torch.no_grad():
        kl = float(mean_kl(trained.logits(obs), net.logits(obs)))
    return {"body_max_change": float(body.max()), "body_share_changed": float((body > 0).float().mean()),
            "policy_head_max_change": float(head.max()), "policy_kl": kl}


def run(seed, iterations, batch, lr, fit_iterations=FIT_ITERATIONS, settings=SETTINGS, trace=None, trace_every=1):
    """Trains one policy from seed, then fits its value head each way in `settings`. Returns a dict for
    the results file. trace: a .jsonl path to record the fitting into for the nnviz viewer (viz.py), one
    batch in every trace_every; only with a single setting. Recording changes nothing about the run."""
    if trace and len(settings) != 1:
        raise ValueError("trace records one setting's fitting: pass settings with exactly one entry")
    t0 = time.time()
    trained, optimizer, history = train_policy(seed, iterations, batch, lr)
    out = {"seed": seed, "returns": history, "greedy": greedy_returns(trained.logits, EVAL_EPISODES, EVAL_SEED),
           "start_values": start_values(trained.values), "settings": {}}
    for name, how in settings.items():
        net, opt = carry_on(trained, optimizer, lr, how, head_seed=HEAD_SEED + seed)
        env = gym.make("CartPole-v1")
        first = []
        tracer = handle = None
        if trace:
            tracer = viz.make_tracer(net, trace, trace_every, title=f"{viz.FIT_TITLE} · {name}")
            handle = viz.watch_fit(net, opt, tracer, fit_iterations, seed, GAMMA, CRITIC_STEPS)
        fit = fit_value_head(net, env, opt, fit_iterations, batch, seed=FIT_SEED + seed, gamma=GAMMA,
                             steps=CRITIC_STEPS, set_to_none=how["set_to_none"],
                             on_iteration=lambda i, episodes: first.append(episodes) if i == 0 else None,
                             on_batch=handle.on_batch if handle else None)
        if handle:
            handle.remove()
            tracer.close()
        env.close()
        obs = torch.cat([e.obs for e in first[0]])
        out["settings"][name] = {
            **measure(trained, net, obs),
            "fit_returns": fit,
            "greedy": greedy_returns(net.logits, EVAL_EPISODES, EVAL_SEED),
            "start_values": start_values(net.values),
        }
    print(f"seed {seed} done in {time.time() - t0:.0f} s", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=ITERATIONS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--fit-iterations", type=int, default=FIT_ITERATIONS)
    p.add_argument("--trace", choices=list(TRACE), help="fit this setting only, record seed 0's fitting and "
                                                          "open the nnviz viewer")
    p.add_argument("--trace-every", type=int, default=1, help="batches between recorded ones (default 1)")
    args = p.parse_args(argv)

    settings, trace = SETTINGS, None
    if args.trace:
        from nnviz.server import serve
        settings = {TRACE[args.trace]: SETTINGS[TRACE[args.trace]]}
        trace = pathlib.Path("runs") / f"freeze_{args.trace}_seed0.jsonl"
        trace.unlink(missing_ok=True)
        print(f"nnviz viewer: {serve(trace)}  (records seed 0, {TRACE[args.trace]}: one batch in every "
              f"{args.trace_every}; the policy trains first)\n")

    runs = [run(seed, args.iterations, args.batch, args.lr, args.fit_iterations, settings=settings,
                **(dict(trace=trace, trace_every=args.trace_every) if trace and seed == 0 else {}))
            for seed in range(args.seeds)]

    before_greedy = mean_se([np.mean(r["greedy"]) for r in runs])
    before_v = mean_se([np.mean(r["start_values"]) for r in runs])
    print(f"\nthe trained policies (run_shared's one combined step): greedy {before_greedy[0]:.1f} ± {before_greedy[1]:.1f}, "
          f"value of the evaluation starts {before_v[0]:.1f} ± {before_v[1]:.1f} "
          f"(a 500-step episode is worth {(1 - GAMMA ** FULL) / (1 - GAMMA):.1f} there)")
    print("\nafter freezing the body and the policy head and fitting the value head (mean ± 1 SE over seeds)")
    for name in settings:
        rows = [r["settings"][name] for r in runs]
        cols = [("body max change", "body_max_change", "{:.4f}"), ("body share changed", "body_share_changed", "{:.0%}"),
                ("policy-head max change", "policy_head_max_change", "{:.4f}"), ("policy KL", "policy_kl", "{:.4f}")]
        print(f"  {name}")
        print("    " + " | ".join(f"{label} " + fmt.format(mean_se([x[key] for x in rows])[0]) for label, key, fmt in cols))
        g = mean_se([np.mean(x["greedy"]) for x in rows])
        v = mean_se([np.mean(x["start_values"]) for x in rows])
        changed = sum(x["greedy"] != r["greedy"] for x, r in zip(rows, runs))
        print(f"    greedy {g[0]:.1f} ± {g[1]:.1f} (seeds whose greedy scores changed: {changed} of {len(runs)}) | "
              f"value of the starts {v[0]:.1f} ± {v[1]:.1f}")

    # a traced run is a look, not a result: keep it out of results/ (runs/ is gitignored)
    folder = pathlib.Path("runs") if trace else RESULTS
    folder.mkdir(exist_ok=True)
    path = folder / "freeze_run.json"
    config = {"env": "CartPole-v1", "lr": args.lr, "gamma": GAMMA, "lam": LAM, "value_coef": VALUE_COEF,
              "batch_episodes": args.batch, "iterations": args.iterations, "fit_iterations": args.fit_iterations,
              "fit_steps": CRITIC_STEPS, "fit_seed": FIT_SEED, "head_seed": HEAD_SEED,
              "eval_episodes": EVAL_EPISODES, "eval_seed": EVAL_SEED, "settings": settings}
    path.write_text(json.dumps({"config": config, "runs": runs}))
    print(f"wrote {path}")
    if trace:
        print(f"trace saved: {trace}  (reopen later: uv run python -m nnviz {trace})")
        input("done. The viewer stays up until you press Enter here... ")


if __name__ == "__main__":
    main()
