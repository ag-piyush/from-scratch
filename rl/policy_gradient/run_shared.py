"""Train actor-critic with one network, a shared body under a policy head and a value head, on
CartPole-v1, three ways, and set it beside the two separate networks of run_gae.

    uv run python -m rl.policy_gradient.run_shared                              # 5 seeds of each setting
    uv run python -m rl.policy_gradient.run_shared --seeds 1 --iterations 50    # quick look
    uv run python -m rl.policy_gradient.run_shared --value-coef 1               # weigh the critic's term more
    uv run python -m rl.policy_gradient.run_shared --seeds 1 --trace critic-only   # step through updates (nnviz)

With two networks, the critic took 20 steps per batch and the actor 1. One network can't split the
steps that way, so the three settings are the three ways to try:

    one combined step           one step on the combined loss per batch: actor 1, critic 1
    combined + 19 critic-only   one combined step, then 19 steps on the critic's term alone:
                                actor 1, critic 20, but the critic's steps move the shared body
    20 combined steps           20 steps on the combined loss: critic 20, and the actor 20 too

Everything else is as in run_gae's λ = 0.95 setting: γ = 0.99, λ = 0.95, 150 updates of 10 episodes,
bootstrapping from the critic at the time limit, and Adam at learning rate 0.01, here one optimizer
for the whole network. The critic's term counts half (value_coef = 0.5). The network, TwoHeads(4, 2),
has QNet's layers with a second head, so it starts from different weights than run_gae's actor and
plays a different first batch.

Printed beside the two networks at λ = 0.95 (results/gae_run.json), if that file is there: the mean
return of the last 10 batches (still drawing actions), the greedy score over 20 evaluation episodes,
the first update whose batch averaged 475 or more, and how many batches had every episode at 500.
Then how far each batch moved the policy, as the mean KL divergence from the policy before to the
policy after, on the batch's own observations: from the combined steps and from the critic-only
steps, for the first update, the median of the first 20 and the median of all of them. Then the
critic's value of the 20 evaluation episodes' first states once training is over, next to the 99.3
a 500-step episode is worth there with γ = 0.99.

Writes rl/policy_gradient/results/shared_run.json.

--trace SETTING trains that setting only (one-step, critic-only or twenty-steps: the three above, in
order) and records seed 0's network into runs/shared_SETTING_seed0.jsonl, one update in every
--trace-every (the first of every 10 by default), and opens the nnviz viewer on it (see viz.py). A
traced run writes its results JSON to runs/ instead of results/.
"""

import argparse
import json
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.policy_gradient.run_actor_critic import CRITIC_STEPS, FULL, GAMMA, describe, mean_se, start_values
from rl.policy_gradient.run_reinforce import BATCH, EVAL_EPISODES, EVAL_SEED, ITERATIONS, LR, greedy_returns
from rl.policy_gradient.shared import TwoHeads, train_shared
import rl.policy_gradient.viz as viz

LAM, VALUE_COEF, EARLY = 0.95, 0.5, 20
RESULTS = pathlib.Path(__file__).parent / "results"

SETTINGS = {  # name: keyword arguments for train_shared
    "one combined step": dict(steps=1, critic_steps=0),
    "combined + 19 critic-only": dict(steps=1, critic_steps=CRITIC_STEPS - 1),
    "20 combined steps": dict(steps=CRITIC_STEPS, critic_steps=0),
}
TRACE = dict(zip(("one-step", "critic-only", "twenty-steps"), SETTINGS))  # --trace's names for the settings


def run(seed, iterations, batch, lr, steps, critic_steps, value_coef=VALUE_COEF, trace=None, trace_every=10,
        title=viz.TITLE):
    """Trains one TwoHeads from seed with train_shared and scores it. Returns a dict for the results file.
    trace: a .jsonl path to record the network's updates into for the nnviz viewer (viz.py), one in
    every trace_every. Recording changes nothing about the run."""
    torch.manual_seed(seed)
    net = TwoHeads(4, 2)
    env = gym.make("CartPole-v1")
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    mean_grade, kl_combined, kl_critic = [], [], []

    def on_iteration(i, episodes, grades, combined, critic):
        mean_grade.append(float(grades.mean()))
        kl_combined.append(combined)
        kl_critic.append(critic)

    tracer = handle = None
    if trace:
        tracer = viz.make_tracer(net, trace, trace_every, title=title)
        handle = viz.watch(net, optimizer, tracer, iterations, seed, GAMMA, LAM, value_coef, steps, critic_steps)
    history = train_shared(env, net, optimizer, iterations, batch,
                           seed=seed, gamma=GAMMA, lam=LAM, value_coef=value_coef, steps=steps,
                           critic_steps=critic_steps, bootstrap_at_time_limit=True, on_iteration=on_iteration,
                           on_batch=handle.on_batch if handle else None)
    if handle:
        handle.remove()
        tracer.close()
    env.close()
    return {
        "seed": seed,
        "combined_steps": steps,
        "critic_only_steps": critic_steps,
        "value_coef": value_coef,
        "returns": history,
        "steps": int(sum(sum(it) for it in history)),  # CartPole pays 1 per step
        "greedy": greedy_returns(net.logits, EVAL_EPISODES, EVAL_SEED),
        "mean_grade": mean_grade,                       # per iteration, over every push of the batch
        "kl_combined": kl_combined,                     # per iteration: how far the combined steps moved the policy
        "kl_critic": kl_critic,                         # per iteration: how far the critic-only steps moved it
        "start_values": start_values(net.values),
    }


def shift(runs, key):
    """The first update's KL, the median of the first EARLY and the median of all, each as mean ± SE
    over seeds."""
    first = mean_se([r[key][0] for r in runs])
    early = mean_se([np.median(r[key][:EARLY]) for r in runs])
    every = mean_se([np.median(r[key]) for r in runs])
    return first, early, every


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=ITERATIONS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--value-coef", type=float, default=VALUE_COEF)
    p.add_argument("--trace", choices=list(TRACE), help="train this setting only, record seed 0's updates and "
                                                          "open the nnviz viewer")
    p.add_argument("--trace-every", type=int, default=10, help="updates between recorded ones (default 10)")
    args = p.parse_args(argv)

    trace = None
    settings = SETTINGS
    if args.trace:
        from nnviz.server import serve
        settings = {TRACE[args.trace]: SETTINGS[TRACE[args.trace]]}
        trace = pathlib.Path("runs") / f"shared_{args.trace}_seed0.jsonl"
        trace.unlink(missing_ok=True)
        print(f"nnviz viewer: {serve(trace)}  (records seed 0, {TRACE[args.trace]}: one update in every "
              f"{args.trace_every})\n")

    out = {}
    for name, kwargs in settings.items():
        out[name] = []
        for seed in range(args.seeds):
            t0 = time.time()
            look = dict(trace=trace, trace_every=args.trace_every, title=f"{viz.TITLE} · {name}") if trace and seed == 0 else {}
            out[name].append(run(seed, args.iterations, args.batch, args.lr, value_coef=args.value_coef, **kwargs, **look))
            print(f"{name}, seed {seed} done in {time.time() - t0:.0f} s", flush=True)

    print("\nmean ± 1 SE over seeds")
    references = {}
    two_nets = RESULTS / "gae_run.json"
    if two_nets.exists():
        ref = json.loads(two_nets.read_text()).get("runs", {}).get(f"λ = {LAM:g}")
        if ref:
            references[f"two networks, λ = {LAM:g}"] = ref
    for name, runs in {**references, **out}.items():
        describe(name, runs)

    print(f"\nhow far each batch moved the policy: mean KL(before || after) on the batch's observations "
          f"(first update | median of the first {EARLY} | median of all)")
    for name, runs in out.items():
        for key, what in (("kl_combined", "combined steps"), ("kl_critic", "critic-only steps")):
            (f, fse), (e, ese), (a, ase) = shift(runs, key)
            print(f"  {name:28s} {what:18s} {f:9.5f} ± {fse:8.5f} | {e:9.5f} ± {ese:8.5f} | {a:9.5f} ± {ase:8.5f}")

    print(f"\nthe critic's value of the evaluation starts after training (a 500-step episode is worth "
          f"{(1 - GAMMA ** FULL) / (1 - GAMMA):.1f} there)")
    for name, runs in {**references, **out}.items():
        if "start_values" in runs[0]:
            v, se = mean_se([np.mean(r["start_values"]) for r in runs])
            print(f"  {name:28s} {v:6.1f} ± {se:4.1f}")

    # a traced run is a look, not a result: keep it out of results/ (runs/ is gitignored)
    folder = pathlib.Path("runs") if trace else RESULTS
    folder.mkdir(exist_ok=True)
    path = folder / "shared_run.json"
    config = {"env": "CartPole-v1", "lr": args.lr, "gamma": GAMMA, "lam": LAM, "value_coef": args.value_coef,
              "bootstrap_at_time_limit": True, "batch_episodes": args.batch, "iterations": args.iterations,
              "eval_episodes": EVAL_EPISODES, "eval_seed": EVAL_SEED, "settings": settings}
    path.write_text(json.dumps({"config": config, "runs": out}))
    print(f"wrote {path}")
    if trace:
        print(f"trace saved: {trace}  (reopen later: uv run python -m nnviz {trace})")
        input("training done. The viewer stays up until you press Enter here... ")


if __name__ == "__main__":
    main()
