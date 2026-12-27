"""Behaviour cloning when two good drivers disagree: copies with three different heads, trained on the
pooled recordings of a left driver and a right driver on a road with a wall across the middle.

    uv run python -m rl.behaviour_cloning.run_fork                   # both views, 5 seeds
    uv run python -m rl.behaviour_cloning.run_fork --views exact     # one view
    uv run python -m rl.behaviour_cloning.run_fork --cartpole        # also the CartPole check (about a minute more)
    uv run python -m rl.behaviour_cloning.run_fork --live            # same, and watch it in your browser
    uv run python -m rl.behaviour_cloning.run_fork --seeds 1 --trace choice   # step through one head's updates (nnviz)

The recording: the left driver's DEMOS episodes from LEFT_SEED on, then the right driver's DEMOS
from RIGHT_SEED on (fork.left_driver, fork.right_driver). For every view and every seed, three
networks train on all of it (heads.train), and are played four ways over the same EVAL episodes:

    mean      the mean head, steering by its output
    argmax    the choice head, steering by its most likely value
    sample    the choice head, steering by a value drawn from its softmax every step
    plan      the plan head, drawing PLAN steps at a time and following them

Two views: "exact", where the copy sees its x as it is, and "coarse", where it sees x rounded to the
nearest fork.GRID (the drivers always see it exactly). Each copy is scored by how its episodes end,
why it hit the wall when it did (switching sides near the middle, turning back toward the middle
too soon, or too slow), and which side it passed on when it didn't.

--cartpole runs the check behind this script: two DQN experts that both balance CartPole for 500
steps (the saved one and the next seed that passes), played by switching between them at random
every step, and by pushing with the average of their two pushes.

--live serves fork_live.html (through rl/dqn/live.py) at http://127.0.0.1:8765/. As each copy
finishes training, it sends LIVE episodes of every way of playing it, plus both drivers, each
episode reset with its own seed (LIVE_SEED, LIVE_SEED + 1, ...) so all of them start in the same
place and get the same wind. These are replays for watching, apart from the scored episodes. At
every step the page also gets what the head said: the mean head's number, the choice head's three
probabilities, or the plan being followed.

--trace HEAD records seed 0's mean or choice head, in the --trace-view view (rounded by default),
into runs/fork_HEAD_VIEW_seed0.jsonl, one update in every --trace-every (by default the first update
of every epoch), and opens the nnviz viewer on it (see viz.py). The panel counts the recorded rows
that look exactly like the one being followed and how they steer. The plan head isn't drawn: nnviz
draws every output, and it has 81. A traced run writes its results JSON to runs/ instead of results/.

Writes rl/behaviour_cloning/results/fork_run.json.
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
import rl.behaviour_cloning.fork as fk
import rl.behaviour_cloning.heads as hd
import rl.behaviour_cloning.viz as viz
from rl.behaviour_cloning.run_dagger import mean_se

DEMOS = 100            # episodes per driver
LEFT_SEED = 1_000
RIGHT_SEED = 2_000
EVAL = 100             # episodes each copy is scored on
EVAL_SEED = 30_000
PLAY_SEED = 40_000     # the draws of sample and plan come from PLAY_SEED + seed
VIEWS = {"exact": hd.as_is, "coarse": fk.coarse}
SHOWN = {"exact": "exact", "coarse": "rounded"}  # what the README and the live view call each view
WAYS = ("mean", "argmax", "sample", "plan")
OUTCOMES = ("home", "wall", "lost", "off road")
CAUSES = ("switched", "turned back", "too slow")
CARTPOLE_EPISODES = 20
LIVE = 20              # episodes per way of playing sent to the live view
LIVE_SEED = 60_000     # the live view's episodes are reset with LIVE_SEED, LIVE_SEED + 1, ...
PAGE = pathlib.Path(__file__).with_name("fork_live.html")


def record():
    """The pooled recording: the left driver's episodes, then the right driver's."""
    left = bc.rollout(fk.Fork(), fk.left_driver, DEMOS, seed=LEFT_SEED)
    right = bc.rollout(fk.Fork(), fk.right_driver, DEMOS, seed=RIGHT_SEED)
    return dg.aggregate(left, right)


NEAR = fk.WALL_HALF / 2  # "near the middle" for switches; "out to the side" from here on


def switches(episode, near=NEAR):
    """How many times the copy switched between steering left and right near the middle before the
    wall: over the steps before WALL_STEP that start with |x| < near and steer at least halfway,
    the number of changes of direction. Straight steps in between neither make nor break a switch."""
    signs = [s > 0 for s, x in zip(episode.steers[:fk.WALL_STEP], episode.xs) if abs(x) < near and abs(s) >= 0.5]
    return sum(a != b for a, b in zip(signs, signs[1:]))


def turned_back(episode, near=NEAR):
    """Whether, before the wall, the copy ever steered at least halfway back toward the middle from a
    step that started out to the side (|x| >= near)."""
    return any(abs(x) >= near and s * x <= -0.5 * abs(x)
               for s, x in zip(episode.steers[:fk.WALL_STEP], episode.xs))


def cause(episode):
    """Why an episode hit the wall: "switched" if it switched sides near the middle, else "turned
    back" if it steered back toward the middle from out to the side, else "too slow"."""
    if switches(episode):
        return "switched"
    return "turned back" if turned_back(episode) else "too slow"


def summarize(episodes):
    """Counts of each outcome, why the wall was hit, which side the others passed on, and switching."""
    out = {o: sum(e.outcome == o for e in episodes) for o in OUTCOMES}
    walls = [cause(e) for e in episodes if e.outcome == "wall"]
    for c in CAUSES:
        out[f"wall_{c}"] = walls.count(c)
    past = [e for e in episodes if len(e.xs) > fk.WALL_STEP and e.outcome != "wall"]
    out["passed_left"] = sum(e.xs[fk.WALL_STEP] < 0 for e in past)
    out["passed_right"] = len(past) - out["passed_left"]
    out["switched"] = sum(switches(e) > 0 for e in episodes)
    return out


def at_turn(nets, view):
    """What the mean and choice heads say in the middle of the road at the step the drivers turn."""
    obs = torch.tensor([[0.0, fk.TURN_STEP / fk.STEPS]])
    with torch.no_grad():
        return {"mean": float(nets["mean"](view(obs))[0, 0]),
                "choice": torch.softmax(nets["choice"](view(obs))[0], 0).tolist()}


def players(nets, view, rng):
    """The four ways to play the three heads, drawing from rng where they draw."""
    return {"mean": hd.mean_policy(nets["mean"], view),
            "argmax": hd.argmax_policy(nets["choice"], view),
            "sample": hd.sample_policy(nets["choice"], view, rng),
            "plan": hd.plan_policy(nets["plan"], view, rng)}


def copies(data, view, seed, epochs, trace=None):
    """The three heads trained on data, and the four ways to play them. trace: None, or a dict with
    "head" and the trace arguments of heads.train ("trace", "trace_every", "title") for that head."""
    look = lambda h: {k: v for k, v in trace.items() if k != "head"} if trace and trace["head"] == h else {}
    trained = {h: hd.train(h, data, view, seed, epochs, **look(h)) for h in ("mean", "choice", "plan")}
    nets = {h: net for h, (net, _) in trained.items()}
    policies = players(nets, view, np.random.default_rng(PLAY_SEED + seed))
    losses = {h: losses[-1] for h, (_, losses) in trained.items()}
    return nets, policies, losses


def probes(nets, view, policies):
    """For each way of playing: what its head says about an observation, for the live view."""
    def outputs(net, obs):
        with torch.no_grad():
            return net(view(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)))[0]

    choice = lambda obs: [round(p, 4) for p in torch.softmax(outputs(nets["choice"], obs), 0).tolist()]
    return {"mean": lambda obs: round(float(outputs(nets["mean"], obs)[0]), 4),
            "argmax": choice, "sample": choice,
            "plan": lambda obs: list(policies["plan"].plan)}


def playback(act, view, seed, probe=None):
    """One episode on a Fork reset with seed, played by act, for the live view: the exact x at the
    start of every step and after the last, the x the copy saw through view, the steering, how it
    ended, and (if probe is given) probe(obs) at every step, asked after act chose."""
    env = fk.Fork()
    obs, _ = env.reset(seed=seed)
    out = {"x": [round(env.x, 4)], "seen": [], "steer": [], "probe": [], "outcome": None}
    while out["outcome"] is None:
        steer = float(act(obs))
        out["seen"].append(round(float(view(torch.as_tensor(obs).unsqueeze(0))[0, 0]), 4))
        out["steer"].append(round(steer, 4))
        if probe:
            out["probe"].append(probe(obs))
        obs, _, _, _, info = env.step(steer)
        out["x"].append(round(env.x, 4))
        out["outcome"] = info["outcome"]
    return out


def live_episodes(nets, view, seed, n=LIVE):
    """What the live view gets for one copy: n episodes of every way of playing it and of both
    drivers, episode k reset with LIVE_SEED + k. The draws come from their own generator, so
    watching changes nothing in the scored run."""
    policies = players(nets, view, np.random.default_rng(PLAY_SEED + 1_000 + seed))
    ask = probes(nets, view, policies)
    ways = {w: [playback(policies[w], view, LIVE_SEED + k, ask[w]) for k in range(n)] for w in WAYS}
    drivers = {name: [playback(act, hd.as_is, LIVE_SEED + k) for k in range(n)]
               for name, act in (("left", fk.left_driver), ("right", fk.right_driver))}
    return {"ways": ways, "drivers": drivers}


def run_view(data, view, seeds, epochs, n_eval, on_copy=None, trace=None):
    """Every seed's copies for one view, scored. Returns one dict per way, plus per-seed extras.
    on_copy(seed, nets), if given, is called with each seed's trained networks. trace, if given, is
    passed to copies() for seed 0."""
    ways = {w: [] for w in WAYS}
    extras = []
    for seed in range(seeds):
        nets, policies, losses = copies(data, view, seed, epochs, trace if seed == 0 else None)
        for w in WAYS:
            ways[w].append(summarize(fk.drive(policies[w], n_eval, EVAL_SEED)))
        extras.append({"final_loss": losses, "at_turn": at_turn(nets, view)})
        if on_copy:
            on_copy(seed, nets)
    out = {}
    for w, runs in ways.items():
        home, home_se = mean_se([r["home"] / n_eval for r in runs])
        out[w] = {"home": home, "home_se": home_se, "seeds": runs}
    return out, extras


def play_cartpole(force, n_episodes, seed):
    """Play CartPole-v1 with force(obs) -> a push between -1 and +1, applied as that fraction of the
    environment's usual 10 N push (0 is no push at all). Returns each episode's return."""
    env = gym.make("CartPole-v1")
    full = env.unwrapped.force_mag
    returns = []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed + k)
        total, done = 0.0, False
        while not done:
            f = float(force(obs))
            env.unwrapped.force_mag = full * abs(f)
            obs, r, terminated, truncated, _ = env.step(int(f > 0))
            total += r
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns


def cartpole_check(n_episodes=CARTPOLE_EPISODES):
    """Two DQN experts that both balance CartPole, mixed two ways. Trains the second one."""
    a = expert.load()
    saved_seed = torch.load(expert.PATH, weights_only=True)["seed"]
    for seed in expert.SEEDS:
        if seed == saved_seed:
            continue
        b = expert.train(seed)
        if np.mean(expert.greedy_returns(b)) >= expert.PASS_MARK:
            break
    else:
        raise RuntimeError("no second seed passed")

    def push(net):
        act = bc.greedy(net)
        return lambda obs: 1.0 if act(obs) == 1 else -1.0

    pa, pb = push(a), push(b)
    rng = np.random.default_rng(0)
    plays = {"expert A": pa, "expert B": pb,
             "switch at random every step": lambda o: pa(o) if rng.random() < 0.5 else pb(o),
             "average of the two pushes": lambda o: 0.5 * (pa(o) + pb(o))}
    out = {"seeds": [saved_seed, seed]}
    for name, force in plays.items():
        out[name] = play_cartpole(force, n_episodes, expert.CHECK_SEED)
    # how often they disagree, over the states both of them visit
    env = gym.make("CartPole-v1")
    states = torch.cat([bc.rollout(env, bc.greedy(n), 5, seed=bc_seed).obs
                        for n, bc_seed in ((a, 0), (b, 100))])
    env.close()
    with torch.no_grad():
        out["disagree"] = float((a(states).argmax(1) != b(states).argmax(1)).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default=",".join(VIEWS), help=f"comma-separated, from {list(VIEWS)}")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=hd.EPOCHS)
    ap.add_argument("--eval", type=int, default=EVAL, help="episodes to score each copy over")
    ap.add_argument("--cartpole", action="store_true", help="also run the CartPole check")
    ap.add_argument("--live", action="store_true", help="watch the copies drive in your browser")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--trace", choices=viz.HEADS, help="record seed 0's mean or choice head and open the nnviz viewer")
    ap.add_argument("--trace-view", choices=list(VIEWS), default="coarse", help="the view to trace (default coarse)")
    ap.add_argument("--trace-every", type=int, default=None,
                    help="updates between recorded ones (default: the first update of every epoch)")
    args = ap.parse_args()
    views = args.views.split(",")
    if args.trace and args.trace_view not in views:
        raise SystemExit(f"--trace-view {args.trace_view} isn't among --views {args.views}")
    if args.cartpole and not expert.PATH.exists():
        raise SystemExit(f"no saved expert at {expert.PATH}; run `uv run python -m rl.behaviour_cloning.expert` first")

    data = record()
    drivers = {name: summarize(fk.drive(act, args.eval, EVAL_SEED))
               for name, act in (("left", fk.left_driver), ("right", fk.right_driver))}
    print(f"recording: {len(data.actions)} rows from {len(data.returns)} episodes, half each driver; "
          f"every episode {'reached home' if all(r == 1 for r in data.returns) else 'did NOT all reach home'}")
    print(f"the drivers on the {args.eval} evaluation episodes: left {drivers['left']['home']} home, "
          f"right {drivers['right']['home']} home")

    live = None
    if args.live:
        from rl.dqn.live import Live
        live = Live(args.port, page=PAGE)
        live.send({"type": "config", "views": views, "seeds": args.seeds, "episodes": LIVE,
                   "steps": fk.STEPS, "wall_step": fk.WALL_STEP, "wall_half": fk.WALL_HALF,
                   "edge": fk.EDGE, "home": fk.HOME, "grid": fk.GRID, "plan": hd.PLAN})
        live.open()
        time.sleep(1.5)

    trace = None
    if args.trace:
        from nnviz.server import serve
        path = pathlib.Path("runs") / f"fork_{args.trace}_{args.trace_view}_seed0.jsonl"
        path.unlink(missing_ok=True)
        trace = {"head": args.trace, "trace": path, "trace_every": args.trace_every,
                 "title": f"Fork, {args.trace} head, {SHOWN[args.trace_view]} view"}
        print(f"nnviz viewer: {serve(path, port=args.port + 1)}  (records seed 0's {args.trace} head, "
              f"{SHOWN[args.trace_view]} view)")

    results = {}
    for name in views:
        t0 = time.time()
        on_copy = None
        if live:
            live.send({"type": "training", "view": name, "seed": 0})

            def on_copy(seed, nets, name=name):
                live.send({"type": "copy", "view": name, "seed": seed, **live_episodes(nets, VIEWS[name], seed)})
                if seed + 1 < args.seeds:
                    live.send({"type": "training", "view": name, "seed": seed + 1})
        ways, extras = run_view(data, VIEWS[name], args.seeds, args.epochs, args.eval, on_copy,
                                trace if name == args.trace_view else None)
        results[name] = {"ways": ways, "extras": extras}
        print(f"\n{name} view ({time.time() - t0:.0f}s): share of episodes home, mean ± 1 SE over "
              f"{args.seeds} copies; then totals over all {args.seeds * args.eval} episodes")
        print(f"{'copy':>8}  {'home':>14}  {'wall: switched / turned back / too slow':>40}  {'lost':>4}  {'off':>3}  "
              f"{'past the wall left / right':>26}  {'switched':>8}")
        for w in WAYS:
            r = ways[w]
            tot = {k: sum(s[k] for s in r["seeds"]) for k in r["seeds"][0]}
            walls = f"{tot['wall']:3d}: {tot['wall_switched']:3d} / {tot['wall_turned back']:3d} / {tot['wall_too slow']:3d}"
            print(f"{w:>8}  {r['home']:6.1%} ± {r['home_se']:5.1%}  {walls:>40}  {tot['lost']:4d}  {tot['off road']:3d}  "
                  f"{tot['passed_left']:12d} / {tot['passed_right']:<11d}  {tot['switched']:8d}")
        turn = extras
        print(f"in the middle at step {fk.TURN_STEP}: mean head says "
              + ", ".join(f"{e['at_turn']['mean']:+.2f}" for e in turn)
              + "; choice head's left/straight/right: "
              + ", ".join("/".join(f"{p:.2f}" for p in e["at_turn"]["choice"]) for e in turn))
        print("final training loss, mean head: " + ", ".join(f"{e['final_loss']['mean']:.3f}" for e in turn))

    cartpole = None
    if args.cartpole:
        t0 = time.time()
        cartpole = cartpole_check()
        print(f"\nCartPole, DQN seeds {cartpole['seeds']} ({time.time() - t0:.0f}s): they disagree on "
              f"{cartpole['disagree']:.1%} of the states they visit")
        for name in ("expert A", "expert B", "switch at random every step", "average of the two pushes"):
            r = cartpole[name]
            print(f"  {name:28s} mean return {np.mean(r):6.1f}, {sum(x == 500 for x in r)} of {len(r)} reach 500")

    # a traced run is a look, not a result: keep it out of results/ (runs/ is gitignored)
    out = (pathlib.Path("runs") if trace else pathlib.Path(__file__).parent / "results") / "fork_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "config": {"views": views, "seeds": args.seeds, "epochs": args.epochs, "eval": args.eval,
                   "demos": DEMOS, "left_seed": LEFT_SEED, "right_seed": RIGHT_SEED,
                   "eval_seed": EVAL_SEED, "play_seed": PLAY_SEED, "plan": hd.PLAN, "grid": fk.GRID},
        "drivers": drivers, "views": results, "cartpole": cartpole,
    }))
    print(f"\nsaved {out}")
    if trace:
        print(f"trace saved: {trace['trace']}  (reopen later: uv run python -m nnviz {trace['trace']})")

    if live:
        live.send({"type": "done", "text": "All copies trained. Share of the scored episodes home, " + "; ".join(
            f"{SHOWN[name]} view: " + ", ".join(f"{w} {results[name]['ways'][w]['home']:.0%}" for w in WAYS)
            for name in views) + f". Saved {out.name}."})
    if live or trace:
        input("done. The pages stay up until you press Enter here... ")


if __name__ == "__main__":
    main()
