"""Tests for the nnviz hookup (viz.py): tracing must not change training, and each recorded step
must hold the six stages with the right numbers.

    uv run pytest rl/dqn/test_viz.py
"""

import json

import gymnasium as gym
import numpy as np
import torch

from rl.dqn.q_net import QNet
from rl.dqn.train import train_online
from rl.dqn.viz import make_tracer


def run(trace=None, every=1, episodes=3):
    torch.manual_seed(0)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    tracer = make_tracer(net, trace, every) if trace else None
    returns = train_online(env, net, opt, episodes, 0.99, lambda t: 0.3, np.random.default_rng(0),
                           seed=0, tracer=tracer)
    env.close()
    return returns, [p.detach().clone() for p in net.parameters()]


def records(path):
    return [json.loads(l) for l in path.read_text().splitlines()][1:]


def test_tracing_does_not_change_training(tmp_path):
    plain_returns, plain_w = run()
    traced_returns, traced_w = run(tmp_path / "t.jsonl", every=1)
    assert traced_returns == plain_returns
    assert all(torch.equal(a, b) for a, b in zip(plain_w, traced_w))


def test_one_record_per_every_steps_with_six_stages(tmp_path):
    path = tmp_path / "t.jsonl"
    returns, _ = run(path, every=5)
    recs = records(path)
    steps = int(sum(returns))
    assert [r["step"] for r in recs] == list(range(0, steps, 5))
    assert [s["name"] for s in recs[0]["stages"]] == ["Act", "Env step", "Target", "Loss", "Backprop", "Update"]


def test_backprop_reaches_only_the_action_taken(tmp_path):
    path = tmp_path / "t.jsonl"
    run(path, every=1, episodes=1)
    for rec in records(path):
        taken = next(r[1] for g in rec["stages"][0]["groups"] if g["title"] == "Choice"
                     for r in g["rows"] if r[0] == "Action taken")
        a = 0 if taken.startswith("Left") else 1
        g_out = rec["stages"][4]["g_unit"][-1]
        assert g_out[1 - a] == 0.0
        act_in, target_in = rec["stages"][0]["acts"][0], rec["stages"][2]["acts"][0]
        assert act_in != target_in                       # Act draws s, Target draws s'


# ------------------------------------------------------------------------- with a replay buffer

from rl.dqn.replay import ReplayBuffer, train_replay  # noqa: E402

LEARNING_STARTS = 40


def run_replay(trace=None, every=1, episodes=4):
    torch.manual_seed(0)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = ReplayBuffer(500, 4, np.random.default_rng(1_000))
    tracer = make_tracer(net, trace, every) if trace else None
    returns = train_replay(env, net, opt, buf, episodes, 0.99, lambda t: 0.3, np.random.default_rng(0),
                           batch_size=16, learning_starts=LEARNING_STARTS, seed=0, tracer=tracer)
    env.close()
    return returns, [p.detach().clone() for p in net.parameters()]


def test_replay_tracing_does_not_change_training(tmp_path):
    plain_returns, plain_w = run_replay()
    traced_returns, traced_w = run_replay(tmp_path / "t.jsonl", every=1)
    assert traced_returns == plain_returns
    assert all(torch.equal(a, b) for a, b in zip(plain_w, traced_w))


def test_replay_records_start_at_learning_starts_with_a_sample_stage(tmp_path):
    path = tmp_path / "t.jsonl"
    returns, _ = run_replay(path, every=10)
    recs = records(path)
    steps = int(sum(returns))
    # env step t adds the (t+1)th transition, so the first update is at t = LEARNING_STARTS - 1
    assert [r["step"] for r in recs] == [t for t in range(0, steps, 10) if t >= LEARNING_STARTS - 1]
    assert [s["name"] for s in recs[0]["stages"]] == ["Act", "Env step", "Sample", "Target", "Loss", "Backprop", "Update"]


def test_replayed_transition_is_found_and_followed(tmp_path):
    path = tmp_path / "t.jsonl"
    run_replay(path, every=1, episodes=2)
    for rec in records(path):
        st = {s["name"]: s for s in rec["stages"]}
        rows = dict(st["Sample"]["groups"][0]["rows"])
        assert rows["Stored"] != "unknown"
        assert st["Sample"]["acts"][0] == st["Backprop"]["acts"][0]       # Backprop follows the sampled row
        a = 0 if rows["Action"] == "Left" else 1
        assert st["Backprop"]["g_unit"][-1][1 - a] == 0.0                 # only its action gets gradient


# ------------------------------------------------------------------------- with a target network

from rl.dqn.target import TargetNetwork, train_target  # noqa: E402


def run_target(trace=None, every=1, episodes=4, target_every=10):
    torch.manual_seed(0)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    start = [p.detach().clone() for p in net.parameters()]
    target = TargetNetwork(net, every=target_every)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = ReplayBuffer(500, 4, np.random.default_rng(1_000))
    tracer = make_tracer(net, trace, every) if trace else None
    returns = train_target(env, net, target, opt, buf, episodes, 0.99, lambda t: 0.3, np.random.default_rng(0),
                           batch_size=16, learning_starts=LEARNING_STARTS, seed=0, tracer=tracer)
    env.close()
    weights = [p.detach().clone() for p in list(net.parameters()) + list(target.net.parameters())]
    return returns, weights, start


def rows(stage, title):
    return dict(next(g["rows"] for g in stage["groups"] if g["title"] == title))


def test_target_tracing_does_not_change_training(tmp_path):
    plain_returns, plain_w, _ = run_target()
    traced_returns, traced_w, _ = run_target(tmp_path / "t.jsonl", every=1)
    assert traced_returns == plain_returns
    assert all(torch.equal(a, b) for a, b in zip(plain_w, traced_w))     # online and target weights both


def test_target_records_have_the_replay_stages(tmp_path):
    path = tmp_path / "t.jsonl"
    run_target(path, every=10)
    assert [s["name"] for s in records(path)[0]["stages"]] == ["Act", "Env step", "Sample", "Target", "Loss", "Backprop", "Update"]


def test_target_stage_draws_the_frozen_copy(tmp_path):
    # never refreshed: the copy keeps the initial weights while the online network trains
    path = tmp_path / "t.jsonl"
    _, _, start = run_target(path, every=1, episodes=6, target_every=10**9)
    shown = json.loads(path.read_text().splitlines()[0])["shown"]
    first = QNet(4, 2)
    with torch.no_grad():
        for p, w in zip(first.parameters(), start):
            p.copy_(w)
    w0 = [[[float(m[o, i]) for i in shown[k]] for o in shown[k + 1]] for k, m in enumerate(start[0::2])]
    recs = records(path)
    for rec in recs:
        st = {s["name"]: s for s in rec["stages"]}
        assert np.allclose(st["Target"]["w"][1], w0[1], rtol=1e-4)                     # the copy's weights
        s2 = torch.tensor(st["Target"]["acts"][0])
        assert np.allclose(st["Target"]["acts"][-1], first(s2.unsqueeze(0))[0].detach(), rtol=1e-3, atol=1e-5)
    last = {s["name"]: s for s in recs[-1]["stages"]}
    assert not np.allclose(last["Act"]["w"][1], w0[1], rtol=1e-4)                       # the online net moved


def test_label_holds_still_until_a_refresh(tmp_path):
    path = tmp_path / "t.jsonl"
    run_target(path, every=1, episodes=6, target_every=5)
    moved = 0
    for rec in records(path):
        up = {s["name"]: s for s in rec["stages"]}["Update"]
        y, refreshed = rows(up, "Label y"), rows(up, "Target network")["Refreshed after this step"]
        if refreshed == "No":
            assert y["Before the step"] == y["After the step"]
        else:
            moved += y["Before the step"] != y["After the step"]
    assert moved > 0
