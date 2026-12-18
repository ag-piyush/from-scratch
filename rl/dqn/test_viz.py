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
