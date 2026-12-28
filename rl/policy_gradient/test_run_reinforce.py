"""Tests for the run script: watching training must not change it, and the live view gets one event
per update and a replay every few updates.

Covers rl/policy_gradient/run_reinforce.py: run, playback

    uv run pytest rl/policy_gradient/test_run_reinforce.py
"""

import torch

from rl.dqn.q_net import QNet
from rl.policy_gradient.run_reinforce import playback, run


class FakeLive:
    def __init__(self):
        self.events = []

    def send(self, event):
        self.events.append(event)


def test_watching_changes_nothing():
    plain = run(seed=0, iterations=4, batch=2, lr=1e-2)
    live = FakeLive()
    watched = run(seed=0, iterations=4, batch=2, lr=1e-2, live=live, every=2)
    assert live.events
    assert plain == watched  # every batch's returns, the step count and the greedy returns


def test_live_gets_one_event_per_update_and_a_replay_every_few():
    live = FakeLive()
    out = run(seed=1, iterations=5, batch=2, lr=1e-2, live=live, every=2)
    its = [e for e in live.events if e["type"] == "iteration"]
    assert [e["it"] for e in its] == [1, 2, 3, 4, 5]
    assert [e["rets"] for e in its] == out["returns"]
    assert all(0.5 <= e["sure"] <= 1.0 for e in its)
    replays = [e for e in live.events if e["type"] == "replay"]
    assert [(e["it"], e["episodes"]) for e in replays] == [(0, 0), (2, 4), (4, 8), (5, 10)]  # and the last update


def test_playback_repeats_and_records_one_probability_per_action():
    torch.manual_seed(0)
    net = QNet(4, 2)
    a, b = playback(net, seed=3), playback(net, seed=3)
    assert a == b  # same start, its own generator
    assert len(a["obs"]) == len(a["actions"]) + 1 == len(a["probs"]) + 1
    assert all(0.0 <= p <= 1.0 for p in a["probs"]) and set(a["actions"]) <= {0, 1}


def test_playback_leaves_the_global_random_state_alone():
    torch.manual_seed(0)
    net = QNet(4, 2)
    state = torch.get_rng_state()
    playback(net, seed=0)
    assert torch.equal(state, torch.get_rng_state())
