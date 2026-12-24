"""Tests for the run script: watching training must not change it, the numbers reported after each
epoch are what they claim to be, and the playback asks the expert without letting it play.

Covers rl/behaviour_cloning/run.py: clone, playback

    uv run pytest rl/behaviour_cloning/test_run.py
"""

import gymnasium as gym
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import rl.behaviour_cloning.bc as bc
from rl.behaviour_cloning.run import clone, playback


def toy_demos(n, seed):
    """n random observations labelled by a fixed rule: action 1 if obs[2] + 0.5 * obs[3] > 0."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, 4, generator=g)
    actions = (obs[:, 2] + 0.5 * obs[:, 3] > 0).long()
    return bc.Demos(obs, actions, torch.zeros(n, dtype=torch.int64), [0.0])


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def rule_net(w_angle, w_spin):
    """A linear policy that pushes right (action 1) when w_angle * angle + w_spin * angular velocity > 0.
    Both rules below balance for a while and switch action often, so a label off by one step shows."""
    net = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[0.0, 0.0, -w_angle, -w_spin], [0.0, 0.0, w_angle, w_spin]]))
    return net


def test_watching_changes_nothing():
    train, val = toy_demos(40, 1), toy_demos(20, 2)
    plain, plain_losses = clone(train, val, seed=1, epochs=3, batch_size=8)
    calls = []
    watched, watched_losses = clone(train, val, seed=1, epochs=3, batch_size=8, on_epoch=lambda *a: calls.append(a))
    assert calls
    assert plain_losses == watched_losses
    assert same_weights(plain, watched)


def test_on_epoch_reports_once_per_epoch_after_its_last_update():
    train, val = toy_demos(20, 1), toy_demos(10, 2)  # 20 rows in batches of 8: 8, 8, 4
    calls = []
    net, losses = clone(train, val, seed=0, epochs=3, batch_size=8, on_epoch=lambda *a: calls.append(a))
    assert [c[0] for c in calls] == [1, 2, 3] and len(losses) == 3
    _, loss, train_acc, val_acc = calls[-1]
    with torch.no_grad():
        assert loss == F.cross_entropy(net(train.obs), train.actions).item()
    assert train_acc == pytest.approx(bc.accuracy(net, train.obs, train.actions), abs=1e-6)
    assert val_acc == pytest.approx(bc.accuracy(net, val.obs, val.actions), abs=1e-6)


def test_playback_plays_the_copy_and_only_asks_the_expert():
    copy, teacher = rule_net(1.0, 0.5), rule_net(1.0, 1.0)
    p = playback(copy, teacher, seed=5)
    env = gym.make("CartPole-v1")
    d = bc.rollout(env, bc.greedy(copy), 1, seed=5)  # the same episode, with nobody asked
    env.close()
    assert len(p["obs"]) == len(p["actions"]) + 1 == len(p["expert"]) + 1
    assert p["actions"] == d.actions.tolist()
    torch.testing.assert_close(torch.tensor(p["obs"][:-1]), d.obs, atol=1e-4, rtol=0)
    ask = bc.greedy(teacher)
    assert p["expert"] == [ask(o.numpy()) for o in d.obs]
    assert p["expert"] != p["actions"]  # these two nets do disagree somewhere, so the check means something


def test_playback_of_the_expert_never_disagrees_with_itself():
    teacher = rule_net(1.0, 0.5)
    p = playback(teacher, teacher, seed=5)
    assert p["expert"] == p["actions"]
