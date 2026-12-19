"""Tests for the target network: a frozen copy of the Q-network that computes the TD target, so
the labels the online network regresses toward hold still between refreshes.

Covers:
    dqn.py      dqn_loss(..., target_net=None)
    target.py   TargetNetwork, train_target

    uv run pytest rl/dqn/test_target.py

The contract
------------
    dqn_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma, target_net=None)
        As before, except the target y = r + gamma * max_a' Q(s', a') is computed with target_net
        when one is given (q_net otherwise, so every earlier caller is unchanged). Q(s, a) always
        comes from q_net, and no gradient reaches target_net.

    TargetNetwork(q_net, every)
        .net        an independent copy of q_net (same weights, separate tensors) whose parameters
                    have requires_grad=False
        .sync(q_net)    copy q_net's current weights into .net
        .step(q_net)    call once after every optimizer step; on every `every`-th call, sync
        .updates        how many times step has been called

    train_target(env, q_net, target, optimizer, buffer, n_episodes, gamma, epsilon_fn, rng,
                 batch_size, learning_starts, seed=None) -> list[float]
        train_replay's loop (add every transition with `terminated`; once len(buffer) >=
        learning_starts, one update per env step on buffer.sample(batch_size)), with two changes:
            1. the loss is dqn_loss(q_net, *batch, gamma, target_net=target.net)
            2. right after optimizer.step(): target.step(q_net)
        target is passed in, so its update count carries across calls the way the buffer does.

Import the helpers into target.py by name, exactly like this, so the tests can watch the calls:
    from rl.dqn.dqn import dqn_loss, epsilon_greedy

The toy example from test_dqn_core.py, with a target network
--------------------------------------------------------------
Online net: Q(s, L) = s + 2, Q(s, R) = -s + 2. Target net: the same, except b_L = 3, so
Q_target(s, L) = s + 3. Transition (0, R, 1, +1), gamma = 0.9:
    y = 1 + 0.9 * max(Q_target(+1, L), Q_target(+1, R)) = 1 + 0.9 * max(4, 1) = 4.6
    Q(0, R) = 2 (from the online net), loss = 0.5 * (4.6 - 2)^2 = 3.38
"""

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

import rl.dqn.dqn as dq
import rl.dqn.target as tg
from rl.dqn.q_net import QNet
from rl.dqn.replay import ReplayBuffer
from rl.dqn.train import linear_epsilon

GAMMA = 0.9
L, R = 0, 1


def toy_net(b_left=2.0):
    net = nn.Linear(1, 2)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        net.bias.copy_(torch.tensor([b_left, 2.0]))
    return net


def toy_batch():
    return (torch.tensor([[0.0]]), torch.tensor([R]), torch.tensor([1.0]),
            torch.tensor([[1.0]]), torch.tensor([False]))


# ----------------------------------------------------------------------------- dqn_loss with a target net


def test_loss_without_target_net_is_unchanged():
    assert dq.dqn_loss(toy_net(), *toy_batch(), GAMMA).item() == pytest.approx(0.5 * 1.7**2)


def test_loss_takes_its_target_from_the_target_net():
    loss = dq.dqn_loss(toy_net(), *toy_batch(), GAMMA, target_net=toy_net(b_left=3.0))
    assert loss.item() == pytest.approx(0.5 * 2.6**2)


def test_no_gradient_reaches_the_target_net():
    net, tgt = toy_net(), toy_net(b_left=3.0)
    dq.dqn_loss(net, *toy_batch(), GAMMA, target_net=tgt).backward()
    for p in tgt.parameters():
        assert p.grad is None or torch.all(p.grad == 0)
    assert torch.allclose(net.weight.grad, torch.zeros(2, 1), atol=1e-6)
    assert torch.allclose(net.bias.grad, torch.tensor([0.0, -2.6]), atol=1e-6)


# ----------------------------------------------------------------------------- TargetNetwork


def test_target_starts_as_an_independent_frozen_copy():
    torch.manual_seed(0)
    net = QNet(4, 2)
    target = tg.TargetNetwork(net, every=10)
    x = torch.randn(5, 4)
    assert torch.equal(target.net(x), net(x))
    assert all(not p.requires_grad for p in target.net.parameters())
    assert all(p.data_ptr() != q.data_ptr() for p, q in zip(target.net.parameters(), net.parameters()))
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    assert not torch.equal(target.net(x), net(x))              # moving the online net leaves the copy


def test_sync_copies_now():
    torch.manual_seed(0)
    net = QNet(4, 2)
    target = tg.TargetNetwork(net, every=10)
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(2.0)
    target.sync(net)
    x = torch.randn(5, 4)
    assert torch.equal(target.net(x), net(x))
    with torch.no_grad():
        for p in target.net.parameters():
            p.zero_()
    assert not torch.equal(target.net(x), net(x))              # still separate tensors after a sync


def test_step_syncs_every_nth_call():
    torch.manual_seed(0)
    net = QNet(4, 2)
    target = tg.TargetNetwork(net, every=3)
    x = torch.randn(5, 4)
    synced = []
    for _ in range(7):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.1)
        moved = [p.detach().clone() for p in net.parameters()]
        target.step(net)
        assert all(torch.equal(m, p) for m, p in zip(moved, net.parameters()))   # the online net is never touched
        synced.append(torch.equal(target.net(x), net(x)))
    assert synced == [False, False, True, False, False, True, False]
    assert target.updates == 7


# ----------------------------------------------------------------------------- train_target, scripted env


class ScriptedEnv:
    """1-d observations 0, 1, 2, ... within an episode, reward 1 per step.
    Episode 1 ends by TERMINATION after 3 steps, episode 2 by TRUNCATION after 2 steps."""

    lengths = [(3, "terminated"), (2, "truncated")]

    def __init__(self):
        self.resets, self.episode, self.t = [], -1, 0

    def reset(self, seed=None, options=None):
        self.resets.append(seed)
        self.episode += 1
        self.t = 0
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        assert action in (0, 1) and type(action) is int
        self.t += 1
        n, how = self.lengths[self.episode % 2]
        assert self.t <= n, "stepped past the end of the episode: stop on terminated OR truncated"
        end = self.t == n
        return np.array([float(self.t)], dtype=np.float32), 1.0, end and how == "terminated", end and how == "truncated", {}


class SpyBuffer(ReplayBuffer):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.flags = []

    def add(self, obs, action, reward, next_obs, terminated):
        self.flags.append(bool(terminated))
        return super().add(obs, action, reward, next_obs, terminated)


class CountingSGD(torch.optim.SGD):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.steps = 0

    def step(self, *a, **k):
        self.steps += 1
        return super().step(*a, **k)


@pytest.fixture
def run_scripted(monkeypatch):
    calls = []
    real_loss = tg.dqn_loss

    def spy_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma, target_net=None):
        calls.append(dict(batch=obs.shape[0], gamma=gamma, target_net=target_net))
        return real_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma, target_net=target_net)

    monkeypatch.setattr(tg, "dqn_loss", spy_loss)
    torch.manual_seed(0)
    env, net = ScriptedEnv(), nn.Linear(1, 2)
    target = tg.TargetNetwork(net, every=2)
    opt = CountingSGD(net.parameters(), lr=0.01)
    buf = SpyBuffer(100, 1, np.random.default_rng(0))
    returns = tg.train_target(env, net, target, opt, buf, 2, GAMMA, lambda t: 0.5,
                              np.random.default_rng(0), batch_size=2, learning_starts=3, seed=123)
    return dict(returns=returns, calls=calls, env=env, opt=opt, buf=buf, target=target, net=net)


def test_returns_seeding_and_buffer(run_scripted):
    assert run_scripted["returns"] == [3.0, 2.0]
    assert run_scripted["env"].resets == [123, None]
    assert len(run_scripted["buf"]) == 5
    assert run_scripted["buf"].flags == [False, False, True, False, False]   # truncated is not terminated


def test_every_update_uses_the_target_net(run_scripted):
    # learning_starts=3: updates when the buffer holds 3, 4, 5 transitions
    assert run_scripted["opt"].steps == 3
    assert [c["batch"] for c in run_scripted["calls"]] == [2, 2, 2]
    assert all(c["target_net"] is run_scripted["target"].net for c in run_scripted["calls"])
    assert all(c["gamma"] == GAMMA for c in run_scripted["calls"])


def test_target_steps_once_per_update(run_scripted):
    assert run_scripted["target"].updates == 3


def test_target_lags_the_online_net(run_scripted):
    # every=2: synced after update 2, then update 3 moved the online net again
    x = torch.tensor([[0.0], [1.0], [2.0]])
    assert not torch.equal(run_scripted["target"].net(x), run_scripted["net"](x))


def test_target_count_carries_across_calls():
    torch.manual_seed(0)
    env, net = ScriptedEnv(), nn.Linear(1, 2)
    target = tg.TargetNetwork(net, every=100)
    opt = CountingSGD(net.parameters(), lr=0.01)
    buf = ReplayBuffer(100, 1, np.random.default_rng(0))
    tg.train_target(env, net, target, opt, buf, 1, GAMMA, lambda t: 0.5, np.random.default_rng(0), 2, 1, seed=1)
    tg.train_target(env, net, target, opt, buf, 1, GAMMA, lambda t: 0.5, np.random.default_rng(0), 2, 1)
    assert target.updates == 5 and opt.steps == 5


# ----------------------------------------------------------------------------- real CartPole


def run_cartpole(seed, every, n_episodes=4):
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    start = [p.detach().clone() for p in net.parameters()]
    target = tg.TargetNetwork(net, every=every)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = ReplayBuffer(1000, 4, np.random.default_rng(seed))
    returns = tg.train_target(env, net, target, opt, buf, n_episodes, 0.99,
                              lambda t: linear_epsilon(t, 1.0, 0.05, 1000),
                              np.random.default_rng(seed), batch_size=16, learning_starts=32, seed=seed)
    env.close()
    return returns, start, net, target


def test_cartpole_smoke():
    returns, start, net, target = run_cartpole(0, every=50)
    assert len(returns) == 4 and all(1.0 <= r <= 500.0 for r in returns)
    assert any(not torch.equal(s, p) for s, p in zip(start, net.parameters()))


def test_cartpole_target_never_refreshed_keeps_the_initial_weights():
    returns, start, net, target = run_cartpole(1, every=10**9)
    assert all(torch.equal(s, p) for s, p in zip(start, target.net.parameters()))


def test_cartpole_refresh_every_update_tracks_the_online_net():
    returns, start, net, target = run_cartpole(2, every=1)
    assert all(torch.equal(p, q) for p, q in zip(target.net.parameters(), net.parameters()))


def test_cartpole_same_seed_same_returns():
    assert run_cartpole(3, every=50)[0] == run_cartpole(3, every=50)[0]
