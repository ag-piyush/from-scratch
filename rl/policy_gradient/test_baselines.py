"""Tests for reward-to-go and baselines: weighting each step by the reward still to come, subtracting
a baseline from every weight (the batch's mean, or a learned value of the state), and measuring how
much the policy gradient varies from one batch to the next.

Covers rl/policy_gradient/reinforce.py: reward_to_go_weights, and the baseline argument of
train_reinforce; rl/policy_gradient/baselines.py: batch_mean, ValueBaseline, gradient_spread

    uv run pytest rl/policy_gradient/test_baselines.py -k reward_to_go
    uv run pytest rl/policy_gradient/test_baselines.py -k train_with_baseline
    uv run pytest rl/policy_gradient/test_baselines.py -k batch_mean
    uv run pytest rl/policy_gradient/test_baselines.py -k value_baseline
    uv run pytest rl/policy_gradient/test_baselines.py -k spread

The contract
------------
    reward_to_go_weights(episode) -> tensor            (in reinforce.py, beside return_weights)
        One weight per step, (T,) float32: the reward from that step to the end of the episode,
        G_t = r_t + r_(t+1) + ... + r_(T-1). The first step's weight is the episode's return and the
        last step's is its own reward. A new tensor; the episode's rewards are left as they were.

    train_reinforce(..., baseline=None)                (a new last argument)
        With baseline=None, exactly as before. Otherwise, once per iteration, after the batch is
        played and before the update, it calls baseline(obs, weights), with obs the (N, obs_dim)
        observations of every step of the batch and weights the (N,) weights weight_fn gave them
        (in the same order), and gets back (N,) values. The update uses weights - values in their
        place. The baseline may keep state and learn from what it's shown (ValueBaseline does).

    batch_mean(obs, targets) -> tensor                 (in baselines.py, like the two below)
        A baseline: (N,) float32, every entry the mean of targets. Ignores obs. Leaves targets as
        they were.

    ValueBaseline(net, optimizer, fit_steps)
        A learned baseline, b(s) = V(s). `net` maps (N, obs_dim) observations to (N, 1) values;
        `optimizer` updates net's parameters.
        .predict(obs) -> (N,) float32
            The net's values for obs, with nothing recorded for autograd. Changes nothing.
        .fit(obs, targets)
            Takes exactly fit_steps optimizer steps, each on the whole of obs: zero the gradients,
            the loss is the mean over rows of (V(obs) - target)^2, backward, step. targets are
            treated as constants: no gradient flows into them, even if they carry one.
        .__call__(obs, targets) -> (N,) float32
            What train_reinforce calls: predicts obs with the net as it is, THEN fits on (obs,
            targets), and returns the values it predicted before fitting.

    gradient_spread(net, batches, weight_fn, baseline=None) -> (mean, spread)
        How much the policy gradient varies from batch to batch. `batches` is a list of batches,
        each a list of Episodes. For every batch, builds its rows the way train_reinforce does
        (weight_fn per episode, minus baseline(obs, weights) if a baseline is given, called once
        per batch) and takes the gradient of pg_loss with respect to all of net's parameters,
        flattened into one (P,) vector in net.parameters() order. Returns the mean of those
        vectors, (P,), and the spread: the mean over batches of the squared distance from that
        mean, sum_j (g_j - mean_j)^2, as a Python float. Leaves net's parameters and their .grad
        exactly as they were. Raises ValueError if batches is empty.
"""

import copy

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl.dqn.q_net import QNet
import rl.policy_gradient.reinforce as pg
import rl.policy_gradient.baselines as bl


# ---------------------------------------------------------------- helpers

class ScriptedEnv:
    """Episode k lasts lengths[k] steps and then terminates. The observation is [episode, step,
    10 * episode + step, 0.25], written into one array that's overwritten in place. The reward for
    the step taken at step t is 0.5 + t."""

    def __init__(self, lengths):
        self.lengths = lengths
        self.buf = np.zeros(4, dtype=np.float32)
        self.ep, self.t = -1, 0

    def _write(self):
        self.buf[:] = [self.ep, self.t, 10 * self.ep + self.t, 0.25]

    def reset(self, seed=None, options=None):
        self.ep, self.t = self.ep + 1, 0
        if self.ep >= len(self.lengths):
            raise RuntimeError("reset() called for more episodes than were scripted")
        self._write()
        return self.buf, {}

    def step(self, action):
        reward = 0.5 + self.t
        self.t += 1
        self._write()
        return self.buf, reward, self.t == self.lengths[self.ep], False, {}


class Logits(nn.Module):
    """One parameter, the logits, shared by every row whatever the input."""

    def __init__(self, z):
        super().__init__()
        self.z = nn.Parameter(torch.tensor(z, dtype=torch.float32))

    def forward(self, x):
        return self.z.expand(x.shape[0], -1)


def episode(actions, rewards, obs=None):
    T = len(actions)
    if obs is None:
        obs = torch.arange(4 * T, dtype=torch.float32).reshape(T, 4)
    return pg.Episode(obs=torch.as_tensor(obs, dtype=torch.float32),
                      actions=torch.tensor(actions, dtype=torch.int64),
                      rewards=torch.tensor(rewards, dtype=torch.float32))


def flat_grad(net, loss):
    g = torch.autograd.grad(loss, list(net.parameters()))
    return torch.cat([x.reshape(-1) for x in g])


def linear_value_net(seed=0):
    torch.manual_seed(seed)
    return nn.Linear(4, 1)


# ---------------------------------------------------------------- reward_to_go_weights

def test_reward_to_go_counts_the_reward_still_to_come():
    w = pg.reward_to_go_weights(episode([0, 1, 0, 1], [0.5, 1.5, 2.5, 3.5]))
    assert w.tolist() == [8.0, 7.5, 6.0, 3.5]


def test_reward_to_go_with_rewards_of_both_signs():
    w = pg.reward_to_go_weights(episode([0, 0, 0], [1.0, -2.0, 3.0]))
    assert w.tolist() == [2.0, 1.0, 3.0]


def test_reward_to_go_shape_and_dtype():
    w = pg.reward_to_go_weights(episode([1] * 5, [1.0] * 5))
    assert w.shape == (5,) and w.dtype == torch.float32
    assert w.tolist() == [5.0, 4.0, 3.0, 2.0, 1.0]  # CartPole: T - t


def test_reward_to_go_of_a_single_step_is_its_reward():
    assert pg.reward_to_go_weights(episode([0], [7.0])).tolist() == [7.0]


def test_reward_to_go_starts_at_the_return_and_ends_at_the_last_reward():
    torch.manual_seed(0)
    rewards = torch.randn(9).tolist()
    e = episode([0] * 9, rewards)
    w = pg.reward_to_go_weights(e)
    assert w[0].item() == pytest.approx(pg.return_weights(e)[0].item(), abs=1e-5)
    assert w[-1].item() == pytest.approx(rewards[-1])


def test_reward_to_go_leaves_the_rewards_alone():
    e = episode([0, 1, 0], [1.0, 2.0, 3.0])
    w = pg.reward_to_go_weights(e)
    assert e.rewards.tolist() == [1.0, 2.0, 3.0]
    w += 100.0  # a new tensor, not a view onto the rewards
    assert e.rewards.tolist() == [1.0, 2.0, 3.0]


# ---------------------------------------------------------------- train_reinforce with a baseline

class RecordingBaseline:
    def __init__(self, values=None):
        self.calls = []
        self.values = values

    def __call__(self, obs, targets):
        self.calls.append((obs.detach().clone(), targets.detach().clone()))
        return torch.zeros_like(targets) if self.values is None else self.values


def test_train_with_baseline_none_is_unchanged():
    torch.manual_seed(0)
    a = QNet(4, 2)
    b = copy.deepcopy(a)
    ha = pg.train_reinforce(gym.make("CartPole-v1"), a, torch.optim.Adam(a.parameters(), lr=1e-2), 3, 2, seed=5)
    hb = pg.train_reinforce(gym.make("CartPole-v1"), b, torch.optim.Adam(b.parameters(), lr=1e-2), 3, 2, seed=5,
                            baseline=None)
    assert ha == hb
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_train_with_baseline_calls_it_once_per_iteration_with_the_batch_rows():
    env = ScriptedEnv([2, 3, 1, 2])
    base = RecordingBaseline()
    net = Logits([0.0, 0.0])
    pg.train_reinforce(env, net, torch.optim.SGD(net.parameters(), lr=0.0), 2, 2, seed=0,
                       weight_fn=pg.reward_to_go_weights, baseline=base)
    assert len(base.calls) == 2
    (obs0, t0), (obs1, t1) = base.calls
    # iteration 0 played episodes 0 (2 steps) and 1 (3 steps); iteration 1 played 2 (1 step) and 3 (2 steps)
    assert obs0[:, 0].tolist() == [0, 0, 1, 1, 1] and obs0[:, 1].tolist() == [0, 1, 0, 1, 2]
    assert obs1[:, 0].tolist() == [2, 3, 3] and obs1[:, 1].tolist() == [0, 0, 1]
    assert obs0.shape == (5, 4)
    # the targets are weight_fn's weights, before anything is subtracted: rewards 0.5 + t, still to come
    assert t0.tolist() == [2.0, 1.5, 4.5, 4.0, 2.5]
    assert t1.tolist() == [0.5, 2.0, 1.5]


def test_train_with_baseline_subtracts_its_values_from_the_weights():
    # one iteration, plain SGD: the update must be minus lr times the gradient of
    # pg_loss(logits, actions, weights - values) at the weights that played the batch
    torch.manual_seed(0)
    values = torch.tensor([0.25, -1.0, 3.0, 0.5, 2.0])
    net = Logits([0.3, -0.2])
    before = copy.deepcopy(net)
    env = ScriptedEnv([2, 3])
    episodes = []
    pg.train_reinforce(env, net, torch.optim.SGD(net.parameters(), lr=0.1), 1, 2, seed=0,
                       weight_fn=pg.reward_to_go_weights, baseline=RecordingBaseline(values),
                       on_iteration=lambda i, eps, loss: episodes.extend(eps))
    obs = torch.cat([e.obs for e in episodes])
    actions = torch.cat([e.actions for e in episodes])
    weights = torch.cat([pg.reward_to_go_weights(e) for e in episodes]) - values
    g = flat_grad(before, pg.pg_loss(before(obs), actions, weights))
    assert torch.allclose(net.z.detach(), before.z.detach() - 0.1 * g, atol=1e-6)


def test_train_with_baseline_mean_makes_no_update_when_every_return_is_the_same():
    # the opening question of this part: a batch whose episodes all score the same teaches nothing,
    # so with the batch's mean as the baseline the update is exactly zero instead of noise
    env = ScriptedEnv([3, 3, 3, 3])
    net = Logits([0.4, -0.1])
    before = net.z.detach().clone()
    pg.train_reinforce(env, net, torch.optim.SGD(net.parameters(), lr=1.0), 2, 2, seed=0,
                       weight_fn=pg.return_weights, baseline=bl.batch_mean)
    assert torch.equal(net.z.detach(), before)


def test_train_with_baseline_a_learned_v_keeps_fitting_during_training():
    torch.manual_seed(0)
    net = QNet(4, 2)
    vnet = QNet(4, 1)
    vbefore = copy.deepcopy(vnet)
    base = bl.ValueBaseline(vnet, torch.optim.Adam(vnet.parameters(), lr=1e-2), fit_steps=2)
    pg.train_reinforce(gym.make("CartPole-v1"), net, torch.optim.Adam(net.parameters(), lr=1e-2), 2, 2, seed=3,
                       weight_fn=pg.reward_to_go_weights, baseline=base)
    assert any(not torch.equal(p, q) for p, q in zip(vnet.parameters(), vbefore.parameters()))


# ---------------------------------------------------------------- batch_mean

def test_batch_mean_is_the_mean_of_the_targets_in_every_row():
    targets = torch.tensor([1.0, 2.0, 6.0, 7.0])
    b = bl.batch_mean(torch.zeros(4, 4), targets)
    assert b.shape == (4,) and b.dtype == torch.float32
    assert b.tolist() == [4.0, 4.0, 4.0, 4.0]


def test_batch_mean_ignores_the_observations():
    targets = torch.tensor([10.0, 2.0, 3.0])
    a = bl.batch_mean(torch.zeros(3, 4), targets)
    b = bl.batch_mean(torch.randn(3, 4) * 50, targets)
    assert torch.equal(a, b)


def test_batch_mean_leaves_the_targets_alone():
    targets = torch.tensor([10.0, 2.0, 3.0])
    bl.batch_mean(torch.zeros(3, 4), targets)
    assert targets.tolist() == [10.0, 2.0, 3.0]


def test_batch_mean_centres_the_weights():
    targets = torch.tensor([10.0, 2.0, 3.0, 25.0, 0.0])
    centred = targets - bl.batch_mean(torch.zeros(5, 4), targets)
    assert centred.sum().item() == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------- ValueBaseline

def test_value_baseline_predict_is_the_nets_column():
    net = linear_value_net()
    vb = bl.ValueBaseline(net, torch.optim.SGD(net.parameters(), lr=0.1), fit_steps=1)
    obs = torch.randn(6, 4)
    v = vb.predict(obs)
    assert v.shape == (6,) and v.dtype == torch.float32
    assert torch.allclose(v, net(obs)[:, 0].detach())
    assert not v.requires_grad


def test_value_baseline_predict_changes_nothing():
    net = linear_value_net()
    before = copy.deepcopy(net)
    vb = bl.ValueBaseline(net, torch.optim.SGD(net.parameters(), lr=0.1), fit_steps=3)
    vb.predict(torch.randn(5, 4))
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before.parameters()))
    assert all(p.grad is None for p in net.parameters())


def test_value_baseline_fit_takes_one_mse_step():
    net = linear_value_net()
    ref = copy.deepcopy(net)
    obs, targets = torch.randn(7, 4), torch.randn(7) * 10
    bl.ValueBaseline(net, torch.optim.SGD(net.parameters(), lr=0.01), fit_steps=1).fit(obs, targets)
    loss = ((ref(obs)[:, 0] - targets) ** 2).mean()
    grads = torch.autograd.grad(loss, list(ref.parameters()))
    for p, q, g in zip(net.parameters(), ref.parameters(), grads):
        assert torch.allclose(p.detach(), q.detach() - 0.01 * g, atol=1e-6)


def test_value_baseline_fit_takes_exactly_fit_steps_fresh_steps():
    net = linear_value_net()
    ref = copy.deepcopy(net)
    obs, targets = torch.randn(7, 4), torch.randn(7) * 10
    for p in net.parameters():
        p.grad = torch.full_like(p, 50.0)  # left over from somewhere else: must not leak into a step
    bl.ValueBaseline(net, torch.optim.SGD(net.parameters(), lr=0.01), fit_steps=3).fit(obs, targets)
    opt = torch.optim.SGD(ref.parameters(), lr=0.01)
    for _ in range(3):
        opt.zero_grad()
        ((ref(obs)[:, 0] - targets) ** 2).mean().backward()
        opt.step()
    for p, q in zip(net.parameters(), ref.parameters()):
        assert torch.allclose(p.detach(), q.detach(), atol=1e-6)


def test_value_baseline_fit_sends_no_gradient_into_the_targets():
    net = linear_value_net()
    source = torch.randn(5, requires_grad=True)
    targets = source * 3.0
    bl.ValueBaseline(net, torch.optim.SGD(net.parameters(), lr=0.01), fit_steps=2).fit(torch.randn(5, 4), targets)
    assert source.grad is None


def test_value_baseline_call_returns_the_values_from_before_fitting():
    net = linear_value_net()
    obs, targets = torch.randn(8, 4), torch.randn(8) * 10 + 20
    expected = net(obs)[:, 0].detach().clone()
    vb = bl.ValueBaseline(net, torch.optim.SGD(net.parameters(), lr=0.01), fit_steps=2)
    values = vb(obs, targets)
    assert torch.allclose(values, expected)
    assert not torch.allclose(net(obs)[:, 0].detach(), expected)  # and then it did fit


def test_value_baseline_learns_a_simple_value():
    torch.manual_seed(1)
    net = QNet(4, 1)
    obs = torch.randn(256, 4)
    targets = 3.0 * obs[:, 0] + 1.0
    vb = bl.ValueBaseline(net, torch.optim.Adam(net.parameters(), lr=1e-2), fit_steps=300)
    before = ((vb.predict(obs) - targets) ** 2).mean().item()
    vb.fit(obs, targets)
    after = ((vb.predict(obs) - targets) ** 2).mean().item()
    assert after < 0.05 * before


# ---------------------------------------------------------------- gradient_spread

def test_spread_by_hand():
    # block 1's tiny example, split into two batches of one row each.
    # Batch A pushed left and scored 10: gradient -10 * ((1, 0) - (0.5, 0.5)) = (-5, 5).
    # Batch B pushed right and scored 2:  gradient  -2 * ((0, 1) - (0.5, 0.5)) = (1, -1).
    # Mean (-2, 2); each is 3 * sqrt(2) away from it, so the spread is 18.
    net = Logits([0.0, 0.0])
    batches = [[episode([0], [10.0])], [episode([1], [2.0])]]
    mean, spread = bl.gradient_spread(net, batches, pg.return_weights)
    assert mean.shape == (2,)
    assert mean.tolist() == pytest.approx([-2.0, 2.0])
    assert spread == pytest.approx(18.0)
    assert isinstance(spread, float)


def test_spread_with_a_mean_baseline_on_one_row_batches_is_zero():
    net = Logits([0.0, 0.0])
    batches = [[episode([0], [10.0])], [episode([1], [2.0])]]
    mean, spread = bl.gradient_spread(net, batches, pg.return_weights, baseline=bl.batch_mean)
    assert mean.tolist() == pytest.approx([0.0, 0.0]) and spread == pytest.approx(0.0)


def test_spread_matches_gradients_taken_by_hand_on_a_real_network():
    torch.manual_seed(0)
    net = QNet(4, 2)
    batches = []
    for b in range(3):
        g = torch.Generator().manual_seed(b)
        batches.append([episode(torch.randint(0, 2, (n,), generator=g).tolist(), torch.rand(n, generator=g).tolist(),
                                obs=torch.randn(n, 4, generator=g)) for n in (3, 5)])
    values = torch.tensor(0.4)
    base = lambda obs, targets: obs[:, 0] * values  # a state-dependent baseline
    mean, spread = bl.gradient_spread(net, batches, pg.reward_to_go_weights, baseline=base)
    grads = []
    for eps in batches:
        obs = torch.cat([e.obs for e in eps])
        actions = torch.cat([e.actions for e in eps])
        w = torch.cat([pg.reward_to_go_weights(e) for e in eps]) - obs[:, 0] * values
        grads.append(flat_grad(net, pg.pg_loss(net(obs), actions, w)))
    G = torch.stack(grads)
    n_params = sum(p.numel() for p in net.parameters())
    assert mean.shape == (n_params,)
    assert torch.allclose(mean, G.mean(0), atol=1e-6)  # flattened in net.parameters() order
    assert spread == pytest.approx(((G - G.mean(0)) ** 2).sum(1).mean().item(), rel=1e-5)


def test_spread_calls_the_baseline_once_per_batch():
    net = Logits([0.0, 0.0])
    base = RecordingBaseline()
    batches = [[episode([0, 1], [1.0, 1.0]), episode([1], [1.0])], [episode([0, 0, 1], [1.0, 1.0, 1.0])]]
    bl.gradient_spread(net, batches, pg.reward_to_go_weights, baseline=base)
    assert [obs.shape[0] for obs, _ in base.calls] == [3, 3]
    assert base.calls[0][1].tolist() == [2.0, 1.0, 1.0]  # weight_fn's weights, rows in batch order


def test_spread_leaves_the_network_and_its_grads_alone():
    torch.manual_seed(0)
    net = QNet(4, 2)
    before = copy.deepcopy(net)
    for p in net.parameters():
        p.grad = torch.full_like(p, 7.0)
    batches = [[episode([0, 1, 1], [1.0, 1.0, 1.0], obs=torch.randn(3, 4))] for _ in range(2)]
    bl.gradient_spread(net, batches, pg.return_weights)
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before.parameters()))
    assert all(torch.equal(p.grad, torch.full_like(p, 7.0)) for p in net.parameters())


def test_spread_of_a_single_batch_is_zero():
    net = Logits([0.0, 0.0])
    mean, spread = bl.gradient_spread(net, [[episode([0], [10.0])]], pg.return_weights)
    assert mean.tolist() == pytest.approx([-5.0, 5.0]) and spread == 0.0


def test_spread_needs_a_batch():
    with pytest.raises(ValueError):
        bl.gradient_spread(Logits([0.0, 0.0]), [], pg.return_weights)
