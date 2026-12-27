"""Tests for the three heads a copy can have (mean, choice, plan) and the four ways to play them.

Covers rl/behaviour_cloning/heads.py:
    as_is, plan_targets, plan_steers, train, mean_policy, argmax_policy, sample_policy, plan_policy

    uv run pytest rl/behaviour_cloning/test_heads.py -k plan_targets   # plan_targets, plan_steers
    uv run pytest rl/behaviour_cloning/test_heads.py -k train          # train
    uv run pytest rl/behaviour_cloning/test_heads.py -k policy         # the four ways to play

The contract
------------
Demos.actions here hold steering values: -1 (left), 0 (straight), +1 (right). STEERS = (-1, 0, 1)
maps an output index to a steering value. A view takes a float32 tensor of observations (..., 2)
and returns what the network sees; as_is returns it unchanged.

    plan_targets(demos, k=PLAN) -> int64 tensor (N,)
        For row i: the steering at rows i, i + 1, ..., i + k - 1, where a row past the end of row i's
        episode counts as straight. Steering s is the digit s + 1, and row i's digit comes first, so
        the index is sum over j of (s_{i+j} + 1) * 3 ** (k - 1 - j).

    plan_steers(index, k=PLAN) -> list of k ints
        The steering values index codes, row i's first. plan_steers(plan_targets(...)[i]) gives back
        the k steering values that went in.

    train(head, demos, view, seed, epochs, batch_size, lr) -> (net, losses)
        head is "mean", "choice" or "plan"; anything else raises ValueError. A fresh QNet(obs_dim,
        n_out) built right after torch.manual_seed(seed), trained with Adam(lr) for epochs passes
        over view(demos.obs), batches reshuffled from seed:
            mean    n_out = 1, mean squared error against the steering as a float
            choice  n_out = 3, cross-entropy against the steering's index in STEERS
            plan    n_out = 3 ** PLAN, cross-entropy against plan_targets(demos)
        Returns the network in eval mode and each epoch's mean loss per sample. The same arguments
        give the same network.

    Each policy takes one observation (a float32 numpy array of shape (2,)), passes it through the
    view as a batch of one, and returns a steering value:
    mean_policy(net, view)           the single output clipped to [-1, 1], as a Python float
    argmax_policy(net, view)         STEERS at the index of the largest output, as a Python int
    sample_policy(net, view, rng)    STEERS at an index drawn with rng.choice from the softmax of
                                     the outputs, a fresh draw on every call
    plan_policy(net, view, rng, k)   draws an index from the softmax with rng at every step that's a
                                     multiple of k (the step is round(obs[1] * fork.STEPS)), and on
                                     the first call whatever the step; returns entry step % k of
                                     plan_steers(drawn index, k). The plan being followed is
                                     kept as act.plan: None before the first call.
"""

import itertools
import math

import numpy as np
import pytest
import torch
from torch import nn

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.fork as fk
import rl.behaviour_cloning.heads as hd


def demos(obs, actions, episode):
    episode = list(episode)
    return bc.Demos(obs=torch.tensor(np.asarray(obs), dtype=torch.float32),
                    actions=torch.tensor(actions, dtype=torch.int64),
                    episode=torch.tensor(episode, dtype=torch.int64),
                    returns=[1.0] * (max(episode) + 1 if episode else 0))


def obs(x, step):
    return np.array([x, step / fk.STEPS], dtype=np.float32)


class Fixed(nn.Module):
    """Outputs the same row for every input."""

    def __init__(self, row):
        super().__init__()
        self.row = torch.tensor(row, dtype=torch.float32)

    def forward(self, o):
        return self.row.expand(o.shape[0], -1)


# ---------------------------------------------------------------- plan_targets, plan_steers

def test_plan_targets_codes_the_next_steps_and_pads_with_straight():
    d = demos(np.zeros((7, 2)), [-1, 0, 1, 1, -1, 1, 1], [0, 0, 0, 0, 0, 1, 1])
    # digits (s + 1): episode 0 is 0 1 2 2 0, episode 1 is 2 2; past the end counts as straight, 1
    assert hd.plan_targets(d, k=2).tolist() == [0 * 3 + 1, 1 * 3 + 2, 2 * 3 + 2, 2 * 3 + 0, 0 * 3 + 1,
                                                2 * 3 + 2, 2 * 3 + 1]
    assert hd.plan_targets(d, k=1).tolist() == [0, 1, 2, 2, 0, 2, 2]
    want_row0 = 0 * 27 + 1 * 9 + 2 * 3 + 2
    want_row6 = 2 * 27 + 1 * 9 + 1 * 3 + 1
    t4 = hd.plan_targets(d, k=4)
    assert t4[0].item() == want_row0 and t4[6].item() == want_row6
    assert t4.dtype == torch.int64 and t4.shape == (7,)
    assert hd.plan_targets(d).tolist() == t4.tolist()  # k defaults to PLAN = 4


def test_plan_targets_handles_k_longer_than_the_recording():
    d = demos(np.zeros((2, 2)), [1, -1], [0, 0])
    assert hd.plan_targets(d, k=4).tolist() == [2 * 27 + 0 * 9 + 1 * 3 + 1, 0 * 27 + 1 * 9 + 1 * 3 + 1]


def test_plan_targets_does_not_read_across_episodes_even_with_equal_neighbours():
    # episode 1 starts with the same action episode 0 ended on: padding must still be straight
    d = demos(np.zeros((3, 2)), [1, 1, 1], [0, 1, 1])
    assert hd.plan_targets(d, k=2).tolist() == [2 * 3 + 1, 2 * 3 + 2, 2 * 3 + 1]


def test_plan_steers_undoes_plan_targets_for_every_plan():
    for k in (1, 2, 4):
        for steers in itertools.product((-1, 0, 1), repeat=k):
            d = demos(np.zeros((k, 2)), list(steers), [0] * k)
            assert hd.plan_steers(hd.plan_targets(d, k)[0], k) == list(steers)
    assert hd.plan_steers(0) == [-1, -1, -1, -1] and hd.plan_steers(3 ** 4 - 1) == [1, 1, 1, 1]
    assert hd.plan_steers(27) == [0, -1, -1, -1]  # the first step is the most significant digit
    assert all(type(s) is int for s in hd.plan_steers(torch.tensor(40)))


# ---------------------------------------------------------------- train

def two_answers(n_left, n_right, x=0.0):
    """Rows that all look the same, steering left n_left times and right n_right times."""
    n = n_left + n_right
    return demos(np.tile(obs(x, 8), (n, 1)), [-1] * n_left + [1] * n_right, range(n))


def test_train_mean_head_learns_the_average_steering():
    for n_left, n_right, want in [(150, 150, 0.0), (225, 75, -0.5)]:
        net, losses = hd.train("mean", two_answers(n_left, n_right), hd.as_is, seed=0, epochs=200, lr=1e-2)
        with torch.no_grad():
            out = net(torch.tensor(obs(0.0, 8)).unsqueeze(0))
        assert out.shape == (1, 1) and out.item() == pytest.approx(want, abs=0.05)
        variance = 1 - want ** 2  # steering is -1 or +1, so its variance is 1 - mean ** 2
        assert losses[-1] == pytest.approx(variance, abs=0.02)  # the floor mean squared error can't go below


def test_train_choice_head_learns_how_often_each_value_was_chosen():
    for n_left, n_right in [(150, 150), (225, 75)]:
        net, losses = hd.train("choice", two_answers(n_left, n_right), hd.as_is, seed=0, epochs=200, lr=1e-2)
        with torch.no_grad():
            p = torch.softmax(net(torch.tensor(obs(0.0, 8)).unsqueeze(0))[0], 0)
        n = n_left + n_right
        assert p.tolist() == pytest.approx([n_left / n, 0.0, n_right / n], abs=0.03)
        q = n_left / n
        entropy = -(q * math.log(q) + (1 - q) * math.log(1 - q))
        assert losses[-1] == pytest.approx(entropy, abs=0.02)  # cross-entropy's floor is the labels' entropy


def test_train_plan_head_predicts_plan_targets():
    rng = np.random.default_rng(0)
    actions = rng.choice([-1, 0, 1], size=24).tolist()
    d = demos(np.array([obs(0.1 * i, i) for i in range(24)]), actions, [0] * 12 + [1] * 12)
    net, _ = hd.train("plan", d, hd.as_is, seed=0, epochs=600, lr=1e-2, batch_size=24)
    with torch.no_grad():
        out = net(d.obs)
    assert out.shape == (24, 3 ** hd.PLAN)
    assert out.argmax(1).tolist() == hd.plan_targets(d).tolist()


def test_train_sees_the_observations_through_the_view():
    # left at x = -0.1, right at x = +0.1, both at the same step
    d = demos([obs(-0.1, 8)] * 100 + [obs(0.1, 8)] * 100, [-1] * 100 + [1] * 100, range(200))
    sharp, _ = hd.train("choice", d, hd.as_is, seed=0, epochs=150, lr=1e-2)
    blurred, _ = hd.train("choice", d, fk.coarse, seed=0, epochs=150, lr=1e-2)
    with torch.no_grad():
        ps = torch.softmax(sharp(d.obs[[0, 100]]), 1)
        # the raw observations, not blurred: a network trained on the blurred view has only ever
        # seen x = 0 here, so it can't have learned to tell them apart
        pb = torch.softmax(blurred(d.obs[[0, 100]]), 1)
    assert ps[0, 0] > 0.95 and ps[1, 2] > 0.95           # it can tell the two apart
    assert pb[:, [0, 2]].flatten().tolist() == pytest.approx([0.5] * 4, abs=0.1)  # it can't


def test_train_is_seeded_returns_eval_mode_and_one_loss_per_epoch():
    d = two_answers(30, 10)
    a, la = hd.train("choice", d, hd.as_is, seed=3, epochs=4)
    b, lb = hd.train("choice", d, hd.as_is, seed=3, epochs=4)
    c, _ = hd.train("choice", d, hd.as_is, seed=4, epochs=4)
    assert la == lb and len(la) == 4 and all(type(x) is float for x in la)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))
    assert not a.training
    with pytest.raises(ValueError):
        hd.train("median", d, hd.as_is, seed=0, epochs=1)


def test_train_mean_head_loss_is_mean_squared_error():
    d = two_answers(5, 3)
    net, losses = hd.train("mean", d, hd.as_is, seed=0, epochs=1, lr=0.0, batch_size=8)  # lr 0: weights stay
    with torch.no_grad():
        want = nn.functional.mse_loss(net(d.obs), d.actions.float().unsqueeze(1)).item()
    assert losses[0] == pytest.approx(want, rel=1e-6)


# ---------------------------------------------------------------- policies

def test_mean_policy_clips_and_returns_a_float():
    assert hd.mean_policy(Fixed([2.5]), hd.as_is)(obs(0, 0)) == 1.0
    assert hd.mean_policy(Fixed([-4.0]), hd.as_is)(obs(0, 0)) == -1.0
    s = hd.mean_policy(Fixed([-0.3]), hd.as_is)(obs(0, 0))
    assert type(s) is float and s == pytest.approx(-0.3)


class EchoX(nn.Module):
    def forward(self, o):
        assert o.shape == (1, 2) and o.dtype == torch.float32  # a batch of one
        return o[:, :1]


def test_policies_pass_the_observation_through_the_view():
    assert hd.mean_policy(EchoX(), hd.as_is)(obs(0.2, 3)) == pytest.approx(0.2)
    assert hd.mean_policy(EchoX(), fk.coarse)(obs(0.2, 3)) == 0.0
    assert hd.mean_policy(EchoX(), fk.coarse)(obs(0.3, 3)) == 0.5


def test_argmax_policy_takes_the_largest_output():
    assert hd.argmax_policy(Fixed([0.0, 5.0, 1.0]), hd.as_is)(obs(0, 0)) == 0
    assert hd.argmax_policy(Fixed([9.0, 0.0, 1.0]), hd.as_is)(obs(0, 0)) == -1
    s = hd.argmax_policy(Fixed([0.0, 0.0, 1.0]), hd.as_is)(obs(0, 0))
    assert s == 1 and type(s) is int


def test_sample_policy_draws_at_the_softmax_frequencies():
    p = [0.2, 0.3, 0.5]
    act = hd.sample_policy(Fixed(np.log(p).tolist()), hd.as_is, np.random.default_rng(0))
    draws = [act(obs(0, 0)) for _ in range(20_000)]
    assert [draws.count(s) / len(draws) for s in hd.STEERS] == pytest.approx(p, abs=0.015)
    again = hd.sample_policy(Fixed(np.log(p).tolist()), hd.as_is, np.random.default_rng(0))
    assert [again(obs(0, 0)) for _ in range(50)] == draws[:50]


class TwoPlans(nn.Module):
    """Puts nearly all the probability on plan A before step 4 and on plan B from step 4 on."""

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, o):
        step = torch.round(o[:, 1] * fk.STEPS)
        out = torch.zeros(o.shape[0], 3 ** hd.PLAN)
        out[step < 4, self.a] = 50.0
        out[step >= 4, self.b] = 50.0
        return out


class Counting(nn.Module):
    """Plan A on its first call, plan B on every call after; counts its calls."""

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b, self.calls = a, b, 0

    def forward(self, o):
        out = torch.zeros(o.shape[0], 3 ** hd.PLAN)
        out[:, self.a if self.calls == 0 else self.b] = 50.0
        self.calls += 1
        return out


def code(steers):
    return int(hd.plan_targets(demos(np.zeros((len(steers), 2)), steers, [0] * len(steers)))[0])


def test_plan_policy_draws_every_k_steps_and_follows_the_plan():
    a, b = [-1, 0, 1, 1], [1, 1, 0, -1]
    act = hd.plan_policy(TwoPlans(code(a), code(b)), hd.as_is, np.random.default_rng(0))
    assert [act(obs(0, t)) for t in range(8)] == a + b
    # the network is asked once per plan: what it would say at steps 1 to 3 doesn't matter
    net = Counting(code(a), code(b))
    act = hd.plan_policy(net, hd.as_is, np.random.default_rng(0))
    assert [act(obs(0, t)) for t in range(4)] == a and net.calls == 1
    assert act(obs(0, 4)) == b[0] and net.calls == 2
    # the plan being followed is kept on the player
    act = hd.plan_policy(TwoPlans(code(a), code(b)), hd.as_is, np.random.default_rng(0))
    assert act.plan is None
    act(obs(0, 2))
    assert act.plan == a
    act(obs(0, 4))
    assert act.plan == b
    # first call in the middle of a plan: draws then, and uses entry step % k
    act = hd.plan_policy(TwoPlans(code(a), code(b)), hd.as_is, np.random.default_rng(0))
    assert act(obs(0, 5)) == b[1] and act(obs(0, 6)) == b[2]


def test_plan_policy_draws_from_the_softmax():
    a, b = [-1, -1, -1, -1], [1, 1, 1, 1]
    logits = torch.full((3 ** hd.PLAN,), -50.0)
    logits[code(a)] = logits[code(b)] = 0.0  # half and half
    act = hd.plan_policy(Fixed(logits.tolist()), hd.as_is, np.random.default_rng(1))
    firsts = []
    for _ in range(2_000):
        firsts.append(act(obs(0, 0)))
        assert [act(obs(0, t)) for t in range(1, 4)] == [firsts[-1]] * 3  # one plan, followed whole
    assert firsts.count(-1) / len(firsts) == pytest.approx(0.5, abs=0.04)
