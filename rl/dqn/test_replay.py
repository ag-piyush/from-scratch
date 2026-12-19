"""Tests for the replay buffer and DQN training with it (study topic #11, M2), written before the
implementation.

Fill in the stub rl/dqn/replay.py until these pass:
    ReplayBuffer, train_replay

    uv run pytest rl/dqn/test_replay.py -k buffer
    uv run pytest rl/dqn/test_replay.py

Then do the run (see README) and compare it with the online baseline (last-50 mean 110 +/- 17).

The contract
------------
    ReplayBuffer(capacity, obs_dim, rng)
        A fixed-size ring buffer of transitions (s, a, r, s', terminated). Once full, each new
        transition overwrites the OLDEST one. All randomness comes from rng (a numpy Generator).
        Store into preallocated numpy arrays, so a stored row never changes when the caller later
        changes its own arrays.

        add(obs, action, reward, next_obs, terminated)    stores one transition
        len(buffer)                                       transitions stored, at most capacity
        sample(batch_size) -> (obs, actions, rewards, next_obs, terminated)
            batch_size rows drawn uniformly at random, WITH replacement, from what is stored.
            Torch tensors in exactly the form dqn_loss takes:
                obs, next_obs float32 (B, obs_dim); actions long (B,); rewards float32 (B,);
                terminated bool (B,)
            Raises ValueError if the buffer is empty. (With replacement, a batch may be larger than
            what is stored; train_replay's learning_starts is what keeps early batches varied.)

    train_replay(env, q_net, optimizer, buffer, n_episodes, gamma, epsilon_fn, rng,
                 batch_size, learning_starts, seed=None) -> list[float]
        Same loop as train_online (first reset seeded, global step counter t for epsilon_fn(t),
        episode ends on terminated or truncated, returns one float per episode), except each
        env step does this instead of training on the transition it just saw:
            1. buffer.add(obs, action, reward, next_obs, terminated)    # terminated, not done
            2. if len(buffer) >= learning_starts:
                   one update: zero_grad, dqn_loss(q_net, *buffer.sample(batch_size), gamma),
                   backward, step
        The buffer is passed in, so it can outlive one call (the run script calls train_replay in
        chunks for the live view, and the buffer keeps filling across them).

Import the two helpers into replay.py by name, exactly like this, so the tests can watch the calls:
    from rl.dqn.dqn import dqn_loss, epsilon_greedy

Write this down BEFORE you run the training (a line or two)
------------------------------------------------------------
Your prediction for the replay run in the README (same 5 seeds x 300 episodes as the online run):
last-50 average, the curve's shape, and whether seeds still collapse, and why.
   Prediction:
"""

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

import rl.dqn.replay as rp
from rl.dqn.q_net import QNet
from rl.dqn.train import linear_epsilon


def fill(buf, n, start=0):
    """Transition i: obs [i, -i], action i % 2, reward 10 i, next_obs [i + 1, -i - 1], terminated i % 3 == 0."""
    for i in range(start, start + n):
        buf.add(np.array([i, -i], dtype=np.float32), i % 2, 10.0 * i,
                np.array([i + 1, -i - 1], dtype=np.float32), i % 3 == 0)


# ----------------------------------------------------------------------------- ReplayBuffer


def test_buffer_len_grows_then_caps_at_capacity():
    buf = rp.ReplayBuffer(5, 2, np.random.default_rng(0))
    assert len(buf) == 0
    fill(buf, 3)
    assert len(buf) == 3
    fill(buf, 10, start=3)
    assert len(buf) == 5


def test_buffer_sample_shapes_and_dtypes():
    buf = rp.ReplayBuffer(10, 2, np.random.default_rng(0))
    fill(buf, 6)
    obs, a, r, nobs, term = buf.sample(4)
    assert obs.shape == (4, 2) and obs.dtype == torch.float32
    assert nobs.shape == (4, 2) and nobs.dtype == torch.float32
    assert a.shape == (4,) and a.dtype == torch.long
    assert r.shape == (4,) and r.dtype == torch.float32
    assert term.shape == (4,) and term.dtype == torch.bool


def test_buffer_rows_stay_together():
    # every field of a sampled row must come from the same transition
    buf = rp.ReplayBuffer(50, 2, np.random.default_rng(1))
    fill(buf, 30)
    obs, a, r, nobs, term = buf.sample(200)
    i = obs[:, 0].round().long()
    assert torch.equal(obs[:, 1], -obs[:, 0])
    assert torch.equal(a, i % 2)
    assert torch.allclose(r, 10.0 * i.float())
    assert torch.equal(nobs[:, 0], obs[:, 0] + 1)
    assert torch.equal(term, i % 3 == 0)


def test_buffer_overwrites_the_oldest_when_full():
    buf = rp.ReplayBuffer(3, 2, np.random.default_rng(0))
    fill(buf, 5)                                   # 0, 1 are overwritten by 3, 4
    seen = set(buf.sample(500)[0][:, 0].round().long().tolist())
    assert seen == {2, 3, 4}


def test_buffer_samples_uniformly_with_replacement():
    buf = rp.ReplayBuffer(4, 2, np.random.default_rng(2))
    fill(buf, 4)
    draws = buf.sample(8000)[0][:, 0].round().long()
    freq = torch.bincount(draws, minlength=4).float() / 8000
    assert torch.allclose(freq, torch.full((4,), 0.25), atol=0.025)
    assert buf.sample(4)[0].shape == (4, 2)        # B equal to len is fine


def test_buffer_refuses_to_sample_when_empty():
    buf = rp.ReplayBuffer(10, 2, np.random.default_rng(0))
    with pytest.raises(ValueError):
        buf.sample(4)
    fill(buf, 3)
    assert buf.sample(5)[0].shape == (5, 2)        # with replacement: more than stored is fine


def test_buffer_stores_a_copy():
    buf = rp.ReplayBuffer(4, 2, np.random.default_rng(0))
    o, n = np.array([7.0, -7.0], dtype=np.float32), np.array([8.0, -8.0], dtype=np.float32)
    buf.add(o, 1, 70.0, n, False)
    o[:] = 99.0
    n[:] = 99.0
    obs, _, _, nobs, _ = buf.sample(3)
    assert torch.all(obs[:, 0] == 7.0) and torch.all(nobs[:, 0] == 8.0)


def test_buffer_uses_only_the_rng_you_pass():
    def draws(seed):
        buf = rp.ReplayBuffer(20, 2, np.random.default_rng(seed))
        fill(buf, 20)
        return buf.sample(30)[0][:, 0].tolist()

    np.random.seed(1)
    torch.manual_seed(1)
    first = draws(5)
    np.random.seed(2)
    torch.manual_seed(2)
    assert draws(5) == first


# ----------------------------------------------------------------------------- a scripted env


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


class SpyBuffer(rp.ReplayBuffer):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.added, self.sampled = [], []

    def add(self, obs, action, reward, next_obs, terminated):
        self.added.append((float(np.asarray(obs)[0]), action, float(reward),
                           float(np.asarray(next_obs)[0]), bool(terminated)))
        return super().add(obs, action, reward, next_obs, terminated)

    def sample(self, batch_size):
        self.sampled.append(batch_size)
        return super().sample(batch_size)


class CountingSGD(torch.optim.SGD):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.steps = 0

    def step(self, *a, **k):
        self.steps += 1
        return super().step(*a, **k)


@pytest.fixture
def run_scripted(monkeypatch):
    calls, eps_steps = [], []
    real_loss = rp.dqn_loss

    def spy_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma):
        calls.append(dict(batch=obs.shape[0], gamma=gamma))
        return real_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma)

    monkeypatch.setattr(rp, "dqn_loss", spy_loss)

    def eps_fn(t):
        eps_steps.append(t)
        return 0.5

    torch.manual_seed(0)
    env, net = ScriptedEnv(), nn.Linear(1, 2)
    opt = CountingSGD(net.parameters(), lr=0.01)
    buf = SpyBuffer(100, 1, np.random.default_rng(0))
    returns = rp.train_replay(env, net, opt, buf, 2, 0.9, eps_fn, np.random.default_rng(0),
                              batch_size=2, learning_starts=3, seed=123)
    return dict(returns=returns, calls=calls, eps_steps=eps_steps, env=env, opt=opt, buf=buf)


def test_returns_and_seeding(run_scripted):
    assert run_scripted["returns"] == [3.0, 2.0]
    assert all(type(r) is float for r in run_scripted["returns"])
    assert run_scripted["env"].resets == [123, None]


def test_every_step_is_added_with_terminated_not_done(run_scripted):
    assert run_scripted["buf"].added == [
        (0.0, run_scripted["buf"].added[0][1], 1.0, 1.0, False),
        (1.0, run_scripted["buf"].added[1][1], 1.0, 2.0, False),
        (2.0, run_scripted["buf"].added[2][1], 1.0, 3.0, True),     # terminated
        (0.0, run_scripted["buf"].added[3][1], 1.0, 1.0, False),
        (1.0, run_scripted["buf"].added[4][1], 1.0, 2.0, False),    # truncated, NOT terminated
    ]
    assert len(run_scripted["buf"]) == 5


def test_no_updates_before_learning_starts(run_scripted):
    # learning_starts=3: the buffer holds 1, 2, 3, 4, 5 after each step -> updates at 3, 4, 5
    assert run_scripted["opt"].steps == 3
    assert len(run_scripted["calls"]) == 3


def test_each_update_is_one_sampled_minibatch(run_scripted):
    assert run_scripted["buf"].sampled == [2, 2, 2]
    assert [c["batch"] for c in run_scripted["calls"]] == [2, 2, 2]
    assert all(c["gamma"] == 0.9 for c in run_scripted["calls"])


def test_global_step_counter_for_epsilon(run_scripted):
    assert run_scripted["eps_steps"] == [0, 1, 2, 3, 4]


def test_buffer_outlives_one_call():
    torch.manual_seed(0)
    env, net = ScriptedEnv(), nn.Linear(1, 2)
    opt = CountingSGD(net.parameters(), lr=0.01)
    buf = rp.ReplayBuffer(100, 1, np.random.default_rng(0))
    rp.train_replay(env, net, opt, buf, 1, 0.9, lambda t: 0.5, np.random.default_rng(0), 2, 4, seed=1)
    assert len(buf) == 3 and opt.steps == 0          # 3 transitions, below learning_starts=4
    rp.train_replay(env, net, opt, buf, 1, 0.9, lambda t: 0.5, np.random.default_rng(0), 2, 4)
    assert len(buf) == 5 and opt.steps == 2          # updates once the buffer holds 4, then 5


# ----------------------------------------------------------------------------- real CartPole


def run_cartpole(seed, n_episodes=4):
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    before = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = rp.ReplayBuffer(1000, 4, np.random.default_rng(seed))
    returns = rp.train_replay(env, net, opt, buf, n_episodes, 0.99,
                              lambda t: linear_epsilon(t, 1.0, 0.05, 1000),
                              np.random.default_rng(seed), batch_size=16, learning_starts=32, seed=seed)
    env.close()
    return returns, before, net, buf


def test_cartpole_smoke():
    returns, before, net, buf = run_cartpole(0)
    assert len(returns) == 4 and all(1.0 <= r <= 500.0 for r in returns)
    assert len(buf) == int(sum(returns))             # CartPole: one transition per +1 reward
    assert any(not torch.equal(b, p) for b, p in zip(before, net.parameters()))


def test_cartpole_same_seed_same_returns():
    assert run_cartpole(3)[0] == run_cartpole(3)[0]
