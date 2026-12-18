"""Tests for naive online DQN training (study topic #11, end of M1), written before the
implementation.

Fill in the stub rl/dqn/train.py until these pass:
    linear_epsilon, train_online

    uv add gymnasium            # once, if it isn't a dependency yet
    uv run pytest rl/dqn/test_train_online.py

Then do the run (see README) and compare it with the prediction you wrote down.

"Online" means: one env step -> one transition -> one gradient step on a batch of ONE -> throw the
transition away. One network, which also computes its own target. No replay buffer (M2), no
target network (M3).

The contract
------------
    linear_epsilon(step, start, end, decay_steps) -> float
        start at step 0, straight line down to end at step decay_steps, then flat at end.

    train_online(env, q_net, optimizer, n_episodes, gamma, epsilon_fn, rng, seed=None) -> list[float]
        Runs n_episodes episodes and returns the return (sum of rewards) of each, as floats.
        - The first reset is env.reset(seed=seed); every later reset is env.reset() with no seed.
        - Keep a global step counter t that starts at 0 and never resets between episodes;
          choose each action with epsilon_greedy(q_net, obs, epsilon_fn(t), rng).
        - After env.step(a) -> (next_obs, r, terminated, truncated, info), do exactly one update:
              optimizer.zero_grad(); dqn_loss(q_net, batch of 1 ...).backward(); optimizer.step()
          The batch tensors: obs and next_obs float32 (1, obs_dim), actions long (1,),
          rewards float32 (1,), terminated bool (1,).
        - Pass `terminated`, NOT `terminated or truncated`: a time-limit cut still has a future.
          next_obs is the observation env.step returned, even on the last step.
        - The episode ends when terminated or truncated.

Import the two helpers into train.py by name, exactly like this, so the tests can watch the calls:
    from rl.dqn.dqn import dqn_loss, epsilon_greedy

Write this down BEFORE you write any code (a line or two)
---------------------------------------------------------
Your prediction for the run in the README (5 seeds x 300 episodes, CartPole-v1):
the last-50-episode average return, the curve's shape, and why.
   Prediction: unstable, not reliably 500. Last-50 average roughly 30-150,
   with big differences between seeds; some seeds briefly reach 100-200+ and then collapse.
   Shape: sawtooth (rise, crash back toward 10-30, maybe recover and crash again), not a steady climb.
   Why: (1) moving target: y comes from the same network being trained, so every step shifts the
   label and errors feed back into later targets; (2) correlated data: consecutive CartPole states
   are near-identical, so hundreds of updates in a row fit one region and overwrite the others
   (catastrophic forgetting), and each transition is used once. Minor: max over noisy Q inflates targets.
"""

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

import rl.dqn.train as tr
from rl.dqn.q_net import QNet


# ----------------------------------------------------------------------------- linear_epsilon


@pytest.mark.parametrize(
    "step, expected",
    [(0, 1.0), (50, 0.525), (100, 0.05), (101, 0.05), (10_000, 0.05)],
)
def test_linear_epsilon(step, expected):
    assert tr.linear_epsilon(step, 1.0, 0.05, 100) == pytest.approx(expected)


# ----------------------------------------------------------------------------- a scripted env


class ScriptedEnv:
    """1-d observations 0, 1, 2, ... within an episode, reward 1 per step.
    Episode 1 ends by TERMINATION after 3 steps, episode 2 by TRUNCATION after 2 steps,
    then they repeat."""

    lengths = [(3, "terminated"), (2, "truncated")]

    def __init__(self):
        self.resets = []
        self.episode = -1
        self.t = 0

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
        obs = np.array([float(self.t)], dtype=np.float32)
        return obs, 1.0, end and how == "terminated", end and how == "truncated", {}


class CountingSGD(torch.optim.SGD):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.steps = 0
        self.zero_grads = 0

    def step(self, *a, **k):
        self.steps += 1
        return super().step(*a, **k)

    def zero_grad(self, *a, **k):
        self.zero_grads += 1
        return super().zero_grad(*a, **k)


@pytest.fixture
def run_scripted(monkeypatch):
    """Runs 2 scripted episodes and records every dqn_loss call and every epsilon asked for."""
    calls, eps_steps = [], []
    real_loss = tr.dqn_loss

    def spy_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma):
        calls.append(dict(obs=obs, actions=actions, rewards=rewards, next_obs=next_obs,
                          terminated=terminated, gamma=gamma))
        return real_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma)

    monkeypatch.setattr(tr, "dqn_loss", spy_loss)

    def eps_fn(t):
        eps_steps.append(t)
        return 0.5

    torch.manual_seed(0)
    env, net = ScriptedEnv(), nn.Linear(1, 2)
    opt = CountingSGD(net.parameters(), lr=0.01)
    returns = tr.train_online(env, net, opt, 2, 0.9, eps_fn, np.random.default_rng(0), seed=123)
    return dict(returns=returns, calls=calls, eps_steps=eps_steps, env=env, opt=opt)


def test_returns_one_float_per_episode(run_scripted):
    assert run_scripted["returns"] == [3.0, 2.0]
    assert all(type(r) is float for r in run_scripted["returns"])


def test_seed_only_on_the_first_reset(run_scripted):
    assert run_scripted["env"].resets == [123, None]


def test_one_update_per_env_step(run_scripted):
    assert len(run_scripted["calls"]) == 5
    assert run_scripted["opt"].steps == 5
    assert run_scripted["opt"].zero_grads >= 5


def test_global_step_counter_for_epsilon(run_scripted):
    assert run_scripted["eps_steps"] == [0, 1, 2, 3, 4]


def test_only_termination_stops_bootstrapping(run_scripted):
    # episode 1 terminates on its 3rd step; episode 2 is TRUNCATED on its 2nd step
    flags = [bool(c["terminated"].item()) for c in run_scripted["calls"]]
    assert flags == [False, False, True, False, False]


def test_batch_of_one_with_the_right_dtypes_and_shapes(run_scripted):
    for c in run_scripted["calls"]:
        assert c["obs"].shape == (1, 1) and c["obs"].dtype == torch.float32
        assert c["next_obs"].shape == (1, 1) and c["next_obs"].dtype == torch.float32
        assert c["actions"].shape == (1,) and c["actions"].dtype == torch.long
        assert c["rewards"].shape == (1,) and c["rewards"].dtype == torch.float32
        assert c["terminated"].shape == (1,) and c["terminated"].dtype == torch.bool
        assert c["gamma"] == 0.9


def test_transitions_chain_obs_to_next_obs(run_scripted):
    pairs = [(c["obs"].item(), c["next_obs"].item()) for c in run_scripted["calls"]]
    # episode 1: 0->1, 1->2, 2->3 (next_obs kept on the terminal step); episode 2: 0->1, 1->2
    assert pairs == [(0, 1), (1, 2), (2, 3), (0, 1), (1, 2)]
    assert all(c["rewards"].item() == 1.0 for c in run_scripted["calls"])


# ----------------------------------------------------------------------------- real CartPole


def run_cartpole(seed, n_episodes=3):
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    before = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    returns = tr.train_online(env, net, opt, n_episodes, 0.99,
                              lambda t: tr.linear_epsilon(t, 1.0, 0.05, 1000),
                              np.random.default_rng(seed), seed=seed)
    env.close()
    return returns, before, net


def test_cartpole_smoke():
    returns, before, net = run_cartpole(0)
    assert len(returns) == 3
    assert all(1.0 <= r <= 500.0 for r in returns)
    assert any(not torch.equal(b, p) for b, p in zip(before, net.parameters()))


def test_cartpole_same_seed_same_returns():
    assert run_cartpole(3)[0] == run_cartpole(3)[0]
