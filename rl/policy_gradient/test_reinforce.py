"""Tests for REINFORCE's pieces: sampling an action from the policy, playing an episode with it,
weighting every step by the episode's return, the policy-gradient loss, and the training loop.

Covers rl/policy_gradient/reinforce.py:
    Episode, sample_action, play_episode, return_weights, pg_loss, train_reinforce

    uv run pytest rl/policy_gradient/test_reinforce.py -k sample
    uv run pytest rl/policy_gradient/test_reinforce.py -k play_episode
    uv run pytest rl/policy_gradient/test_reinforce.py -k return_weights
    uv run pytest rl/policy_gradient/test_reinforce.py -k pg_loss
    uv run pytest rl/policy_gradient/test_reinforce.py -k train

The contract
------------
    Episode
        A NamedTuple with three fields, in this order, one row per step:
            obs      (T, obs_dim) float32 tensor: the observation the action was chosen from
            actions  (T,) int64 tensor: the action taken
            rewards  (T,) float32 tensor: the reward the environment paid for that action

    sample_action(net, obs, generator) -> int
        The network's outputs are logits, one per action. Takes one observation as an environment
        hands it over (a numpy array, float32 or float64), feeds it to the network as a batch of one
        float32 row, and draws an action at random with the softmax of the logits as its
        probabilities. Returns it as a Python int. The draw uses only `generator` (a
        torch.Generator), never torch's global random state, so the same generator state gives the
        same action. Nothing is recorded for autograd.

    play_episode(env, net, generator, seed=None) -> Episode
        Plays one episode, every action drawn with sample_action. Calls env.reset(seed=seed) once,
        at the start. Each row pairs the observation an action was drawn from with that action and
        the reward the step paid for it; no action is drawn on the observation the episode ends
        on. The episode ends when env.step says terminated or truncated. Keeps a copy of every
        observation, so an environment that reuses one array can't overwrite earlier rows.

    return_weights(episode) -> tensor
        One weight per step (T,) float32, and every step gets the same one: the episode's total
        reward. A long CartPole episode weighs each of its actions by its length.

    pg_loss(logits, actions, weights) -> scalar tensor
        The policy-gradient loss: minus the mean over rows of weight * log pi(action | obs), where
        log pi is the log-softmax of the row's logits. It is cross-entropy against the action
        taken, with each row's loss multiplied by its weight before averaging; with every weight 1
        it equals F.cross_entropy(logits, actions). The weights are treated as constants: no
        gradient flows into them, even if they carry one.

    train_reinforce(env, net, optimizer, iterations, batch_episodes, seed,
                    weight_fn=return_weights, on_iteration=None) -> list of lists of floats
        REINFORCE. Makes one torch.Generator seeded with `seed` for all the action draws. Each
        iteration plays batch_episodes episodes with the network as it is at that moment, then
        makes exactly one optimizer update on pg_loss over every step of those episodes, with
        weight_fn(episode) giving each episode's weights, and then throws those episodes away: the
        next iteration plays new ones. Only the very first reset of the run is seeded with `seed`.
        If on_iteration is given, it is called once per iteration, after the update, as
        on_iteration(iteration, episodes, loss), with iteration counting from 0, the list of that
        iteration's Episodes, and the loss as a Python float. Returns, per iteration, the list of
        its episodes' total rewards as Python floats.
"""

import copy
import math

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl.dqn.q_net import QNet
import rl.policy_gradient.reinforce as pg


# ---------------------------------------------------------------- helpers

class ScriptedEnv:
    """Episode k lasts lengths[k] steps and ends the way ends[k] says ("terminated" or "truncated").

    The observation is [episode, step, 10 * episode + step, 0.25], written into ONE array that is
    overwritten in place on every reset and step. The reward for the step taken at step t is
    0.5 + t. Remembers the seed of every reset and every action it receives, and raises if step()
    is called after an episode has ended or reset() for more episodes than were scripted.
    """

    def __init__(self, lengths, ends=None):
        self.lengths = lengths
        self.ends = ends or ["terminated"] * len(lengths)
        self.buf = np.zeros(4, dtype=np.float32)
        self.resets, self.actions = [], []
        self.ep, self.t, self.over = -1, 0, True

    def _write(self):
        self.buf[:] = [self.ep, self.t, 10 * self.ep + self.t, 0.25]

    def reset(self, seed=None, options=None):
        self.resets.append(seed)
        self.ep, self.t, self.over = self.ep + 1, 0, False
        if self.ep >= len(self.lengths):
            raise RuntimeError("reset() called for more episodes than were scripted")
        self._write()
        return self.buf, {}

    def step(self, action):
        if self.over:
            raise RuntimeError("step() called after the episode ended")
        self.actions.append(action)
        reward = 0.5 + self.t
        self.t += 1
        end = self.t == self.lengths[self.ep]
        self.over = end
        self._write()
        return self.buf, reward, end and self.ends[self.ep] == "terminated", end and self.ends[self.ep] == "truncated", {}


def scripted_return(length):
    return sum(0.5 + t for t in range(length))


class FixedLogits(nn.Module):
    """Ignores its input and returns the same logits for every row; records each input and whether
    autograd was on."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.inputs, self.grad_on = [], []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        self.grad_on.append(torch.is_grad_enabled())
        return self.logits.expand(x.shape[0], -1)


class ParityNet(nn.Module):
    """Logits that make action (obs[2] mod 2) all but certain, so the drawn action is predictable."""

    def forward(self, x):
        a = torch.remainder(x[:, 2].round(), 2).long()
        return 40.0 * F.one_hot(a, 2).float() - 20.0


class CountingSGD(torch.optim.SGD):
    def __init__(self, params, lr):
        super().__init__(params, lr=lr)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def episode_of(rewards, obs_dim=4):
    t = len(rewards)
    return pg.Episode(torch.zeros(t, obs_dim), torch.zeros(t, dtype=torch.int64),
                      torch.tensor(rewards, dtype=torch.float32))


def params(net):
    return [p.detach().clone() for p in net.parameters()]


# ---------------------------------------------------------------- sample_action

def test_sample_action_returns_a_python_int():
    a = pg.sample_action(FixedLogits([0.0, 0.0]), np.zeros(4, dtype=np.float32), gen())
    assert type(a) is int and a in (0, 1)  # not numpy.int64, not a tensor


def test_sample_action_follows_a_near_certain_logit():
    obs = np.zeros(4, dtype=np.float32)
    g = gen()
    assert {pg.sample_action(FixedLogits([-20.0, 20.0]), obs, g) for _ in range(50)} == {1}
    assert {pg.sample_action(FixedLogits([20.0, -20.0]), obs, g) for _ in range(50)} == {0}


def test_sample_action_draws_instead_of_taking_the_argmax():
    obs = np.zeros(4, dtype=np.float32)
    g = gen(1)
    draws = [pg.sample_action(FixedLogits([0.0, 0.1]), obs, g) for _ in range(200)]
    assert 0 in draws and 1 in draws


def test_sample_action_draws_with_the_softmax_probabilities():
    obs = np.zeros(4, dtype=np.float32)
    g = gen(2)
    net = FixedLogits([0.0, math.log(4.0)])  # softmax = (0.2, 0.8)
    draws = [pg.sample_action(net, obs, g) for _ in range(4000)]
    assert np.mean(draws) == pytest.approx(0.8, abs=0.03)

    net3 = FixedLogits([math.log(0.2), math.log(0.3), math.log(0.5)])
    draws3 = np.array([pg.sample_action(net3, obs, g) for _ in range(6000)])
    freq = np.bincount(draws3, minlength=3) / len(draws3)
    assert freq == pytest.approx([0.2, 0.3, 0.5], abs=0.03)


def test_sample_action_is_repeatable_from_the_same_generator_seed():
    obs = np.zeros(4, dtype=np.float32)
    net = FixedLogits([0.0, 0.0])
    g = gen(5)
    a = [pg.sample_action(net, obs, g) for _ in range(40)]
    g = gen(5)
    b = [pg.sample_action(net, obs, g) for _ in range(40)]
    g = gen(6)
    c = [pg.sample_action(net, obs, g) for _ in range(40)]
    assert a == b and a != c


def test_sample_action_uses_only_the_generator_not_the_global_random_state():
    obs = np.zeros(4, dtype=np.float32)
    net = FixedLogits([0.0, 0.0])
    before = torch.get_rng_state()
    torch.manual_seed(111)
    g = gen(9)
    a = [pg.sample_action(net, obs, g) for _ in range(40)]
    torch.manual_seed(222)
    g = gen(9)
    b = [pg.sample_action(net, obs, g) for _ in range(40)]
    assert a == b
    state = torch.get_rng_state()
    torch.manual_seed(222)
    assert torch.equal(state, torch.get_rng_state())  # drawing never advanced the global state
    torch.set_rng_state(before)


def test_sample_action_feeds_a_float32_batch_of_one_without_autograd():
    net = FixedLogits([0.0, 0.0])
    pg.sample_action(net, np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64), gen())
    x = net.inputs[0]
    assert x.dtype == torch.float32 and x.shape == (1, 4)
    assert x[0].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert net.grad_on == [False]


# ---------------------------------------------------------------- play_episode

def test_play_episode_returns_an_episode_with_the_right_shapes_and_dtypes():
    ep = pg.play_episode(ScriptedEnv([3]), ParityNet(), gen())
    assert isinstance(ep, pg.Episode)
    assert ep._fields == ("obs", "actions", "rewards")
    assert ep.obs.shape == (3, 4) and ep.obs.dtype == torch.float32
    assert ep.actions.shape == (3,) and ep.actions.dtype == torch.int64
    assert ep.rewards.shape == (3,) and ep.rewards.dtype == torch.float32


def test_play_episode_pairs_each_observation_with_the_action_drawn_from_it():
    env = ScriptedEnv([4])
    ep = pg.play_episode(env, ParityNet(), gen())
    assert ep.obs.tolist() == [[0, t, t, 0.25] for t in range(4)]  # the observation BEFORE each step
    assert ep.actions.tolist() == [0, 1, 0, 1]
    assert ep.actions.tolist() == env.actions  # exactly what was sent to the env


def test_play_episode_records_the_reward_each_action_was_paid():
    ep = pg.play_episode(ScriptedEnv([3]), ParityNet(), gen())
    assert ep.rewards.tolist() == [0.5, 1.5, 2.5]


def test_play_episode_never_draws_on_the_final_observation():
    net = FixedLogits([0.0, 0.0])
    ep = pg.play_episode(ScriptedEnv([3]), net, gen())
    assert len(net.inputs) == len(ep.actions) == 3
    assert [x[0].tolist() for x in net.inputs] == ep.obs.tolist()


def test_play_episode_ends_on_truncated_too():
    env = ScriptedEnv([2, 2], ["truncated", "truncated"])
    ep = pg.play_episode(env, ParityNet(), gen())  # the env raises if stepped past a truncation
    assert len(ep.actions) == 2


def test_play_episode_keeps_a_copy_of_every_observation():
    ep = pg.play_episode(ScriptedEnv([3]), ParityNet(), gen())
    assert ep.obs[:, 1].tolist() == [0, 1, 2]  # not three views of the env's last observation


def test_play_episode_resets_once_with_the_seed_it_was_given():
    env = ScriptedEnv([2, 2])
    pg.play_episode(env, ParityNet(), gen(), seed=7)
    assert env.resets == [7]
    env = ScriptedEnv([2])
    pg.play_episode(env, ParityNet(), gen())
    assert env.resets == [None]


def test_play_episode_draws_its_actions_from_the_generator():
    net = FixedLogits([0.0, 0.0])
    a = pg.play_episode(ScriptedEnv([200]), net, gen(3)).actions
    b = pg.play_episode(ScriptedEnv([200]), net, gen(3)).actions
    c = pg.play_episode(ScriptedEnv([200]), net, gen(4)).actions
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.float().mean().item() == pytest.approx(0.5, abs=0.12)  # drawn, not argmax


# ---------------------------------------------------------------- return_weights

def test_return_weights_gives_every_step_the_whole_return():
    w = pg.return_weights(episode_of([1.0, 2.0, 3.0]))
    assert w.tolist() == [6.0, 6.0, 6.0]
    assert w.dtype == torch.float32 and w.shape == (3,)


def test_return_weights_on_a_cartpole_like_episode_is_its_length():
    w = pg.return_weights(episode_of([1.0] * 37))
    assert w.tolist() == [37.0] * 37


def test_return_weights_on_a_one_step_episode():
    assert pg.return_weights(episode_of([-2.5])).tolist() == [-2.5]


# ---------------------------------------------------------------- pg_loss

def test_pg_loss_with_unit_weights_is_cross_entropy():
    g = gen(0)
    logits = torch.randn(7, 3, generator=g)
    actions = torch.randint(0, 3, (7,), generator=g)
    loss = pg.pg_loss(logits, actions, torch.ones(7))
    assert loss.item() == pytest.approx(F.cross_entropy(logits, actions).item(), rel=1e-6)


def test_pg_loss_is_minus_the_mean_of_weight_times_log_prob():
    g = gen(1)
    logits = torch.randn(5, 2, generator=g)
    actions = torch.tensor([0, 1, 1, 0, 1])
    weights = torch.tensor([3.0, -1.0, 0.5, 10.0, 2.0])
    logp = F.log_softmax(logits, dim=1)[torch.arange(5), actions]
    expected = -(weights * logp).sum() / 5
    assert pg.pg_loss(logits, actions, weights).item() == pytest.approx(expected.item(), rel=1e-6)


def test_pg_loss_returns_a_scalar_tensor():
    loss = pg.pg_loss(torch.zeros(3, 2), torch.tensor([0, 1, 0]), torch.ones(3))
    assert isinstance(loss, torch.Tensor) and loss.dim() == 0


def test_pg_loss_averages_over_rows_not_sums():
    g = gen(2)
    logits = torch.randn(4, 2, generator=g)
    actions = torch.tensor([0, 1, 1, 0])
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0])
    once = pg.pg_loss(logits, actions, weights)
    twice = pg.pg_loss(logits.repeat(2, 1), actions.repeat(2), weights.repeat(2))
    assert twice.item() == pytest.approx(once.item(), rel=1e-6)


def test_pg_loss_toy_example_two_episodes_one_shared_logit():
    """One state, two actions, logits z = (0, 0). Episode A took left (0) and returned 10, episode B
    took right (1) and returned 2. Loss = -(10 log 0.5 + 2 log 0.5) / 2 = 6 log 2; gradient on z =
    (-2, +2); one SGD step with lr 0.1 moves z to (0.2, -0.2), so pi(left) goes 0.5 -> 0.599."""
    z = torch.zeros(2, requires_grad=True)
    loss = pg.pg_loss(z.expand(2, 2), torch.tensor([0, 1]), torch.tensor([10.0, 2.0]))
    assert loss.item() == pytest.approx(6 * math.log(2), rel=1e-6)
    loss.backward()
    assert z.grad.tolist() == pytest.approx([-2.0, 2.0], abs=1e-6)
    with torch.no_grad():
        z -= 0.1 * z.grad
    assert z.tolist() == pytest.approx([0.2, -0.2], abs=1e-6)
    assert torch.softmax(z, 0)[0].item() == pytest.approx(0.5987, abs=1e-4)


def test_pg_loss_gradient_on_the_logits_is_minus_weight_times_onehot_minus_pi_over_n():
    logits = torch.tensor([[0.0, 0.0], [math.log(3.0), 0.0]], requires_grad=True)  # pi = .5/.5, .75/.25
    pg.pg_loss(logits, torch.tensor([0, 1]), torch.tensor([10.0, 4.0])).backward()
    assert logits.grad.flatten().tolist() == pytest.approx([-2.5, 2.5, 1.5, -1.5], abs=1e-6)


def test_pg_loss_with_a_negative_weight_pushes_the_taken_action_down():
    z = torch.zeros(2, requires_grad=True)
    pg.pg_loss(z.unsqueeze(0), torch.tensor([0]), torch.tensor([-3.0])).backward()
    assert z.grad[0].item() > 0 > z.grad[1].item()  # descent lowers logit 0, raises logit 1


def test_pg_loss_with_zero_weights_is_zero_with_zero_gradient():
    logits = torch.randn(4, 2, generator=gen(3), requires_grad=True)
    loss = pg.pg_loss(logits, torch.tensor([0, 1, 0, 1]), torch.zeros(4))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(logits.grad) == 0


def test_pg_loss_sends_no_gradient_into_the_weights():
    logits = torch.randn(3, 2, generator=gen(4), requires_grad=True)
    weights = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    loss = pg.pg_loss(logits, torch.tensor([1, 0, 1]), weights)
    loss.backward()
    assert weights.grad is None
    assert loss.item() == pytest.approx(pg.pg_loss(logits.detach(), torch.tensor([1, 0, 1]),
                                                   weights.detach()).item(), rel=1e-6)


# ---------------------------------------------------------------- train_reinforce

def small_net(seed=0):
    torch.manual_seed(seed)
    return QNet(4, 2, hidden=8)


def test_train_returns_each_iterations_episode_returns():
    lengths = [3, 2, 4, 1, 2, 5]
    env = ScriptedEnv(lengths)
    net = small_net()
    history = pg.train_reinforce(env, net, CountingSGD(net.parameters(), lr=0.01),
                                 iterations=3, batch_episodes=2, seed=0)
    assert history == [[scripted_return(3), scripted_return(2)],
                       [scripted_return(4), scripted_return(1)],
                       [scripted_return(2), scripted_return(5)]]
    assert all(type(r) is float for it in history for r in it)


def test_train_seeds_only_the_first_reset_of_the_run():
    env = ScriptedEnv([2] * 6)
    net = small_net()
    pg.train_reinforce(env, net, CountingSGD(net.parameters(), lr=0.01), iterations=3, batch_episodes=2, seed=11)
    assert env.resets == [11, None, None, None, None, None]


def test_train_makes_one_optimizer_update_per_iteration():
    env = ScriptedEnv([2] * 8)
    net = small_net()
    opt = CountingSGD(net.parameters(), lr=0.01)
    pg.train_reinforce(env, net, opt, iterations=4, batch_episodes=2, seed=0)
    assert opt.steps == 4


def test_train_calls_on_iteration_once_per_iteration_after_the_update():
    env = ScriptedEnv([3, 2, 4, 1])
    net = small_net()
    calls = []

    def on_iteration(i, episodes, loss):
        calls.append((i, [len(e.actions) for e in episodes], type(loss), params(net)))

    first = params(net)
    pg.train_reinforce(env, net, CountingSGD(net.parameters(), lr=0.1), iterations=2, batch_episodes=2,
                       seed=0, on_iteration=on_iteration)
    assert [(c[0], c[1], c[2]) for c in calls] == [(0, [3, 2], float), (1, [4, 1], float)]
    assert not all(torch.equal(a, b) for a, b in zip(first, calls[0][3]))  # the update already happened


def test_train_each_update_is_minus_the_loss_gradient_on_that_iterations_episodes_only():
    """With plain SGD at lr 1, each update must equal minus the gradient of pg_loss over the steps of
    THAT iteration's episodes, weighted by their returns, at the weights the episodes were played
    with. Catches a missing zero_grad, kept episodes from earlier iterations, a sum instead of a
    mean, and the wrong weights."""
    env = ScriptedEnv([3, 2, 4, 1])
    net = small_net(1)
    before = [copy.deepcopy(net)]
    seen = []

    def on_iteration(i, episodes, loss):
        seen.append((episodes, loss))
        before.append(copy.deepcopy(net))

    pg.train_reinforce(env, net, CountingSGD(net.parameters(), lr=1.0), iterations=2, batch_episodes=2,
                       seed=0, on_iteration=on_iteration)
    for i, (episodes, loss_value) in enumerate(seen):
        ref = copy.deepcopy(before[i])
        obs = torch.cat([e.obs for e in episodes])
        actions = torch.cat([e.actions for e in episodes])
        weights = torch.cat([torch.full((len(e.actions),), float(e.rewards.sum())) for e in episodes])
        logp = F.log_softmax(ref(obs), dim=1)[torch.arange(len(actions)), actions]
        loss = -(weights * logp).mean()
        assert loss_value == pytest.approx(loss.item(), rel=1e-5)
        ref.zero_grad()
        loss.backward()
        for p_ref, p_old, p_new in zip(ref.parameters(), before[i].parameters(), before[i + 1].parameters()):
            assert torch.allclose(p_new, p_old - p_ref.grad, atol=1e-5)


def test_train_draws_every_action_of_the_run_from_one_generator():
    """With lr 0 the network never changes, so replaying all the episodes with ONE generator seeded
    once must reproduce every action. A generator made afresh each iteration repeats iteration 0's
    draws instead."""
    env = ScriptedEnv([20, 20, 20, 20])
    net = small_net(2)
    seen = []
    pg.train_reinforce(env, net, CountingSGD(net.parameters(), lr=0.0), iterations=2, batch_episodes=2,
                       seed=3, on_iteration=lambda i, episodes, loss: seen.extend(episodes))
    g = gen(3)
    replay = ScriptedEnv([20, 20, 20, 20])
    for k, played in enumerate(seen):
        ep = pg.play_episode(replay, net, g, seed=3 if k == 0 else None)
        assert torch.equal(ep.actions, played.actions)


def test_train_plays_each_iteration_with_the_network_as_it_is_then():
    """Iteration 1's episodes are drawn from the weights left by iteration 0's update: replaying the
    draws with those weights reproduces its actions, and replaying them with the starting weights
    does not."""
    env = ScriptedEnv([6, 6, 6, 6])
    net = small_net(2)
    snapshots, seen = [copy.deepcopy(net)], []

    def on_iteration(i, episodes, loss):
        seen.append(episodes)
        snapshots.append(copy.deepcopy(net))

    pg.train_reinforce(env, net, CountingSGD(net.parameters(), lr=5.0), iterations=2, batch_episodes=2,
                       seed=3, on_iteration=on_iteration)

    def replay(nets):
        g, env2, out = gen(3), ScriptedEnv([6, 6, 6, 6]), []
        for i in range(2):
            for k in range(2):
                out.append(pg.play_episode(env2, nets[i], g, seed=3 if (i, k) == (0, 0) else None).actions)
        return out

    played = [e.actions for episodes in seen for e in episodes]
    assert all(torch.equal(a, b) for a, b in zip(replay(snapshots[:2]), played))
    assert not all(torch.equal(a, b) for a, b in zip(replay([snapshots[0], snapshots[0]]), played))


def test_train_uses_weight_fn_for_every_episode():
    env = ScriptedEnv([3, 2, 4, 1])
    net = small_net()
    calls = []

    def zero_weights(episode):
        calls.append(len(episode.actions))
        return torch.zeros(len(episode.actions))

    start = params(net)
    pg.train_reinforce(env, net, CountingSGD(net.parameters(), lr=1.0), iterations=2, batch_episodes=2,
                       seed=0, weight_fn=zero_weights)
    assert calls == [3, 2, 4, 1]
    assert all(torch.equal(a, b) for a, b in zip(start, params(net)))  # zero weights, no change


def test_train_is_repeatable_from_the_same_seed_on_cartpole():
    def run(seed):
        env = gym.make("CartPole-v1")
        net = small_net(0)
        out = pg.train_reinforce(env, net, torch.optim.Adam(net.parameters(), lr=1e-2),
                                 iterations=3, batch_episodes=2, seed=seed)
        env.close()
        return out, params(net)

    a, wa = run(5)
    b, wb = run(5)
    c, _ = run(6)
    assert a == b and all(torch.equal(x, y) for x, y in zip(wa, wb))
    assert a != c
    assert len(a) == 3 and all(len(it) == 2 for it in a)
    assert all(1.0 <= r <= 500.0 for it in a for r in it)
