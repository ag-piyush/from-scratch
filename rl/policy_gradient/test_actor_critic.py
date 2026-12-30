"""Tests for one-step actor-critic: recording every step with the state it led to and whether the
episode ended there, grading every push with the critic's one-step TD error, training the critic
towards its one-step target, and the loop that trains the two networks side by side.

Covers rl/policy_gradient/actor_critic.py:
    Transitions, play_transitions, td_targets, td_errors, critic_loss, train_actor_critic

    uv run pytest rl/policy_gradient/test_actor_critic.py -k play_transitions
    uv run pytest rl/policy_gradient/test_actor_critic.py -k td_targets
    uv run pytest rl/policy_gradient/test_actor_critic.py -k td_errors
    uv run pytest rl/policy_gradient/test_actor_critic.py -k critic_loss
    uv run pytest rl/policy_gradient/test_actor_critic.py -k train

The contract
------------
    Transitions
        A NamedTuple with five fields, in this order, one row per step:
            obs         (T, obs_dim) float32 tensor: the observation the action was chosen from
            actions     (T,) int64 tensor: the action taken
            rewards     (T,) float32 tensor: the reward the environment paid for that action
            next_obs    (T, obs_dim) float32 tensor: the observation that step led to
            terminated  (T,) bool tensor: True only at a step where the environment said the
                        episode is over (in CartPole, the pole fell or the cart left the track).
                        False everywhere else, including the last step of an episode cut off by
                        the time limit.
        Several Transitions concatenated field by field (torch.cat) are again a Transitions, one
        row per step of all of them.

    play_transitions(env, net, generator, seed=None) -> Transitions
        Plays one episode exactly as play_episode does, every action drawn with sample_action:
        env.reset(seed=seed) once, at the start, then steps until env.step says terminated or
        truncated. Also records, for every step, the observation it led to (so the last row's
        next_obs is the observation the episode ended on) and whether the environment said
        terminated there. Keeps a copy of every observation, so an environment that reuses one
        array can't overwrite earlier rows.

    td_targets(critic, rows, gamma) -> (N,) float32
        The one-step target for every row of a Transitions: y = r + gamma * V(next_obs), with
        V(next_obs) counted as 0 where terminated is True. `critic` maps (N, obs_dim) observations
        to (N, 1) values. Nothing is recorded for autograd.

    td_errors(critic, rows, gamma) -> (N,) float32
        The grade for every push: delta = y - V(obs), with y from td_targets. Nothing is recorded
        for autograd.

    critic_loss(critic, rows, gamma) -> scalar tensor
        The mean over rows of (V(obs) - y)^2, with y from td_targets. The gradient flows into
        V(obs) only: y is a constant, even though the critic computed it.

    train_actor_critic(env, actor, critic, actor_optimizer, critic_optimizer, iterations,
                       batch_episodes, seed, gamma=0.99, critic_steps=1,
                       bootstrap_at_time_limit=True, on_iteration=None) -> list of lists of floats
        One-step actor-critic. Makes one torch.Generator seeded with `seed` for all the action
        draws, and seeds only the very first reset of the run. Each iteration:
            1. plays batch_episodes episodes with play_transitions and the actor as it is;
            2. grades every row of them with td_errors, with the critic as it is before this
               iteration's critic steps;
            3. makes exactly one actor_optimizer update on pg_loss(actor(obs), actions, deltas);
            4. makes exactly critic_steps critic_optimizer updates, each on critic_loss over every
               row of the batch, so each step's targets come from the critic as it is at that step;
            5. throws the episodes away: the next iteration plays new ones.
        actor_optimizer holds the actor's parameters and critic_optimizer the critic's; neither
        loss sends any gradient into the other network. With bootstrap_at_time_limit=False, the
        last row of every episode counts as terminated, so an episode cut off by the time limit is
        graded as if it had failed at its last step; the other rows are left as they were. If
        on_iteration is given, it's called once per iteration, after the updates, as
        on_iteration(iteration, episodes, deltas): the iteration counted from 0, the list of that
        iteration's Transitions as they were graded, and the (N,) deltas of step 2. Returns, per
        iteration, the list of its episodes' total rewards as Python floats.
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
import rl.policy_gradient.actor_critic as ac


# ---------------------------------------------------------------- helpers

class ScriptedEnv:
    """Episode k lasts lengths[k] steps and ends the way ends[k] says ("terminated" or "truncated").

    The observation is [episode, step, 10 * episode + step, 0.25], written into ONE array that is
    overwritten in place on every reset and step. The reward for the step taken at step t is
    0.5 + t. Remembers the seed of every reset, and raises if step() is called after an episode
    has ended or reset() for more episodes than were scripted.
    """

    def __init__(self, lengths, ends=None):
        self.lengths = lengths
        self.ends = ends or ["terminated"] * len(lengths)
        self.buf = np.zeros(4, dtype=np.float32)
        self.resets = []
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
        reward = 0.5 + self.t
        self.t += 1
        end = self.t == self.lengths[self.ep]
        self.over = end
        self._write()
        return self.buf, reward, end and self.ends[self.ep] == "terminated", end and self.ends[self.ep] == "truncated", {}


def scripted_return(length):
    return sum(0.5 + t for t in range(length))


class ParityNet(nn.Module):
    """Logits that make action (obs[2] mod 2) all but certain, so the drawn action is predictable."""

    def forward(self, x):
        a = torch.remainder(x[:, 2].round(), 2).long()
        return 40.0 * F.one_hot(a, 2).float() - 20.0


class Logits(nn.Module):
    """One parameter, the logits, shared by every row whatever the input."""

    def __init__(self, z):
        super().__init__()
        self.z = nn.Parameter(torch.tensor(z, dtype=torch.float32))

    def forward(self, x):
        return self.z.expand(x.shape[0], -1)


class FirstFeature(nn.Module):
    """A critic with one parameter: V(s) = w * s[0], as an (N, 1) column."""

    def __init__(self, w=1.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(w, dtype=torch.float32))

    def forward(self, x):
        return self.w * x[:, :1]


class Zero(nn.Module):
    """A critic that says 0 everywhere, like a fresh one, but still has a parameter."""

    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return 0.0 * x[:, :1] + 0.0 * self.b


def rows(s0, rewards, next_s0, terminated, actions=None):
    """A Transitions whose observations are [s0, 0, 0, 0], so FirstFeature reads s0 straight off."""
    n = len(s0)
    obs = torch.zeros(n, 4)
    obs[:, 0] = torch.tensor(s0, dtype=torch.float32)
    nxt = torch.zeros(n, 4)
    nxt[:, 0] = torch.tensor(next_s0, dtype=torch.float32)
    return ac.Transitions(obs=obs,
                          actions=torch.tensor(actions or [0] * n, dtype=torch.int64),
                          rewards=torch.tensor(rewards, dtype=torch.float32),
                          next_obs=nxt,
                          terminated=torch.tensor(terminated, dtype=torch.bool))


# The hand example, gamma = 0.9 and V(s) = s[0]:
#   row 0: V(s) = 2, r = 1, V(s') = 3, the episode goes on      y = 1 + 0.9 * 3 = 3.7    delta = 1.7
#   row 1: V(s) = 3, r = 1, the pole fell here                  y = 1                    delta = -2
#   row 2: V(s) = 4, r = 1, V(s') = 10, cut off by the clock    y = 1 + 0.9 * 10 = 10    delta = 6
HAND = dict(s0=[2.0, 3.0, 4.0], rewards=[1.0, 1.0, 1.0], next_s0=[3.0, 5.0, 10.0],
            terminated=[False, True, False])


def ref_targets(critic, r, gamma):
    """The targets written out in the test, independent of td_targets."""
    with torch.no_grad():
        return r.rewards + gamma * (1.0 - r.terminated.float()) * critic(r.next_obs)[:, 0]


def ref_critic_loss(critic, r, gamma):
    return ((critic(r.obs)[:, 0] - ref_targets(critic, r, gamma)) ** 2).mean()


def cat(episodes):
    return ac.Transitions(*[torch.cat(field) for field in zip(*episodes)])


def flat_grad(net, loss):
    g = torch.autograd.grad(loss, list(net.parameters()))
    return torch.cat([x.reshape(-1) for x in g])


def flat(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])


# ---------------------------------------------------------------- play_transitions

def test_play_transitions_returns_the_five_fields_in_order():
    assert ac.Transitions._fields == ("obs", "actions", "rewards", "next_obs", "terminated")

def test_play_transitions_rows_line_up():
    env = ScriptedEnv([3])
    t = ac.play_transitions(env, ParityNet(), torch.Generator().manual_seed(0))
    assert t.obs[:, 1].tolist() == [0, 1, 2]       # the step each action was drawn at
    assert t.next_obs[:, 1].tolist() == [1, 2, 3]  # the step it led to
    assert t.rewards.tolist() == [0.5, 1.5, 2.5]   # paid for the action in the same row
    assert t.actions.tolist() == [0, 1, 0]         # ParityNet pushes (10 * episode + step) mod 2


def test_play_transitions_terminated_only_where_the_episode_failed():
    t = ac.play_transitions(ScriptedEnv([4]), ParityNet(), torch.Generator().manual_seed(0))
    assert t.terminated.tolist() == [False, False, False, True]


def test_play_transitions_a_time_limit_is_not_terminated():
    env = ScriptedEnv([3], ["truncated"])
    t = ac.play_transitions(env, ParityNet(), torch.Generator().manual_seed(0))
    assert len(t.actions) == 3  # it still stops there
    assert t.terminated.tolist() == [False, False, False]
    assert t.next_obs[-1].tolist() == [0.0, 3.0, 3.0, 0.25]  # the observation it was cut off on


def test_play_transitions_shapes_and_dtypes():
    t = ac.play_transitions(ScriptedEnv([5]), ParityNet(), torch.Generator().manual_seed(0))
    assert isinstance(t, ac.Transitions)
    assert t.obs.shape == (5, 4) and t.obs.dtype == torch.float32
    assert t.next_obs.shape == (5, 4) and t.next_obs.dtype == torch.float32
    assert t.actions.shape == (5,) and t.actions.dtype == torch.int64
    assert t.rewards.shape == (5,) and t.rewards.dtype == torch.float32
    assert t.terminated.shape == (5,) and t.terminated.dtype == torch.bool


def test_play_transitions_keeps_a_copy_of_every_observation():
    # ScriptedEnv writes every observation into the same array
    t = ac.play_transitions(ScriptedEnv([3]), ParityNet(), torch.Generator().manual_seed(0))
    assert t.obs[:, 1].tolist() == [0, 1, 2]
    assert t.next_obs[:, 1].tolist() == [1, 2, 3]
    assert torch.equal(t.next_obs[:-1], t.obs[1:])


def test_play_transitions_resets_once_with_the_seed():
    env = ScriptedEnv([2, 2])
    ac.play_transitions(env, ParityNet(), torch.Generator().manual_seed(0), seed=7)
    ac.play_transitions(env, ParityNet(), torch.Generator().manual_seed(0))
    assert env.resets == [7, None]


def test_play_transitions_draws_exactly_like_play_episode():
    torch.manual_seed(0)
    net = QNet(4, 2)
    t = ac.play_transitions(gym.make("CartPole-v1"), net, torch.Generator().manual_seed(3), seed=11)
    e = pg.play_episode(gym.make("CartPole-v1"), net, torch.Generator().manual_seed(3), seed=11)
    assert torch.equal(t.obs, e.obs)
    assert torch.equal(t.actions, e.actions)
    assert torch.equal(t.rewards, e.rewards)


def test_play_transitions_on_cartpole_next_obs_follows_obs():
    torch.manual_seed(0)
    t = ac.play_transitions(gym.make("CartPole-v1"), QNet(4, 2), torch.Generator().manual_seed(1), seed=2)
    assert torch.equal(t.next_obs[:-1], t.obs[1:])
    assert t.terminated[:-1].tolist() == [False] * (len(t.actions) - 1)
    assert bool(t.terminated[-1])  # a random policy drops the pole long before step 500


def test_play_transitions_on_cartpole_cut_off_by_the_clock():
    # 5 steps is too short for the pole to fall, so this episode always ends on the time limit
    env = gym.make("CartPole-v1", max_episode_steps=5)
    torch.manual_seed(0)
    t = ac.play_transitions(env, QNet(4, 2), torch.Generator().manual_seed(1), seed=2)
    assert len(t.actions) == 5
    assert not t.terminated.any()


# ---------------------------------------------------------------- td_targets

def test_td_targets_by_hand():
    y = ac.td_targets(FirstFeature(1.0), rows(**HAND), gamma=0.9)
    assert y.shape == (3,) and y.dtype == torch.float32
    assert y.tolist() == pytest.approx([3.7, 1.0, 10.0])


def test_td_targets_with_a_critic_that_says_zero_are_the_rewards():
    r = rows(s0=[1.0, 2.0, 3.0], rewards=[1.0, 0.5, -2.0], next_s0=[2.0, 3.0, 4.0],
             terminated=[False, False, True])
    assert ac.td_targets(Zero(), r, gamma=0.99).tolist() == pytest.approx([1.0, 0.5, -2.0])


def test_td_targets_gamma_zero_is_the_reward_alone():
    assert ac.td_targets(FirstFeature(1.0), rows(**HAND), gamma=0.0).tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_td_targets_record_nothing_for_autograd():
    critic = FirstFeature(1.0)
    y = ac.td_targets(critic, rows(**HAND), gamma=0.9)
    assert not y.requires_grad
    assert critic.w.grad is None


def test_td_targets_ignore_the_next_state_where_the_episode_failed():
    a = ac.td_targets(FirstFeature(1.0), rows(**HAND), gamma=0.9)
    changed = dict(HAND, next_s0=[3.0, 500.0, 10.0])  # only row 1's next state, where the pole fell
    b = ac.td_targets(FirstFeature(1.0), rows(**changed), gamma=0.9)
    assert torch.equal(a, b)


# ---------------------------------------------------------------- td_errors

def test_td_errors_by_hand():
    d = ac.td_errors(FirstFeature(1.0), rows(**HAND), gamma=0.9)
    assert d.shape == (3,) and d.dtype == torch.float32
    assert d.tolist() == pytest.approx([1.7, -2.0, 6.0])


def test_td_errors_with_a_fresh_critic_grade_every_push_by_its_reward():
    # a critic that says 0 everywhere gives every push delta = r, the last push before a fall included
    r = rows(s0=[0.1, 0.2, 0.3, 0.4], rewards=[1.0, 1.0, 1.0, 1.0], next_s0=[0.2, 0.3, 0.4, 0.5],
             terminated=[False, False, False, True])
    assert ac.td_errors(Zero(), r, gamma=0.99).tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])


def test_td_errors_record_nothing_for_autograd():
    critic = FirstFeature(2.0)
    d = ac.td_errors(critic, rows(**HAND), gamma=0.9)
    assert not d.requires_grad
    assert critic.w.grad is None and critic.w.item() == 2.0


def test_td_errors_on_a_real_network_match_the_formula():
    torch.manual_seed(0)
    critic = QNet(4, 1)
    r = ac.Transitions(obs=torch.randn(6, 4), actions=torch.zeros(6, dtype=torch.int64),
                       rewards=torch.randn(6), next_obs=torch.randn(6, 4),
                       terminated=torch.tensor([False, True, False, False, True, False]))
    with torch.no_grad():
        expected = ref_targets(critic, r, 0.95) - critic(r.obs)[:, 0]
    assert torch.allclose(ac.td_errors(critic, r, 0.95), expected, atol=1e-6)


# ---------------------------------------------------------------- critic_loss

def test_critic_loss_by_hand():
    # (2 - 3.7)^2, (3 - 1)^2, (4 - 10)^2 -> 2.89, 4, 36, mean 14.2967
    loss = ac.critic_loss(FirstFeature(1.0), rows(**HAND), gamma=0.9)
    assert loss.shape == ()
    assert loss.item() == pytest.approx((2.89 + 4.0 + 36.0) / 3, rel=1e-5)


def test_critic_loss_gradient_flows_through_v_of_s_only():
    # with y held constant: d/dw mean((w s - y)^2) = 2 mean((w s - y) s) = 2/3 (-1.7*2 + 2*3 - 6*4) = -14.2667.
    # If the gradient also went through V(s') inside y, it would be +24.79 instead.
    critic = FirstFeature(1.0)
    ac.critic_loss(critic, rows(**HAND), gamma=0.9).backward()
    assert critic.w.grad.item() == pytest.approx(2 / 3 * (-1.7 * 2 + 2 * 3 - 6 * 4), rel=1e-5)


def test_critic_loss_on_a_real_network_matches_the_formula():
    torch.manual_seed(1)
    critic = QNet(4, 1)
    r = ac.Transitions(obs=torch.randn(8, 4), actions=torch.zeros(8, dtype=torch.int64),
                       rewards=torch.randn(8), next_obs=torch.randn(8, 4),
                       terminated=torch.tensor([False] * 5 + [True] * 3))
    got = flat_grad(critic, ac.critic_loss(critic, r, 0.9))
    expected = flat_grad(critic, ref_critic_loss(critic, r, 0.9))
    assert torch.allclose(got, expected, atol=1e-6)
    assert ac.critic_loss(critic, r, 0.9).item() == pytest.approx(ref_critic_loss(critic, r, 0.9).item(), rel=1e-6)


# ---------------------------------------------------------------- train_actor_critic

def make_pair(seed=0):
    torch.manual_seed(seed)
    return Logits([0.2, -0.1]), nn.Linear(4, 1)


def test_train_returns_each_batchs_totals_and_plays_fresh_episodes():
    env = ScriptedEnv([2, 3, 1, 2], ["terminated", "truncated", "terminated", "truncated"])
    actor, critic = make_pair()
    h = ac.train_actor_critic(env, actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                              torch.optim.SGD(critic.parameters(), lr=1e-3), 2, 2, seed=5)
    assert h == [[scripted_return(2), scripted_return(3)], [scripted_return(1), scripted_return(2)]]
    assert all(isinstance(x, float) for it in h for x in it)


def test_train_seeds_only_the_first_reset():
    env = ScriptedEnv([2, 3, 1, 2])
    actor, critic = make_pair()
    ac.train_actor_critic(env, actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=1e-3), 2, 2, seed=5)
    assert env.resets == [5, None, None, None]


def test_train_each_actor_update_uses_deltas_from_the_critic_before_it_learns():
    # plain SGD on both, two iterations: every actor update must be minus lr times the gradient of
    # pg_loss at the actor that played the batch, with every push graded by the critic as it was
    # when the batch was played, before that iteration's critic step
    env = ScriptedEnv([2, 3, 1, 2], ["terminated", "truncated", "terminated", "truncated"])
    actor, critic = make_pair(1)
    actors, critics, seen = [copy.deepcopy(actor)], [copy.deepcopy(critic)], []

    def on_iteration(i, episodes, deltas):
        seen.append((episodes, deltas.clone()))
        actors.append(copy.deepcopy(actor))
        critics.append(copy.deepcopy(critic))

    ac.train_actor_critic(env, actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=1e-3), 2, 2, seed=0, gamma=0.9,
                          on_iteration=on_iteration)
    assert len(seen) == 2
    for i, (episodes, deltas) in enumerate(seen):
        r = cat(episodes)
        with torch.no_grad():
            expected = ref_targets(critics[i], r, 0.9) - critics[i](r.obs)[:, 0]
        assert torch.allclose(deltas, expected, atol=1e-6)
        g = flat_grad(actors[i], pg.pg_loss(actors[i](r.obs), r.actions, expected))
        assert torch.allclose(flat(actors[i + 1]), flat(actors[i]) - 0.1 * g, atol=1e-6)


def test_train_critic_takes_critic_steps_steps_with_fresh_targets_each_time():
    env = ScriptedEnv([3, 2], ["terminated", "truncated"])
    actor, critic = make_pair(2)
    before, seen = copy.deepcopy(critic), []
    ac.train_actor_critic(env, actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=2e-3), 1, 2, seed=0, gamma=0.9,
                          critic_steps=3, on_iteration=lambda i, eps, d: seen.extend(eps))
    r = cat(seen)
    opt = torch.optim.SGD(before.parameters(), lr=2e-3)
    for _ in range(3):
        opt.zero_grad()
        ref_critic_loss(before, r, 0.9).backward()  # targets recomputed from the critic as it is now
        opt.step()
    assert torch.allclose(flat(critic), flat(before), atol=1e-6)


def test_train_with_no_critic_steps_leaves_the_critic_untouched():
    # the actor's loss must send nothing into the critic, not even a .grad
    env = ScriptedEnv([3, 2, 2, 4])
    actor, critic = make_pair(3)
    before = copy.deepcopy(critic)
    ac.train_actor_critic(env, actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=1e-3), 2, 2, seed=0, critic_steps=0)
    assert torch.equal(flat(critic), flat(before))
    assert all(p.grad is None for p in critic.parameters())


def test_train_each_optimizer_moves_only_its_own_network():
    def run(actor_lr, critic_lr):
        actor, critic = make_pair(4)
        a0, c0 = flat(actor), flat(critic)
        ac.train_actor_critic(ScriptedEnv([3, 2]), actor, critic, torch.optim.SGD(actor.parameters(), lr=actor_lr),
                              torch.optim.SGD(critic.parameters(), lr=critic_lr), 1, 2, seed=0)
        return torch.equal(flat(actor), a0), torch.equal(flat(critic), c0)

    assert run(actor_lr=0.0, critic_lr=1e-3) == (True, False)
    assert run(actor_lr=0.1, critic_lr=0.0) == (False, True)


def test_train_bootstraps_through_the_time_limit_by_default():
    # one episode, cut off after 3 steps; a critic that reads obs[1] (the step) and never moves.
    # The last push: r = 2.5, V(s) = 2, V(s') = 3 -> delta = 2.5 + 0.9 * 3 - 2 = 3.2
    critic = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        critic.weight.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    actor = Logits([0.0, 0.0])
    seen = []
    ac.train_actor_critic(ScriptedEnv([3], ["truncated"]), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=0.0), 1, 1, seed=0, gamma=0.9,
                          on_iteration=lambda i, eps, d: seen.append((eps, d.clone())))
    (eps, d), = seen
    assert d.tolist() == pytest.approx([0.5 + 0.9 * 1 - 0, 1.5 + 0.9 * 2 - 1, 2.5 + 0.9 * 3 - 2])
    assert eps[0].terminated.tolist() == [False, False, False]


def test_train_without_bootstrapping_treats_the_time_limit_as_a_failure():
    # same episode: now the last push is graded as if the pole fell there, delta = 2.5 - 2 = 0.5,
    # and only the last row is marked as an ending
    critic = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        critic.weight.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    actor = Logits([0.0, 0.0])
    seen = []
    ac.train_actor_critic(ScriptedEnv([3], ["truncated"]), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=0.0), 1, 1, seed=0, gamma=0.9,
                          bootstrap_at_time_limit=False,
                          on_iteration=lambda i, eps, d: seen.append((eps, d.clone())))
    (eps, d), = seen
    assert d.tolist() == pytest.approx([0.5 + 0.9 * 1 - 0, 1.5 + 0.9 * 2 - 1, 2.5 - 2])
    assert eps[0].terminated.tolist() == [False, False, True]


def test_train_discounts_with_0_99_by_default():
    critic = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        critic.weight.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    actor = Logits([0.0, 0.0])
    seen = []
    ac.train_actor_critic(ScriptedEnv([3], ["truncated"]), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=0.0), 1, 1, seed=0,
                          on_iteration=lambda i, eps, d: seen.append(d.clone()))
    assert seen[0].tolist() == pytest.approx([0.5 + 0.99 * 1 - 0, 1.5 + 0.99 * 2 - 1, 2.5 + 0.99 * 3 - 2])


def test_train_the_time_limit_switch_leaves_failed_episodes_alone():
    def deltas(bootstrap):
        actor, critic = make_pair(5)
        seen = []
        ac.train_actor_critic(ScriptedEnv([3, 2]), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                              torch.optim.SGD(critic.parameters(), lr=1e-3), 1, 2, seed=0,
                              bootstrap_at_time_limit=bootstrap, on_iteration=lambda i, eps, d: seen.append(d))
        return seen[0]

    assert torch.equal(deltas(True), deltas(False))


def test_train_on_iteration_once_per_iteration_with_every_rows_delta():
    env = ScriptedEnv([2, 3, 1, 2, 4, 1])
    actor, critic = make_pair()
    calls = []
    ac.train_actor_critic(env, actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=1e-3), 3, 2, seed=0,
                          on_iteration=lambda i, eps, d: calls.append((i, len(eps), d.shape)))
    assert calls == [(0, 2, (5,)), (1, 2, (3,)), (2, 2, (5,))]


def test_train_draws_every_action_from_one_generator():
    # with the actor frozen, actor-critic draws exactly what REINFORCE draws from the same seed
    def frozen():
        torch.manual_seed(6)
        return QNet(4, 2)

    a, critic = frozen(), QNet(4, 1)
    h_ac = ac.train_actor_critic(gym.make("CartPole-v1"), a, critic, torch.optim.SGD(a.parameters(), lr=0.0),
                                 torch.optim.Adam(critic.parameters(), lr=1e-2), 3, 2, seed=9)
    b = frozen()
    h_pg = pg.train_reinforce(gym.make("CartPole-v1"), b, torch.optim.SGD(b.parameters(), lr=0.0), 3, 2, seed=9)
    assert h_ac == h_pg


def test_train_first_batch_matches_reinforce_from_the_same_seed():
    torch.manual_seed(0)
    a = QNet(4, 2)
    b = copy.deepcopy(a)
    critic = QNet(4, 1)
    h_ac = ac.train_actor_critic(gym.make("CartPole-v1"), a, critic, torch.optim.Adam(a.parameters(), lr=1e-2),
                                 torch.optim.Adam(critic.parameters(), lr=1e-2), 1, 3, seed=4)
    h_pg = pg.train_reinforce(gym.make("CartPole-v1"), b, torch.optim.Adam(b.parameters(), lr=1e-2), 1, 3, seed=4)
    assert h_ac == h_pg


def test_train_on_cartpole_repeats_exactly():
    def run():
        torch.manual_seed(0)
        actor, critic = QNet(4, 2), QNet(4, 1)
        h = ac.train_actor_critic(gym.make("CartPole-v1"), actor, critic,
                                  torch.optim.Adam(actor.parameters(), lr=1e-2),
                                  torch.optim.Adam(critic.parameters(), lr=1e-2), 3, 2, seed=1, critic_steps=2)
        return h, flat(actor), flat(critic)

    (h1, a1, c1), (h2, a2, c2) = run(), run()
    assert h1 == h2 and torch.equal(a1, a2) and torch.equal(c1, c2)
    assert len(h1) == 3 and all(len(it) == 2 for it in h1)
