"""Tests for generalized advantage estimation (GAE): grading every push with a sum of the TD errors
from there to the end of its episode, each one shrunk by (gamma * lam) per step, and training the
actor on those grades while the critic learns exactly as in one-step actor-critic.

Covers rl/policy_gradient/gae.py and train_actor_critic's lam:
    episode_ends, gae, train_actor_critic(..., lam=...)

    uv run pytest rl/policy_gradient/test_gae.py -k episode_ends
    uv run pytest rl/policy_gradient/test_gae.py -k gae_
    uv run pytest rl/policy_gradient/test_gae.py -k train

(`-k gae` on its own would pick every test, because the file's name holds it too.)

The contract
------------
    episode_ends(episodes) -> (N,) bool
        For a list of one or more Transitions, one per episode, in order: True at the last row of
        every episode, whatever ended it (the pole fell, or the clock cut it off), False everywhere
        else. N is the total number of rows, the same rows torch.cat would give field by field.
        Only the episodes' lengths matter; their terminated flags are not read.

    gae(deltas, ends, gamma, lam) -> (N,) tensor
        deltas  (N,) float tensor: one TD error per row, episodes back to back
        ends    (N,) bool tensor: True at the last row of each episode
        For every row t, the sum of (gamma * lam)^l * deltas[t + l] for l = 0, 1, ... up to and
        including the last row of t's episode (the first row at or after t where ends is True).
        No row ever reads a delta from the next episode. Worked backwards in one pass:
            at a row where ends is True:   A[t] = deltas[t]
            anywhere else:                 A[t] = deltas[t] + gamma * lam * A[t + 1]
        Same dtype as deltas. Nothing is recorded for autograd, even if deltas carry a gradient.
        Leaves deltas and ends unchanged. An empty input gives an empty result. Raises ValueError
        if deltas and ends differ in length, or if the last row is not an end (every episode has
        to be finished).

        lam = 0 gives back the deltas: the one-step grade. lam = 1 gives the plain discounted sum
        of the deltas, which telescopes to the discounted return of the rest of the episode minus
        V(s), plus gamma^k times the critic's value of the state a cut-off episode stopped in.

    train_actor_critic(..., gamma=0.99, lam=0.0, ...)
        The same loop as before, with one change at step 2: every row's grade is
        gae(td_errors(critic, rows, gamma), episode_ends(episodes), gamma, lam), with the critic as
        it is before this iteration's critic steps. The actor's one step uses those grades as
        pg_loss's weights, and on_iteration receives them as its third argument. With lam=0, the
        default, everything is exactly as before. The critic's steps don't depend on lam: it still
        moves towards r + gamma * V(s').
"""

import copy

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from rl.dqn.q_net import QNet
import rl.policy_gradient.reinforce as pg
import rl.policy_gradient.actor_critic as ac
import rl.policy_gradient.gae as ge


# ---------------------------------------------------------------- helpers

class ScriptedEnv:
    """Episode k lasts lengths[k] steps and ends the way ends[k] says ("terminated" or "truncated").

    The observation is [episode, step, 10 * episode + step, 0.25], written into ONE array that is
    overwritten in place on every reset and step. The reward for the step taken at step t is
    0.5 + t.
    """

    def __init__(self, lengths, ends=None):
        self.lengths = lengths
        self.ends = ends or ["terminated"] * len(lengths)
        self.buf = np.zeros(4, dtype=np.float32)
        self.ep, self.t, self.over = -1, 0, True

    def _write(self):
        self.buf[:] = [self.ep, self.t, 10 * self.ep + self.t, 0.25]

    def reset(self, seed=None, options=None):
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


def step_critic():
    """A critic that reads the step out of ScriptedEnv's observation: V(s) = s[1]."""
    critic = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        critic.weight.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    return critic


def episode(T, terminated_at_end=True):
    """A Transitions of T rows with nothing in it but its length and how it ended."""
    terminated = torch.zeros(T, dtype=torch.bool)
    terminated[-1] = terminated_at_end
    return ac.Transitions(obs=torch.zeros(T, 4), actions=torch.zeros(T, dtype=torch.int64),
                          rewards=torch.ones(T), next_obs=torch.zeros(T, 4), terminated=terminated)


def ref_gae(deltas, ends, gamma, lam):
    """The sum written out, one row at a time, independent of gae's backward pass."""
    d, e = deltas.tolist(), ends.tolist()
    out = []
    for t in range(len(d)):
        total, k = 0.0, 0
        while True:
            total += (gamma * lam) ** k * d[t + k]
            if e[t + k]:
                break
            k += 1
        out.append(total)
    return torch.tensor(out, dtype=deltas.dtype)


def ref_ends(episodes):
    return torch.cat([torch.arange(len(e.actions)) == len(e.actions) - 1 for e in episodes])


def ref_deltas(critic, r, gamma):
    with torch.no_grad():
        nxt = critic(r.next_obs)[:, 0] * (1.0 - r.terminated.float())
        return r.rewards + gamma * nxt - critic(r.obs)[:, 0]


def cat(episodes):
    return ac.Transitions(*[torch.cat(field) for field in zip(*episodes)])


def flat_grad(net, loss):
    g = torch.autograd.grad(loss, list(net.parameters()))
    return torch.cat([x.reshape(-1) for x in g])


def flat(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])


def make_pair(seed=0):
    torch.manual_seed(seed)
    return Logits([0.2, -0.1]), nn.Linear(4, 1)


# The hand example: gamma = 0.9, three pushes, r = 1 each, the pole falls after the third.
# The critic says V(s0) = 2, V(s1) = 3, V(s2) = 4, so
#   delta0 = 1 + 0.9 * 3 - 2 = 1.7    delta1 = 1 + 0.9 * 4 - 3 = 1.6    delta2 = 1 + 0 - 4 = -3
#                  push 0    push 1   push 2
#   lam = 0        1.7       1.6      -3
#   lam = 0.5      1.8125    0.25     -3        gamma * lam = 0.45
#   lam = 1        0.71      -1.1     -3        = discounted return minus V(s): 2.71 - 2, 1.9 - 3, 1 - 4
HAND_DELTAS = [1.7, 1.6, -3.0]
HAND_ENDS = [False, False, True]


def hand(lam):
    return ge.gae(torch.tensor(HAND_DELTAS), torch.tensor(HAND_ENDS), 0.9, lam)


# ---------------------------------------------------------------- episode_ends

def test_episode_ends_marks_the_last_row_of_each_episode():
    ends = ge.episode_ends([episode(3), episode(1), episode(2)])
    assert ends.tolist() == [False, False, True, True, False, True]


def test_episode_ends_marks_a_cut_off_episode_too():
    # the flags say "not terminated" everywhere; the episodes still end where they end
    ends = ge.episode_ends([episode(2, terminated_at_end=False), episode(3, terminated_at_end=False)])
    assert ends.tolist() == [False, True, False, False, True]


def test_episode_ends_shape_and_dtype_match_the_rows():
    eps = [episode(4), episode(2, terminated_at_end=False), episode(5)]
    ends = ge.episode_ends(eps)
    assert ends.dtype == torch.bool
    assert ends.shape == (len(cat(eps).actions),)
    assert torch.equal(ends, ref_ends(eps))


# ---------------------------------------------------------------- gae

def test_gae_by_hand_lambda_0_is_the_deltas():
    assert hand(0.0).tolist() == pytest.approx([1.7, 1.6, -3.0])


def test_gae_by_hand_lambda_half():
    assert hand(0.5).tolist() == pytest.approx([1.8125, 0.25, -3.0])


def test_gae_by_hand_lambda_1_is_return_minus_value():
    assert hand(1.0).tolist() == pytest.approx([0.71, -1.1, -3.0])


def test_gae_hand_example_from_the_critic():
    # the same three pushes, starting from rewards and a critic that reads V(s) = s[0]
    obs = torch.zeros(3, 4)
    obs[:, 0] = torch.tensor([2.0, 3.0, 4.0])
    nxt = torch.zeros(3, 4)
    nxt[:, 0] = torch.tensor([3.0, 4.0, 99.0])  # the state after a fall is never read
    rows = ac.Transitions(obs=obs, actions=torch.zeros(3, dtype=torch.int64), rewards=torch.ones(3),
                          next_obs=nxt, terminated=torch.tensor(HAND_ENDS))
    deltas = ac.td_errors(FirstFeature(1.0), rows, 0.9)
    a = ge.gae(deltas, ge.episode_ends([rows]), 0.9, 0.5)
    assert a.tolist() == pytest.approx([1.8125, 0.25, -3.0])


def test_gae_lambda_0_returns_the_deltas_exactly():
    torch.manual_seed(0)
    deltas = torch.randn(12)
    ends = torch.tensor([False, False, True, False, True, True, False, False, False, False, False, True])
    assert torch.equal(ge.gae(deltas, ends, 0.99, 0.0), deltas)


def test_gae_lambda_1_is_discounted_return_minus_value():
    # one episode that ended in a fall, built from rewards and values, then turned into deltas
    torch.manual_seed(1)
    gamma, T = 0.95, 7
    r, v = torch.rand(T) * 2, torch.randn(T)
    v_next = torch.cat([v[1:], torch.zeros(1)])  # V after the fall is 0
    deltas = r + gamma * v_next - v
    ends = torch.zeros(T, dtype=torch.bool)
    ends[-1] = True
    a = ge.gae(deltas, ends, gamma, 1.0)
    returns = torch.tensor([sum(gamma ** k * r[t + k].item() for k in range(T - t)) for t in range(T)])
    assert torch.allclose(a, returns - v, atol=1e-5)


def test_gae_lambda_1_bootstraps_at_a_cut_off():
    # the same, but the clock cut the episode off in a state the critic values at 5
    gamma = 0.9
    r, v = torch.tensor([1.0, 1.0, 1.0]), torch.tensor([2.0, 3.0, 4.0])
    deltas = r + gamma * torch.tensor([3.0, 4.0, 5.0]) - v
    a = ge.gae(deltas, torch.tensor([False, False, True]), gamma, 1.0)
    # push 0: 1 + 0.9 + 0.81 + 0.729 * 5 - 2
    assert a.tolist() == pytest.approx([1 + 0.9 + 0.81 + 0.729 * 5 - 2, 1 + 0.9 + 0.81 * 5 - 3, 1 + 0.9 * 5 - 4])


def test_gae_restarts_at_every_episode_end():
    # the hand episode, then a second one: deltas 2.0 and 0.5. Nothing of the second may reach the first.
    deltas = torch.tensor(HAND_DELTAS + [2.0, 0.5])
    ends = torch.tensor(HAND_ENDS + [False, True])
    a = ge.gae(deltas, ends, 0.9, 0.5)
    assert a.tolist() == pytest.approx([1.8125, 0.25, -3.0, 2.0 + 0.45 * 0.5, 0.5])


def test_gae_back_to_back_equals_one_episode_at_a_time():
    torch.manual_seed(2)
    lengths = [5, 1, 3, 8]
    deltas = torch.randn(sum(lengths))
    ends = ref_ends([episode(T) for T in lengths])
    together = ge.gae(deltas, ends, 0.97, 0.8)
    alone, start = [], 0
    for T in lengths:
        e = torch.zeros(T, dtype=torch.bool)
        e[-1] = True
        alone.append(ge.gae(deltas[start:start + T], e, 0.97, 0.8))
        start += T
    assert torch.allclose(together, torch.cat(alone), atol=1e-6)


def test_gae_matches_the_sum_written_out():
    torch.manual_seed(3)
    lengths = [4, 2, 9, 1, 6]
    deltas = torch.randn(sum(lengths))
    ends = ref_ends([episode(T) for T in lengths])
    for gamma, lam in [(0.99, 0.95), (0.9, 0.5), (0.5, 0.8), (1.0, 1.0), (0.99, 0.0)]:
        assert torch.allclose(ge.gae(deltas, ends, gamma, lam), ref_gae(deltas, ends, gamma, lam), atol=1e-5)


def test_gae_only_gamma_times_lambda_matters():
    torch.manual_seed(4)
    deltas = torch.randn(6)
    ends = torch.tensor([False, False, False, True, False, True])
    assert torch.allclose(ge.gae(deltas, ends, 0.9, 1.0), ge.gae(deltas, ends, 1.0, 0.9), atol=1e-6)
    assert torch.allclose(ge.gae(deltas, ends, 0.8, 0.5), ge.gae(deltas, ends, 0.5, 0.8), atol=1e-6)


def test_gae_one_row_episodes_get_their_own_delta():
    deltas = torch.tensor([0.3, -1.0, 2.0])
    assert torch.equal(ge.gae(deltas, torch.tensor([True, True, True]), 0.99, 0.95), deltas)


def test_gae_long_episode():
    # a full 500-step CartPole episode's worth of rows, cut off by the clock
    torch.manual_seed(5)
    deltas = torch.randn(500) * 0.1
    ends = torch.zeros(500, dtype=torch.bool)
    ends[-1] = True
    assert torch.allclose(ge.gae(deltas, ends, 0.99, 0.95), ref_gae(deltas, ends, 0.99, 0.95), atol=1e-5)


def test_gae_shape_dtype_and_no_gradient():
    deltas = torch.tensor(HAND_DELTAS, requires_grad=True)
    a = ge.gae(deltas, torch.tensor(HAND_ENDS), 0.9, 0.5)
    assert a.shape == (3,) and a.dtype == torch.float32
    assert not a.requires_grad


def test_gae_leaves_its_inputs_alone():
    deltas, ends = torch.tensor(HAND_DELTAS), torch.tensor(HAND_ENDS)
    d0, e0 = deltas.clone(), ends.clone()
    a = ge.gae(deltas, ends, 0.9, 1.0)
    assert torch.equal(deltas, d0) and torch.equal(ends, e0)
    a += 100.0  # the result is a tensor of its own, not a view of the deltas
    assert torch.equal(deltas, d0)


def test_gae_empty_is_empty():
    a = ge.gae(torch.zeros(0), torch.zeros(0, dtype=torch.bool), 0.99, 0.95)
    assert a.shape == (0,)


def test_gae_raises_if_the_last_row_is_not_an_end():
    with pytest.raises(ValueError):
        ge.gae(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([False, True, False]), 0.99, 0.95)


def test_gae_raises_if_the_lengths_differ():
    with pytest.raises(ValueError):
        ge.gae(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([False, True]), 0.99, 0.95)


# ---------------------------------------------------------------- train_actor_critic with lam

def test_train_lam_0_is_one_step_actor_critic():
    def run(**kwargs):
        actor, critic = make_pair(1)
        h = ac.train_actor_critic(ScriptedEnv([2, 3, 1, 2], ["terminated", "truncated", "terminated", "truncated"]),
                                  actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                                  torch.optim.SGD(critic.parameters(), lr=1e-3), 2, 2, seed=0, gamma=0.9, **kwargs)
        return h, flat(actor), flat(critic)

    (h1, a1, c1), (h2, a2, c2) = run(), run(lam=0.0)
    assert h1 == h2 and torch.equal(a1, a2) and torch.equal(c1, c2)


def test_train_each_actor_update_uses_lambda_grades_from_the_critic_before_it_learns():
    # plain SGD on both, two iterations: every actor update must be minus lr times the gradient of
    # pg_loss with the lambda-weighted sums of the deltas from the critic as it was when the batch
    # was played, restarted at every episode's end
    env = ScriptedEnv([2, 3, 1, 2], ["terminated", "truncated", "terminated", "truncated"])
    actor, critic = make_pair(2)
    actors, critics, seen = [copy.deepcopy(actor)], [copy.deepcopy(critic)], []

    def on_iteration(i, episodes, grades):
        seen.append((episodes, grades.clone()))
        actors.append(copy.deepcopy(actor))
        critics.append(copy.deepcopy(critic))

    ac.train_actor_critic(env, actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=1e-3), 2, 2, seed=0, gamma=0.9, lam=0.7,
                          on_iteration=on_iteration)
    assert len(seen) == 2
    for i, (episodes, grades) in enumerate(seen):
        r = cat(episodes)
        expected = ref_gae(ref_deltas(critics[i], r, 0.9), ref_ends(episodes), 0.9, 0.7)
        assert torch.allclose(grades, expected, atol=1e-5)
        g = flat_grad(actors[i], pg.pg_loss(actors[i](r.obs), r.actions, expected))
        assert torch.allclose(flat(actors[i + 1]), flat(actors[i]) - 0.1 * g, atol=1e-5)


def test_train_restarts_the_grades_after_a_cut_off_episode():
    # episode 0 is cut off after 3 steps, episode 1 falls after 2; the critic reads V(s) = step.
    # episode 0: deltas 0.5 + 0.9 - 0 = 1.4, 1.5 + 1.8 - 1 = 2.3, 2.5 + 2.7 - 2 = 3.2 (bootstrapped)
    # episode 1: deltas 0.5 + 0.9 - 0 = 1.4, 1.5 + 0 - 1 = 0.5
    # lam = 0.5, gamma * lam = 0.45:
    #   episode 0: 1.4 + 0.45 * 3.74 = 3.083,  2.3 + 0.45 * 3.2 = 3.74,  3.2
    #   episode 1: 1.4 + 0.45 * 0.5 = 1.625,   0.5
    # Restarting only where terminated is True would add 0.45 * 1.625 to episode 0's last push.
    critic = step_critic()
    actor, seen = Logits([0.0, 0.0]), []
    ac.train_actor_critic(ScriptedEnv([3, 2], ["truncated", "terminated"]), actor, critic,
                          torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=0.0), 1, 2, seed=0, gamma=0.9, lam=0.5,
                          on_iteration=lambda i, eps, g: seen.append(g.clone()))
    assert seen[0].tolist() == pytest.approx([3.083, 3.74, 3.2, 1.625, 0.5])


def test_train_lam_with_the_time_limit_counted_as_a_fall():
    # one episode cut off after 3 steps, graded as if the pole fell at its last push:
    # deltas 1.4, 2.3, 2.5 - 2 = 0.5; lam = 0.5: 1.4 + 0.45 * 2.525 = 2.53625, 2.3 + 0.45 * 0.5 = 2.525, 0.5
    critic = step_critic()
    actor, seen = Logits([0.0, 0.0]), []
    ac.train_actor_critic(ScriptedEnv([3], ["truncated"]), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=0.0), 1, 1, seed=0, gamma=0.9, lam=0.5,
                          bootstrap_at_time_limit=False, on_iteration=lambda i, eps, g: seen.append(g.clone()))
    assert seen[0].tolist() == pytest.approx([2.53625, 2.525, 0.5])


def test_train_lam_1_grades_a_failed_episode_by_its_return_minus_value():
    # one episode that falls after 4 steps: rewards 0.5, 1.5, 2.5, 3.5, V(s) = step, gamma 0.9
    critic = step_critic()
    actor, seen = Logits([0.0, 0.0]), []
    ac.train_actor_critic(ScriptedEnv([4]), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                          torch.optim.SGD(critic.parameters(), lr=0.0), 1, 1, seed=0, gamma=0.9, lam=1.0,
                          on_iteration=lambda i, eps, g: seen.append(g.clone()))
    r = [0.5, 1.5, 2.5, 3.5]
    expected = [sum(0.9 ** k * r[t + k] for k in range(4 - t)) - t for t in range(4)]
    assert seen[0].tolist() == pytest.approx(expected)


def test_train_the_critic_learns_the_same_whatever_lam():
    # with the actor frozen, every lam plays the same episodes; the critic's steps must not change
    def critic_after(lam):
        torch.manual_seed(6)
        actor, critic = QNet(4, 2), QNet(4, 1)
        ac.train_actor_critic(gym.make("CartPole-v1"), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.0),
                              torch.optim.Adam(critic.parameters(), lr=1e-2), 2, 2, seed=3, critic_steps=3, lam=lam)
        return flat(critic)

    assert torch.equal(critic_after(0.0), critic_after(0.95))


def test_train_lam_changes_the_actors_step():
    def actor_after(lam):
        actor, critic = make_pair(7)
        ac.train_actor_critic(ScriptedEnv([4, 3]), actor, critic, torch.optim.SGD(actor.parameters(), lr=0.1),
                              torch.optim.SGD(critic.parameters(), lr=1e-3), 1, 2, seed=0, gamma=0.9, lam=lam)
        return flat(actor)

    assert not torch.allclose(actor_after(0.0), actor_after(0.9))


def test_train_on_cartpole_with_lam_repeats_exactly():
    def run():
        torch.manual_seed(0)
        actor, critic = QNet(4, 2), QNet(4, 1)
        h = ac.train_actor_critic(gym.make("CartPole-v1"), actor, critic,
                                  torch.optim.Adam(actor.parameters(), lr=1e-2),
                                  torch.optim.Adam(critic.parameters(), lr=1e-2), 3, 2, seed=1, critic_steps=2,
                                  lam=0.95)
        return h, flat(actor), flat(critic)

    (h1, a1, c1), (h2, a2, c2) = run(), run()
    assert h1 == h2 and torch.equal(a1, a2) and torch.equal(c1, c2)
    assert len(h1) == 3 and all(len(it) == 2 for it in h1)
