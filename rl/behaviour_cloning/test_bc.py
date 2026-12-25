"""Tests for behaviour cloning's pieces: recording an expert, splitting the recording by episode,
training a copy, and scoring the copy.

Covers rl/behaviour_cloning/bc.py:
    Demos, greedy, rollout, split_episodes, accuracy, train_bc, relabel

    uv run pytest rl/behaviour_cloning/test_bc.py -k greedy
    uv run pytest rl/behaviour_cloning/test_bc.py -k rollout
    uv run pytest rl/behaviour_cloning/test_bc.py -k split
    uv run pytest rl/behaviour_cloning/test_bc.py -k accuracy
    uv run pytest rl/behaviour_cloning/test_bc.py -k train_bc
    uv run pytest rl/behaviour_cloning/test_bc.py -k relabel

The contract
------------
    Demos
        A NamedTuple with four fields, in this order, one row per step:
            obs      (N, obs_dim) float32 tensor: the observation the action was chosen from
            actions  (N,) int64 tensor: the action chosen
            episode  (N,) int64 tensor: which episode the row belongs to, 0, 1, 2, ... in play order
            returns  list of Python floats, one per episode: that episode's total reward

    greedy(net) -> act
        A function act(obs) -> int. It takes one observation as an environment hands it over (a
        numpy array, float32 or float64), feeds it to the network as a batch of one float32 row,
        and returns the action with the highest output, as a Python int. Nothing is recorded for
        autograd.

    rollout(env, act, n_episodes, seed=None) -> Demos
        Plays n_episodes episodes with every action chosen by act. Calls env.reset(seed=seed)
        before the first episode and env.reset() before each later one, so the same seed replays
        the same episodes. Each row pairs the observation act was given with the action act
        returned for it; act is never called on the observation an episode ends on. An episode
        ends when env.step says terminated or truncated. Keeps a copy of every observation, so an
        environment that reuses one array for all its observations can't overwrite earlier rows.

    split_episodes(demos, n_val, seed) -> (train, val)
        Splits whole episodes, never single rows, because neighbouring steps of one episode are
        nearly identical and would otherwise sit on both sides. n_val episodes, picked at random
        but the same ones for the same seed, go to val and the rest to train. Within each half the
        episodes stay in their original order, each episode's rows stay in their order, the
        episodes are renumbered 0, 1, 2, ..., and returns lists the kept episodes' returns in the
        same order. Raises ValueError unless 0 < n_val < number of episodes.

    accuracy(net, obs, actions) -> float
        The fraction of rows where the network's highest output is the given action, as a Python
        float. Measures without training: nothing recorded for autograd, weights untouched.

    train_bc(net, demos, epochs, batch_size, optimizer, seed) -> list of floats
        Behaviour cloning. `epochs` passes over the rows (demos.obs, demos.actions) in batches of
        batch_size, in a fresh random order every epoch (the same sequence of orders for the same
        seed), with one optimizer update per batch on the cross-entropy between the network's
        outputs, one logit per action, and the action taken. Returns each epoch's mean loss per
        sample, as Python floats.

    relabel(net, demos) -> Demos
        The same rows with new labels: a new Demos whose obs, episode and returns are demos', and
        whose actions are, for each row, the action with the network's highest output on that
        row's observation (int64). Leaves demos unchanged and records nothing for autograd. With
        the expert as net and the copy's own episodes as demos, it asks the expert what it would
        have done at every step the copy actually played.
"""

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl.dqn.q_net import QNet
import rl.behaviour_cloning.bc as bc


# ---------------------------------------------------------------- helpers

class ScriptedEnv:
    """Episode k lasts lengths[k] steps and ends the way ends[k] says ("terminated" or "truncated").

    The observation is [episode, step, 10 * episode + step, 0.25], written into ONE array that is
    overwritten in place on every reset and step. The reward for the step taken at step t is
    0.5 + t. Remembers the seed of every reset and every action it receives, and raises if step()
    is called after an episode has ended.
    """

    def __init__(self, lengths, ends):
        self.lengths, self.ends = lengths, ends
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


class ScriptedAct:
    """Picks (10 * episode + step) mod 2 and remembers a copy of every observation it is shown."""

    def __init__(self):
        self.seen = []

    def __call__(self, obs):
        self.seen.append(np.array(obs, copy=True))
        return int(obs[2]) % 2


class Probe(nn.Module):
    """Wraps a network and records, for every forward call, its input and whether autograd was on."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.inputs, self.grad_on = [], []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        self.grad_on.append(torch.is_grad_enabled())
        return self.inner(x)


class CountingSGD(torch.optim.SGD):
    def __init__(self, params, lr):
        super().__init__(params, lr=lr)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure)


def linear_net():
    """Two outputs: logit 0 = obs[0], logit 1 = obs[1] (obs has 4 features)."""
    net = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
    return net


def three_episodes():
    """Episodes of 3 (terminated), 2 (truncated) and 1 (terminated) steps."""
    return ScriptedEnv([3, 2, 1], ["terminated", "truncated", "terminated"])


def six_episode_demos():
    """Demos of 6 episodes of lengths 3, 1, 2, 4, 1, 2, recorded from ScriptedEnv by hand
    (independent of rollout): obs[:, 0] is the original episode number."""
    lengths = [3, 1, 2, 4, 1, 2]
    obs, actions, episode, returns = [], [], [], []
    for e, n in enumerate(lengths):
        for t in range(n):
            obs.append([e, t, 10 * e + t, 0.25])
            actions.append((10 * e + t) % 2)
            episode.append(e)
        returns.append(sum(0.5 + t for t in range(n)))
    return bc.Demos(torch.tensor(obs, dtype=torch.float32), torch.tensor(actions, dtype=torch.int64),
                    torch.tensor(episode, dtype=torch.int64), returns)


def original_episodes(demos):
    """The original episode number of each episode in a split half, in order (from obs[:, 0])."""
    out = []
    for k in range(len(demos.returns)):
        rows = demos.obs[demos.episode == k]
        out.append(int(rows[0, 0]))
    return out


# ---------------------------------------------------------------- greedy

def test_greedy_returns_the_argmax_as_a_python_int():
    act = bc.greedy(linear_net())
    a0 = act(np.array([2.0, 1.0, 0.0, 0.0], dtype=np.float32))
    a1 = act(np.array([-1.0, 3.0, 0.0, 0.0], dtype=np.float32))
    assert (a0, a1) == (0, 1)
    assert type(a0) is int and type(a1) is int  # not numpy.int64, not a tensor


def test_greedy_accepts_float64_and_feeds_a_float32_batch_of_one():
    probe = Probe(linear_net())
    a = bc.greedy(probe)(np.array([0.5, 0.7, 0.0, 0.0], dtype=np.float64))
    assert a == 1
    x = probe.inputs[0]
    assert x.dtype == torch.float32 and x.shape == (1, 4)


def test_greedy_records_nothing_for_autograd():
    probe = Probe(linear_net())
    bc.greedy(probe)(np.zeros(4, dtype=np.float32))
    assert probe.grad_on == [False]


# ---------------------------------------------------------------- rollout

def test_rollout_returns_demos_with_the_right_shapes_and_dtypes():
    d = bc.rollout(three_episodes(), ScriptedAct(), 3)
    assert isinstance(d, bc.Demos)
    assert d._fields == ("obs", "actions", "episode", "returns")
    assert d.obs.shape == (6, 4) and d.obs.dtype == torch.float32
    assert d.actions.shape == (6,) and d.actions.dtype == torch.int64
    assert d.episode.shape == (6,) and d.episode.dtype == torch.int64
    assert isinstance(d.returns, list) and len(d.returns) == 3
    assert all(type(r) is float for r in d.returns)


def test_rollout_pairs_each_observation_with_the_action_chosen_from_it():
    env, act = three_episodes(), ScriptedAct()
    d = bc.rollout(env, act, 3)
    expected_obs = [[e, t, 10 * e + t, 0.25] for e, n in enumerate([3, 2, 1]) for t in range(n)]
    assert d.obs.tolist() == expected_obs  # the observation BEFORE the step, not after
    assert d.actions.tolist() == [0, 1, 0, 0, 1, 0]
    assert d.actions.tolist() == env.actions  # exactly what was sent to the env


def test_rollout_never_asks_for_an_action_on_the_final_observation():
    act = ScriptedAct()
    d = bc.rollout(three_episodes(), act, 3)
    assert len(act.seen) == len(d.actions) == 6
    assert [o.tolist() for o in act.seen] == d.obs.tolist()


def test_rollout_numbers_episodes_from_zero_in_play_order():
    d = bc.rollout(three_episodes(), ScriptedAct(), 3)
    assert d.episode.tolist() == [0, 0, 0, 1, 1, 2]


def test_rollout_returns_are_summed_rewards_not_step_counts():
    d = bc.rollout(three_episodes(), ScriptedAct(), 3)
    assert d.returns == [0.5 + 1.5 + 2.5, 0.5 + 1.5, 0.5]


def test_rollout_ends_an_episode_on_truncated_too():
    env = ScriptedEnv([2, 2], ["truncated", "truncated"])
    d = bc.rollout(env, ScriptedAct(), 2)  # the env raises if stepped past a truncation
    assert d.episode.tolist() == [0, 0, 1, 1]


def test_rollout_seeds_only_the_first_reset():
    env = three_episodes()
    bc.rollout(env, ScriptedAct(), 3, seed=7)
    assert env.resets == [7, None, None]


def test_rollout_without_a_seed_never_seeds():
    env = three_episodes()
    bc.rollout(env, ScriptedAct(), 3)
    assert env.resets == [None, None, None]


def test_rollout_keeps_copies_of_observations():
    # ScriptedEnv overwrites one array in place; keeping references would make every row the last one
    d = bc.rollout(three_episodes(), ScriptedAct(), 3)
    assert len({tuple(row) for row in d.obs.tolist()}) == 6


def test_rollout_on_cartpole_is_reproducible_and_pays_one_per_step():
    act = lambda o: int(o[2] + 0.5 * o[3] > 0)  # a simple hand-written balancing rule

    def run(seed):
        env = gym.make("CartPole-v1")
        d = bc.rollout(env, act, 2, seed=seed)
        env.close()
        return d

    a, b, c = run(0), run(0), run(1)
    assert torch.equal(a.obs, b.obs) and torch.equal(a.actions, b.actions) and a.returns == b.returns
    assert not torch.equal(a.obs[0], c.obs[0])
    assert sum(a.returns) == len(a.actions)


# ---------------------------------------------------------------- split_episodes

def test_split_sends_whole_episodes_to_one_side_or_the_other():
    d = six_episode_demos()
    train, val = bc.split_episodes(d, n_val=2, seed=0)
    tr_eps, va_eps = original_episodes(train), original_episodes(val)
    assert len(va_eps) == 2 and len(tr_eps) == 4
    assert sorted(tr_eps + va_eps) == [0, 1, 2, 3, 4, 5]
    assert len(train.actions) + len(val.actions) == len(d.actions)
    # every row of an episode went to the same side as the episode
    assert set(train.obs[:, 0].int().tolist()) == set(tr_eps)
    assert set(val.obs[:, 0].int().tolist()) == set(va_eps)


def test_split_keeps_original_order_and_renumbers_from_zero():
    train, val = bc.split_episodes(six_episode_demos(), n_val=2, seed=0)
    for half in (train, val):
        eps = original_episodes(half)
        assert eps == sorted(eps)
        k = len(half.returns)
        assert half.episode.dtype == torch.int64
        assert half.episode.unique().tolist() == list(range(k))
        assert torch.all(half.episode[1:] >= half.episode[:-1])  # rows grouped, episodes in order


def test_split_leaves_each_episodes_rows_unchanged():
    d = six_episode_demos()
    train, val = bc.split_episodes(d, n_val=2, seed=0)
    for half in (train, val):
        for k, e in enumerate(original_episodes(half)):
            assert torch.equal(half.obs[half.episode == k], d.obs[d.episode == e])
            assert torch.equal(half.actions[half.episode == k], d.actions[d.episode == e])


def test_split_returns_follow_their_episodes():
    d = six_episode_demos()
    train, val = bc.split_episodes(d, n_val=2, seed=0)
    for half in (train, val):
        assert half.returns == [d.returns[e] for e in original_episodes(half)]


def test_split_is_reproducible_and_depends_on_the_seed():
    d = six_episode_demos()
    picks = [tuple(original_episodes(bc.split_episodes(d, 2, seed=s)[1])) for s in range(8)]
    assert picks[0] == tuple(original_episodes(bc.split_episodes(d, 2, seed=0)[1]))
    assert len(set(picks)) > 1


@pytest.mark.parametrize("n_val", [0, 6, -1])
def test_split_rejects_an_impossible_n_val(n_val):
    with pytest.raises(ValueError):
        bc.split_episodes(six_episode_demos(), n_val=n_val, seed=0)


# ---------------------------------------------------------------- accuracy

def test_accuracy_counts_rows_where_the_argmax_is_the_given_action():
    obs = torch.tensor([[2.0, 1.0, 0, 0], [0.0, 1.0, 0, 0], [3.0, -1.0, 0, 0],
                        [-2.0, 0.0, 0, 0], [1.0, 4.0, 0, 0]])
    actions = torch.tensor([0, 1, 1, 0, 1])  # argmax per row: 0, 1, 0, 1, 1
    acc = bc.accuracy(linear_net(), obs, actions)
    assert acc == pytest.approx(0.6)
    assert type(acc) is float


def test_accuracy_does_not_train():
    probe = Probe(linear_net())
    before = [p.detach().clone() for p in probe.parameters()]
    bc.accuracy(probe, torch.zeros(3, 4), torch.zeros(3, dtype=torch.int64))
    assert probe.grad_on and not any(probe.grad_on)
    assert all(torch.equal(a, b) for a, b in zip(before, probe.parameters()))
    assert all(p.grad is None for p in probe.parameters())


# ---------------------------------------------------------------- train_bc

def toy_demos(n, seed):
    """n random observations labelled by a fixed rule: action 1 if obs[2] + 0.5 * obs[3] > 0."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, 4, generator=g)
    actions = (obs[:, 2] + 0.5 * obs[:, 3] > 0).long()
    return bc.Demos(obs, actions, torch.zeros(n, dtype=torch.int64), [0.0])


def test_train_bc_loss_is_the_mean_cross_entropy_per_sample():
    torch.manual_seed(0)
    net = nn.Linear(4, 2)
    d = toy_demos(5, seed=1)
    opt = torch.optim.SGD(net.parameters(), lr=0.0)  # weights never move, so every epoch scores the same
    losses = bc.train_bc(net, d, epochs=3, batch_size=2, optimizer=opt, seed=0)  # batches of 2, 2, 1
    with torch.no_grad():
        expected = F.cross_entropy(net(d.obs), d.actions).item()
    assert losses == pytest.approx([expected] * 3, rel=1e-5)


def test_train_bc_returns_one_python_float_per_epoch():
    torch.manual_seed(0)
    net = QNet(4, 2)
    losses = bc.train_bc(net, toy_demos(10, 1), epochs=4, batch_size=3,
                         optimizer=torch.optim.Adam(net.parameters(), lr=1e-3), seed=0)
    assert len(losses) == 4 and all(type(x) is float for x in losses)


def test_train_bc_makes_one_update_per_batch():
    torch.manual_seed(0)
    net = nn.Linear(4, 2)
    opt = CountingSGD(net.parameters(), lr=0.1)
    bc.train_bc(net, toy_demos(5, 1), epochs=3, batch_size=2, optimizer=opt, seed=0)
    assert opt.steps == 3 * 3  # ceil(5 / 2) batches, 3 epochs


def test_train_bc_serves_every_row_once_per_epoch_in_a_fresh_order():
    torch.manual_seed(0)
    probe = Probe(nn.Linear(4, 2))
    d = toy_demos(20, 1)
    bc.train_bc(probe, d, epochs=3, batch_size=5, optimizer=torch.optim.SGD(probe.parameters(), lr=0.0), seed=0)
    seen = [x for x, on in zip(probe.inputs, probe.grad_on) if on]  # the training forwards
    assert len(seen) == 12  # 4 batches x 3 epochs
    epochs = [torch.cat(seen[4 * k:4 * k + 4]) for k in range(3)]
    key = lambda rows: sorted(map(tuple, rows.tolist()))
    for rows in epochs:
        assert key(rows) == key(d.obs)  # each row exactly once
    assert not torch.equal(epochs[0], epochs[1]) and not torch.equal(epochs[1], epochs[2])


def test_train_bc_is_reproducible_from_the_seed():
    d = toy_demos(40, 1)

    def run(seed):
        torch.manual_seed(0)
        net = QNet(4, 2)
        bc.train_bc(net, d, epochs=3, batch_size=8, optimizer=torch.optim.SGD(net.parameters(), lr=0.1), seed=seed)
        return torch.cat([p.detach().flatten() for p in net.parameters()])

    assert torch.equal(run(3), run(3))
    assert not torch.equal(run(3), run(4))


def test_train_bc_copies_a_simple_rule():
    torch.manual_seed(0)
    net = QNet(4, 2)
    bc.train_bc(net, toy_demos(2000, seed=1), epochs=15, batch_size=64,
                optimizer=torch.optim.Adam(net.parameters(), lr=1e-2), seed=0)
    fresh = toy_demos(1000, seed=2)
    assert bc.accuracy(net, fresh.obs, fresh.actions) > 0.95


# ---------------------------------------------------------------- relabel

def labelled_demos():
    """Four rows whose recorded actions are all 0; linear_net's argmax on them is 0, 1, 1, 0."""
    obs = torch.tensor([[2.0, 1.0, 0, 0], [0.0, 1.0, 0, 0], [-3.0, -1.0, 0, 0], [5.0, 4.0, 0, 0]])
    return bc.Demos(obs, torch.zeros(4, dtype=torch.int64), torch.tensor([0, 0, 1, 1]), [7.0, 2.5])


def test_relabel_puts_the_networks_choice_in_actions():
    out = bc.relabel(linear_net(), labelled_demos())
    assert isinstance(out, bc.Demos)
    assert out.actions.dtype == torch.int64
    assert out.actions.tolist() == [0, 1, 1, 0]


def test_relabel_keeps_obs_episode_and_returns():
    d = labelled_demos()
    out = bc.relabel(linear_net(), d)
    assert torch.equal(out.obs, d.obs)
    assert torch.equal(out.episode, d.episode)
    assert out.returns == d.returns


def test_relabel_leaves_the_input_unchanged():
    d = labelled_demos()
    bc.relabel(linear_net(), d)
    assert d.actions.tolist() == [0, 0, 0, 0]


def test_relabel_records_nothing_for_autograd():
    probe = Probe(linear_net())
    bc.relabel(probe, labelled_demos())
    assert probe.grad_on and not any(probe.grad_on)
    assert all(p.grad is None for p in probe.parameters())


def test_relabel_with_the_policy_that_played_gives_back_its_actions():
    """Record a network's own CartPole episodes, then ask the same network: it never changes its mind."""
    torch.manual_seed(0)
    net = QNet(4, 2)
    env = gym.make("CartPole-v1")
    d = bc.rollout(env, bc.greedy(net), n_episodes=3, seed=5)
    env.close()
    assert torch.equal(bc.relabel(net, d).actions, d.actions)
