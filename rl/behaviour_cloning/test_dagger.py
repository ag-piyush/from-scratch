"""Tests for DAgger: let the copy play, ask the expert what it would have done at every step the copy
reached, add those steps to the training data, and train again.

Covers rl/behaviour_cloning/dagger.py:
    aggregate, Round, dagger

    uv run pytest rl/behaviour_cloning/test_dagger.py -k aggregate          # aggregate
    uv run pytest rl/behaviour_cloning/test_dagger.py -k "not aggregate"    # Round and dagger

The contract
------------
    aggregate(old, new) -> Demos
        One recording: all of old's rows, then all of new's. new's episodes are renumbered to carry
        on after old's, so new's episode 0 becomes len(old.returns), its episode 1 the one after,
        and so on; returns is old's list followed by new's. obs stays float32, actions and episode
        int64. Leaves both inputs unchanged. old may hold no episodes at all.

    Round
        A NamedTuple with two fields, in this order:
            net   the copy trained in this round
            data  the Demos it was trained on

    dagger(env, expert, demos, fit, rounds, episodes, seed) -> list of Round
        fit(data) -> net trains a fresh copy on a Demos and returns it; dagger calls it rounds + 1
        times. First fit(demos): round 0 is plain behaviour cloning. Then, for r = 0, 1, ...,
        rounds - 1:
            1. The latest copy plays `episodes` episodes in env, through bc.rollout with its greedy
               policy, seeded with seed + r: the round's first reset gets seed + r, its later resets
               no seed. The copy chooses every action that is played; the expert never acts.
            2. The expert labels every step the copy played with its own greedy action on that
               step's observation (bc.relabel).
            3. The labelled steps go after everything trained on so far (aggregate), and fit trains
               the next copy on the result.
        Returns rounds + 1 Rounds in order: round 0's copy with demos itself, then each later copy
        with the data it was trained on. The expert only answers, never learns: its weights don't
        change and nothing it computes is recorded for autograd. With rounds = 0, env is never
        touched.
"""

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.dagger as dg


# ---------------------------------------------------------------- helpers

def demos(obs, actions, episode, returns):
    return bc.Demos(obs=torch.tensor(obs, dtype=torch.float32),
                    actions=torch.tensor(actions, dtype=torch.int64),
                    episode=torch.tensor(episode, dtype=torch.int64),
                    returns=list(returns))


def snapshot(d):
    return (d.obs.clone(), d.actions.clone(), d.episode.clone(), list(d.returns))


def same(d, snap):
    return (torch.equal(d.obs, snap[0]) and torch.equal(d.actions, snap[1])
            and torch.equal(d.episode, snap[2]) and list(d.returns) == snap[3])


class ScriptedEnv:
    """Episode k (counting every reset since the env was made) lasts LENGTHS[k % len(LENGTHS)] steps
    and ends with terminated. The observation is [k, step, 0, 1], written into ONE array that is
    overwritten in place. The step taken at step t pays 0.5 + t. Remembers the seed of every reset
    and every action it receives, and raises if step() is called after an episode has ended."""

    LENGTHS = [3, 5, 2, 4, 6, 1, 3]

    def __init__(self):
        self.buf = np.zeros(4, dtype=np.float32)
        self.resets, self.actions = [], []
        self.k, self.t, self.over = -1, 0, True

    def _write(self):
        self.buf[:] = [self.k, self.t, 0.0, 1.0]

    def reset(self, seed=None, options=None):
        self.resets.append(seed)
        self.k, self.t, self.over = self.k + 1, 0, False
        self._write()
        return self.buf, {}

    def step(self, action):
        if self.over:
            raise RuntimeError("step() called after the episode ended")
        self.actions.append(action)
        reward = 0.5 + self.t
        self.t += 1
        self.over = self.t == self.LENGTHS[self.k % len(self.LENGTHS)]
        self._write()
        return self.buf, reward, self.over, False, {}


def constant_net(action):
    """A copy that always picks `action`, whatever it sees."""
    net = nn.Linear(4, 2)
    with torch.no_grad():
        net.weight.zero_()
        net.bias.copy_(torch.tensor([1.0, 0.0] if action == 0 else [0.0, 1.0]))
    return net


def step_rule_net():
    """The expert: picks action 1 from step 2 of an episode on, action 0 on steps 0 and 1."""
    net = nn.Linear(4, 2)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
        net.bias.copy_(torch.tensor([0.0, -1.5]))
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def expert_rule(obs):
    return (obs[:, 1] >= 2).long()


class FakeFit:
    """A stand-in for training: hands out the copies in `nets` in order, and keeps a snapshot of
    every recording it was asked to train on."""

    def __init__(self, nets):
        self.nets, self.seen = list(nets), []

    def __call__(self, data):
        self.seen.append(snapshot(data))
        return self.nets[len(self.seen) - 1]


class Probe(nn.Module):
    """Wraps a network and records, for every forward call, whether autograd was on."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.grad_on = []

    def forward(self, x):
        self.grad_on.append(torch.is_grad_enabled())
        return self.inner(x)


START = demos([[100, 0, 0, 1], [100, 1, 0, 1], [101, 0, 0, 1]], [0, 1, 1], [0, 0, 1], [7.0, 3.0])


def run(rounds=3, episodes=2, seed=40):
    """dagger on the scripted env with copies that alternate between always-0 and always-1."""
    env, expert = ScriptedEnv(), step_rule_net()
    copies = [constant_net(r % 2) for r in range(rounds + 1)]
    fit = FakeFit(copies)
    out = dg.dagger(env, expert, START, fit, rounds, episodes, seed)
    return out, env, fit, copies


def episode_lengths(first, n):
    """Lengths of the scripted env's episodes number first, first + 1, ..., first + n - 1."""
    return [ScriptedEnv.LENGTHS[k % len(ScriptedEnv.LENGTHS)] for k in range(first, first + n)]


# ---------------------------------------------------------------- aggregate

OLD = demos([[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]], [1, 0, 1], [0, 0, 1], [5.0, 2.0])
NEW = demos([[3, 0, 0, 0], [4, 0, 0, 0], [5, 0, 0, 0], [6, 0, 0, 0]], [0, 0, 1, 1], [0, 1, 1, 2], [1.0, 4.0, 6.0])


def test_aggregate_puts_old_rows_first_then_new():
    out = dg.aggregate(OLD, NEW)
    assert out.obs[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert out.actions.tolist() == [1, 0, 1, 0, 0, 1, 1]


def test_aggregate_renumbers_new_episodes_to_carry_on_after_old():
    """OLD has 2 episodes (and 3 rows), so NEW's episodes 0, 1, 2 become 2, 3, 4."""
    assert dg.aggregate(OLD, NEW).episode.tolist() == [0, 0, 1, 2, 3, 3, 4]


def test_aggregate_joins_returns_in_order():
    assert dg.aggregate(OLD, NEW).returns == [5.0, 2.0, 1.0, 4.0, 6.0]


def test_aggregate_keeps_dtypes():
    out = dg.aggregate(OLD, NEW)
    assert isinstance(out, bc.Demos)
    assert out.obs.dtype == torch.float32 and out.obs.shape == (7, 4)
    assert out.actions.dtype == torch.int64 and out.episode.dtype == torch.int64
    assert isinstance(out.returns, list)


def test_aggregate_leaves_inputs_unchanged():
    old, new = snapshot(OLD), snapshot(NEW)
    dg.aggregate(OLD, NEW)
    assert same(OLD, old) and same(NEW, new)


def test_aggregate_onto_an_empty_recording():
    empty = bc.Demos(obs=torch.zeros(0, 4), actions=torch.zeros(0, dtype=torch.int64),
                     episode=torch.zeros(0, dtype=torch.int64), returns=[])
    out = dg.aggregate(empty, NEW)
    assert same(out, snapshot(NEW))


def test_aggregate_twice_numbers_every_episode_once():
    out = dg.aggregate(dg.aggregate(OLD, NEW), OLD)
    assert out.episode.tolist() == [0, 0, 1, 2, 3, 3, 4, 5, 5, 6]
    assert out.returns == [5.0, 2.0, 1.0, 4.0, 6.0, 5.0, 2.0]


# ---------------------------------------------------------------- dagger

def test_dagger_returns_one_round_per_training_in_order():
    out, _, fit, copies = run(rounds=3)
    assert len(out) == 4 and len(fit.seen) == 4
    for k, rnd in enumerate(out):
        assert isinstance(rnd, dg.Round)
        assert rnd.net is copies[k] and rnd[0] is copies[k]  # field order: net, then data
        assert same(rnd.data, fit.seen[k]) and same(rnd[1], fit.seen[k])


def test_dagger_round_zero_is_plain_behaviour_cloning_on_the_demos():
    out, _, fit, _ = run()
    assert same(START, fit.seen[0])
    assert same(out[0].data, snapshot(START))


def test_dagger_keeps_everything_trained_on_so_far():
    """Each round's data starts with the previous round's data, row for row."""
    _, _, fit, _ = run(rounds=3)
    for prev, cur in zip(fit.seen, fit.seen[1:]):
        n = len(prev[1])
        assert len(cur[1]) > n
        assert torch.equal(cur[0][:n], prev[0]) and torch.equal(cur[1][:n], prev[1])
        assert torch.equal(cur[2][:n], prev[2]) and cur[3][:len(prev[3])] == prev[3]


def test_dagger_adds_every_step_the_copy_played():
    """Round r's new rows are exactly the observations the env showed in that round's episodes:
    episodes 2r and 2r + 1 of the env's life, every step of each, the final observation left out."""
    _, _, fit, _ = run(rounds=3, episodes=2)
    for r in range(3):
        before, after = len(fit.seen[r][1]), fit.seen[r + 1][0]
        new = after[before:]
        expected = [[k, t] for k, n in zip(range(2 * r, 2 * r + 2), episode_lengths(2 * r, 2)) for t in range(n)]
        assert new[:, :2].tolist() == expected


def test_dagger_labels_the_new_steps_with_the_expert():
    _, _, fit, _ = run(rounds=3)
    for r in range(3):
        before = len(fit.seen[r][1])
        obs, actions = fit.seen[r + 1][0][before:], fit.seen[r + 1][1][before:]
        assert actions.tolist() == expert_rule(obs).tolist()
        assert (actions != r % 2).any()  # the copy that played would have said something else


def test_dagger_lets_the_latest_copy_choose_every_action():
    """Round r is played by copy r (always-0 for even r, always-1 for odd r), never by the expert."""
    _, env, _, _ = run(rounds=3, episodes=2)
    played, start = [], 0
    for r in range(3):
        n = sum(episode_lengths(2 * r, 2))
        played.append(env.actions[start:start + n])
        start += n
    assert start == len(env.actions)
    for r, actions in enumerate(played):
        assert actions == [r % 2] * len(actions)


def test_dagger_seeds_each_rounds_first_reset():
    _, env, _, _ = run(rounds=3, episodes=2, seed=40)
    assert env.resets == [40, None, 41, None, 42, None]


def test_dagger_numbers_episodes_and_keeps_their_returns():
    """Every episode in the final data is numbered once, in order, and a new episode's return is
    what the copy earned in it: the scripted env pays 0.5 + t for the step at t."""
    out, _, _, _ = run(rounds=2, episodes=2)
    data = out[-1].data
    n_eps = len(START.returns) + 2 * 2
    assert len(data.returns) == n_eps
    assert torch.unique_consecutive(data.episode).tolist() == list(range(n_eps))
    earned = [sum(0.5 + t for t in range(n)) for n in episode_lengths(0, 4)]
    assert data.returns == START.returns + earned


def test_dagger_never_trains_or_records_the_expert():
    env, expert = ScriptedEnv(), Probe(step_rule_net())
    before = [p.clone() for p in expert.parameters()]
    dg.dagger(env, expert, START, FakeFit([constant_net(r % 2) for r in range(3)]), 2, 2, seed=0)
    assert expert.grad_on and not any(expert.grad_on)
    assert all(torch.equal(a, b) for a, b in zip(before, expert.parameters()))


def test_dagger_leaves_the_demos_unchanged():
    snap = snapshot(START)
    run(rounds=2)
    assert same(START, snap)


def test_dagger_with_no_rounds_is_plain_behaviour_cloning():
    out, env, fit, copies = run(rounds=0)
    assert len(out) == 1 and out[0].net is copies[0] and same(out[0].data, snapshot(START))
    assert env.resets == [] and len(fit.seen) == 1


def test_dagger_on_cartpole_grows_the_data_and_is_reproducible():
    """With real training on CartPole: each round adds the copy's steps, labelled by the expert, and
    the same seed gives the same data."""
    expert = nn.Linear(4, 2, bias=False)  # pushes toward the side the pole leans and spins to
    with torch.no_grad():
        expert.weight.copy_(torch.tensor([[0.0, 0.0, -1.0, -0.5], [0.0, 0.0, 1.0, 0.5]]))

    def fit(data):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
        bc.train_bc(net, data, epochs=2, batch_size=32, optimizer=torch.optim.Adam(net.parameters(), 1e-2), seed=0)
        return net

    def go():
        env = gym.make("CartPole-v1")
        start = bc.rollout(env, bc.greedy(expert), 1, seed=5)
        out = dg.dagger(env, expert, start, fit, rounds=2, episodes=1, seed=9)
        env.close()
        return start, out

    start, a = go()
    _, b = go()
    sizes = [len(r.data.actions) for r in a]
    assert sizes[0] == len(start.actions) and sizes[0] < sizes[1] < sizes[2]
    assert all(same(x.data, snapshot(y.data)) for x, y in zip(a, b))
    last = a[-1].data
    assert last.actions.tolist() == expert(last.obs).argmax(dim=1).tolist()
