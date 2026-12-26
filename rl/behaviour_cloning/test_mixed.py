"""Tests for mixed-quality recordings: two weak drivers to mix in with the expert, and filtered
behaviour cloning, which keeps only the best episodes.

Covers rl/behaviour_cloning/mixed.py:
    lean_driver, swing_driver, best_episodes

    uv run pytest rl/behaviour_cloning/test_mixed.py -k driver   # lean_driver and swing_driver
    uv run pytest rl/behaviour_cloning/test_mixed.py -k best     # best_episodes

The contract
------------
A CartPole-v1 observation is [cart position, cart velocity, pole angle, pole angular velocity]. A
positive angle means the pole leans right, a positive angular velocity means it is turning right.
Action 1 pushes the cart right, action 0 pushes it left.

    lean_driver(obs) -> int
        Pushes toward the side the pole leans: 1 if the pole angle is greater than 0, else 0. Looks
        at nothing else. obs is one observation as bc.rollout passes it (a float32 numpy array). The
        result is a plain Python int, like the actions of bc.greedy's policies.

    swing_driver(obs) -> int
        Pushes toward the side the pole is turning: 1 if the pole angular velocity is greater than
        0, else 0. Looks at nothing else. Same input and output as lean_driver.

    best_episodes(demos, fraction) -> Demos
        The data filtered behaviour cloning trains on: the best whole episodes.
        1. Rank the episodes by return, highest first. Equal returns keep their play order, so of
           two episodes with the same return the earlier one ranks first.
        2. Take episodes in that order until the rows taken add up to at least
           fraction * len(demos.actions), then stop. So at least one episode is always taken, and
           fraction = 1 takes them all.
        The episodes taken keep their play order (not their rank) and are renumbered 0, 1, 2, ...
        Their rows stay in order and unchanged, whatever width obs has, and returns lists their
        returns in that same order. obs stays float32, actions and episode int64, returns a list.
        Raises ValueError unless 0 < fraction <= 1, and if demos holds no episodes. Leaves demos
        unchanged. Every episode in demos has at least one row.
"""

import math

import gymnasium as gym
import numpy as np
import pytest
import torch

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.dagger as dg
import rl.behaviour_cloning.mixed as mx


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


def five_episodes():
    """Five episodes, 12 rows, obs 3 wide. Lengths 2, 3, 1, 4, 2; returns 5, 9, 1, 9, 3.

    By return (ties in play order) the ranking is episode 1, 3, 0, 4, 2, and the rows taken add up
    to 3, 7, 9, 11, 12 along it. Ranking by length, or breaking the tie the other way, puts
    episode 3 first instead."""
    episode = [0, 0, 1, 1, 1, 2, 3, 3, 3, 3, 4, 4]
    obs = np.arange(36, dtype=np.float32).reshape(12, 3)
    actions = [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1]
    return demos(obs, actions, episode, [5.0, 9.0, 1.0, 9.0, 3.0])


def rows_of(d, episodes):
    """d's rows for the given episodes, in the order given."""
    keep = torch.cat([torch.nonzero(d.episode == e).flatten() for e in episodes])
    return d.obs[keep], d.actions[keep]


def cartpole_obs(x=0.0, v=0.0, angle=0.0, spin=0.0):
    return np.array([x, v, angle, spin], dtype=np.float32)


# ---------------------------------------------------------------- lean_driver

@pytest.mark.parametrize("angle, want", [(0.05, 1), (-0.05, 0), (1e-6, 1), (-1e-6, 0)])
def test_lean_driver_pushes_toward_the_lean(angle, want):
    # everything else points the other way, so a driver that reads another entry gets it wrong
    other = -1.0 if want else 1.0
    assert mx.lean_driver(cartpole_obs(x=other, v=other, angle=angle, spin=other)) == want


def test_lean_driver_pushes_left_when_the_pole_is_exactly_upright():
    assert mx.lean_driver(cartpole_obs(x=1.0, v=1.0, angle=0.0, spin=1.0)) == 0
    assert mx.lean_driver(cartpole_obs(angle=-0.0)) == 0


def test_lean_driver_returns_a_python_int():
    for angle in (0.1, -0.1):
        a = mx.lean_driver(cartpole_obs(angle=angle))
        assert type(a) is int  # not a bool, not a numpy integer


# ---------------------------------------------------------------- swing_driver

@pytest.mark.parametrize("spin, want", [(0.5, 1), (-0.5, 0), (1e-6, 1), (-1e-6, 0)])
def test_swing_driver_pushes_toward_the_turn(spin, want):
    other = -1.0 if want else 1.0
    assert mx.swing_driver(cartpole_obs(x=other, v=other, angle=other, spin=spin)) == want


def test_swing_driver_pushes_left_when_the_pole_is_not_turning():
    assert mx.swing_driver(cartpole_obs(x=1.0, v=1.0, angle=1.0, spin=0.0)) == 0
    assert mx.swing_driver(cartpole_obs(spin=-0.0)) == 0


def test_swing_driver_returns_a_python_int():
    for spin in (0.5, -0.5):
        a = mx.swing_driver(cartpole_obs(spin=spin))
        assert type(a) is int


# ---------------------------------------------------------------- both drivers on CartPole

@pytest.mark.parametrize("name, low, high", [("lean_driver", 35, 50), ("swing_driver", 170, 220)])
def test_driver_plays_cartpole(name, low, high):
    driver = getattr(mx, name)
    env = gym.make("CartPole-v1")
    d = bc.rollout(env, driver, 20, seed=5_000)
    env.close()
    # every recorded action is the driver's own choice for the recorded observation
    assert d.actions.tolist() == [driver(o.numpy()) for o in d.obs]
    # lean_driver drops the pole within about 25 to 70 steps; swing_driver lasts about 140 to 290
    assert low <= np.mean(d.returns) <= high


# ---------------------------------------------------------------- best_episodes

@pytest.mark.parametrize("fraction, want", [
    (0.25, [1]),        # target 3 rows: episode 1's 3 rows reach it exactly
    (0.3, [1, 3]),      # target 3.6: 3 rows aren't enough, 7 are
    (0.5, [1, 3]),      # target 6: counted in rows, not episodes (half the episodes would be 3)
    (0.75, [0, 1, 3]),  # target 9: 9 rows reach it exactly
    (0.8, [0, 1, 3, 4]),
    (0.01, [1]),        # always at least one episode
])
def test_best_episodes_takes_the_best_until_the_rows_reach_the_target(fraction, want):
    d = five_episodes()
    out = mx.best_episodes(d, fraction)
    obs, actions = rows_of(d, want)
    assert out.returns == [d.returns[e] for e in want]
    assert torch.equal(out.obs, obs) and torch.equal(out.actions, actions)


def test_best_episodes_renumbers_in_play_order():
    d = five_episodes()
    out = mx.best_episodes(d, 0.75)  # episodes 0, 1, 3, ranked 1, 3, 0
    assert out.episode.tolist() == [0, 0, 1, 1, 1, 2, 2, 2, 2]
    assert out.returns == [5.0, 9.0, 9.0]


def test_best_episodes_breaks_ties_by_play_order():
    # three equal returns: only the first episode may be taken
    d = demos(np.arange(12, dtype=np.float32).reshape(6, 2), [0, 1, 0, 1, 0, 1],
              [0, 0, 1, 1, 2, 2], [7.0, 7.0, 7.0])
    out = mx.best_episodes(d, 0.3)
    assert out.obs.tolist() == d.obs[:2].tolist() and out.returns == [7.0]
    # 2 equal returns after a better one: the better one, then the earlier of the two
    d = demos(np.arange(10, dtype=np.float32).reshape(5, 2), [0, 1, 0, 1, 0],
              [0, 0, 1, 2, 2], [4.0, 4.0, 6.0])
    out = mx.best_episodes(d, 0.5)  # ranked 2 (2 rows), 0 (2 rows), 1: target 2.5 needs 4 rows
    assert out.returns == [4.0, 6.0] and out.episode.tolist() == [0, 0, 1, 1]
    assert out.obs.tolist() == d.obs[[0, 1, 3, 4]].tolist()


def test_best_episodes_breaks_ties_by_play_order_among_many_episodes():
    # 40 one-row episodes, returns 500, 43, 500, 43, ...: a quarter of the rows is the first ten
    # 500s. Some sorts only keep equal values in order for short inputs (torch.argsort without
    # stable=True reorders them from 17 values on)
    n = 40
    d = demos(np.arange(n, dtype=np.float32).reshape(n, 1), [k % 2 for k in range(n)],
              list(range(n)), [500.0 if k % 2 == 0 else 43.0 for k in range(n)])
    out = mx.best_episodes(d, 0.25)
    assert out.obs.flatten().tolist() == [float(k) for k in range(0, 20, 2)]
    assert out.returns == [500.0] * 10 and out.episode.tolist() == list(range(10))


def test_best_episodes_ranks_by_return_not_by_length():
    # the longest episode has the lowest return
    d = demos(np.arange(7, dtype=np.float32).reshape(7, 1), [0, 0, 0, 0, 1, 1, 1],
              [0, 0, 0, 0, 1, 1, 2], [1.0, 8.0, 2.0])
    out = mx.best_episodes(d, 0.25)  # target 1.75: episode 1 (2 rows) alone
    assert out.returns == [8.0] and out.obs.flatten().tolist() == [4.0, 5.0]


def test_best_episodes_with_fraction_one_takes_everything():
    d = five_episodes()
    out = mx.best_episodes(d, 1.0)
    assert same(out, snapshot(d))


def test_best_episodes_works_on_any_obs_width():
    d = five_episodes()
    for width in (1, 4):
        narrow = d._replace(obs=torch.arange(12 * width, dtype=torch.float32).reshape(12, width))
        out = mx.best_episodes(narrow, 0.3)
        assert out.obs.shape == (7, width)
        assert torch.equal(out.obs, narrow.obs[[2, 3, 4, 6, 7, 8, 9]])


def test_best_episodes_types():
    out = mx.best_episodes(five_episodes(), 0.5)
    assert out.obs.dtype == torch.float32 and out.actions.dtype == torch.int64
    assert out.episode.dtype == torch.int64 and isinstance(out.returns, list)
    assert all(isinstance(r, float) for r in out.returns)


def test_best_episodes_leaves_its_input_alone():
    d = five_episodes()
    snap = snapshot(d)
    mx.best_episodes(d, 0.5)
    mx.best_episodes(d, 1.0)
    assert same(d, snap)


@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5, math.nan])
def test_best_episodes_rejects_a_fraction_outside_zero_to_one(fraction):
    with pytest.raises(ValueError):
        mx.best_episodes(five_episodes(), fraction)


def test_best_episodes_rejects_a_recording_with_no_episodes():
    empty = bc.Demos(obs=torch.zeros(0, 4), actions=torch.zeros(0, dtype=torch.int64),
                     episode=torch.zeros(0, dtype=torch.int64), returns=[])
    with pytest.raises(ValueError):
        mx.best_episodes(empty, 0.5)


def test_best_episodes_on_cartpole_keeps_exactly_the_long_episodes():
    # a careful rule that balances for long, mixed with one that drops the pole quickly
    careful = lambda o: int(o[2] + 0.5 * o[3] > 0)
    quick = lambda o: int(o[2] > 0)
    env = gym.make("CartPole-v1")
    good = bc.rollout(env, careful, 3, seed=1)
    bad = bc.rollout(env, quick, 10, seed=2)
    env.close()
    assert min(good.returns) > max(bad.returns)
    mix = dg.aggregate(bad, good)  # the good episodes come last in play order
    out = mx.best_episodes(mix, len(good.actions) / len(mix.actions))
    assert out.returns == good.returns
    assert torch.equal(out.obs, good.obs) and torch.equal(out.actions, good.actions)
    assert torch.equal(out.episode, good.episode)
