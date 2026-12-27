"""Tests for the fork task: a road with a wall across the middle, two drivers who pass it on opposite
sides, a way to play that keeps how each episode ended, and the blurred view a copy can be given.

Covers rl/behaviour_cloning/fork.py:
    Fork, left_driver, right_driver, Episode, drive, coarse

    uv run pytest rl/behaviour_cloning/test_fork.py -k fork       # Fork
    uv run pytest rl/behaviour_cloning/test_fork.py -k drivers    # left_driver and right_driver
    uv run pytest rl/behaviour_cloning/test_fork.py -k drive_     # drive
    uv run pytest rl/behaviour_cloning/test_fork.py -k coarse     # coarse

The contract
------------
    Fork()
        A gymnasium environment. x is the car's sideways position, 0 in the middle of the road.
        reset(seed) puts x uniformly in [-START, START] and the step count at 0, seeding the
        environment's generator when a seed is given. The observation is [x, step / STEPS] as a
        float32 array of shape (2,).
        step(steer) clips steer to [-1, 1], then moves x by STEER * steer plus WIND times one draw
        from a standard normal (one draw every step, whatever the steering), and counts one step.
        The episode then ends, with info["outcome"]:
            "wall"      if this was step WALL_STEP and |x| < WALL_HALF
            "off road"  otherwise, if |x| > EDGE
            "home"      otherwise, if this was step STEPS and |x| < HOME
            "lost"      otherwise, if this was step STEPS
        and info["outcome"] is None while it goes on. Reward is 1 on a step that ends "home", else 0.
        An ended episode is terminated, never truncated.

    left_driver(obs) -> int, right_driver(obs) -> int
        left_driver: 0 before step TURN_STEP; from TURN_STEP until WALL_STEP, -1 while x > -CLEAR,
        else 0; from WALL_STEP on, +1 while x < -BACK, else 0. right_driver is the mirror image:
        right_driver([x, s]) == -left_driver([-x, s]). The step is read from obs as
        round(obs[1] * STEPS). The result is a plain Python int.

    drive(act, n_episodes, seed) -> list of Episode
        Plays n_episodes on a fresh Fork with act(obs) -> steering, the first reset seeded with seed
        and the rest unseeded, as bc.rollout does. Each Episode holds the steering act returned at
        every step, the exact x at the start of every step and after the last (one more entry than the
        steering, as Python floats), and the episode's outcome.

    coarse(obs, grid=GRID) -> tensor
        A new tensor like obs (shape (..., 2)) with x rounded to the nearest multiple of grid, halves
        to even, and the step unchanged. obs itself is left as it was.
"""

import numpy as np
import pytest
import torch

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.fork as fk


def obs(x, step):
    return np.array([x, step / fk.STEPS], dtype=np.float32)


def run(env, steers):
    """Step env with each steering in turn; return the list of (obs, reward, terminated, truncated, info)."""
    return [env.step(s) for s in steers]


# ---------------------------------------------------------------- Fork

def test_fork_reset_starts_near_the_middle_at_step_0_and_is_seeded():
    env = fk.Fork()
    starts = []
    for k in range(200):
        o, info = env.reset(seed=k)
        assert o.dtype == np.float32 and o.shape == (2,) and info == {}
        assert abs(o[0]) <= fk.START and o[1] == 0
        starts.append(float(o[0]))
    assert min(starts) < -fk.START / 2 and max(starts) > fk.START / 2  # spread over the whole range
    a, b = fk.Fork(), fk.Fork()
    assert a.reset(seed=5)[0].tolist() == b.reset(seed=5)[0].tolist()
    assert a.reset()[0].tolist() == b.reset()[0].tolist()   # unseeded resets carry on the same generator
    assert a.reset()[0].tolist() != a.reset()[0].tolist()


def test_fork_step_moves_by_the_steering_plus_one_wind_draw_per_step():
    left, right, straight = fk.Fork(), fk.Fork(), fk.Fork()
    for env in (left, right, straight):
        env.reset(seed=3)
    for k in range(1, 6):
        for env, s in ((left, -1), (right, 1), (straight, 0)):
            o = env.step(s)[0]
            assert o[0] == np.float32(env.x) and o[1] == np.float32(k / fk.STEPS)
        # one wind draw per step whatever the steering, so all three got the same wind
        assert right.x - straight.x == pytest.approx(k * fk.STEER, abs=1e-9)
        assert straight.x - left.x == pytest.approx(k * fk.STEER, abs=1e-9)
    # half steering moves half as far
    a, b = fk.Fork(), fk.Fork()
    a.reset(seed=1)
    b.reset(seed=1)
    a.step(0.5)
    b.step(0.0)
    assert a.x - b.x == pytest.approx(0.5 * fk.STEER, abs=1e-9)


def test_fork_step_clips_the_steering():
    a, b = fk.Fork(), fk.Fork()
    a.reset(seed=2); b.reset(seed=2)
    a.step(7.0); b.step(1.0)
    assert a.x == b.x
    a.step(-3.0); b.step(-1.0)
    assert a.x == b.x


def test_fork_wind_is_small_and_random():
    env = fk.Fork()
    env.reset(seed=0)
    moves = []
    for _ in range(fk.WALL_STEP - 1):
        before = env.x
        env.step(0)
        moves.append(env.x - before)
    assert np.std(moves) == pytest.approx(fk.WIND, rel=0.6) and len(set(moves)) == len(moves)


def test_fork_going_straight_hits_the_wall_at_the_wall_step():
    env = fk.Fork()
    env.reset(seed=0)
    out = run(env, [0] * fk.WALL_STEP)
    for o, r, term, trunc, info in out[:-1]:
        assert info["outcome"] is None and not term and not trunc and r == 0
    o, r, term, trunc, info = out[-1]
    assert info["outcome"] == "wall" and term and not trunc and r == 0
    assert o[1] == fk.WALL_STEP / fk.STEPS


def test_fork_the_wall_only_stands_at_the_wall_step():
    env = fk.Fork()
    env.reset(seed=0)
    # out to the side, back to the middle before the wall: nothing ends
    out = run(env, [1] * 4 + [-1] * 4 + [0] * (fk.WALL_STEP - 9))
    assert all(info["outcome"] is None for *_, info in out)
    # out to the side by the wall step, back to the middle right after it: still nothing ends
    env.reset(seed=0)
    out = run(env, [1] * 8 + [0] * (fk.WALL_STEP - 8) + [-1] * 8)
    assert abs(env.x) < fk.WALL_HALF and all(info["outcome"] is None for *_, info in out)


def test_fork_leaving_the_road_ends_the_episode():
    env = fk.Fork()
    env.reset(seed=0)
    xs, outcome = [], None
    while outcome is None:
        o, r, term, trunc, info = env.step(1)
        xs.append(env.x)
        outcome = info["outcome"]
    assert outcome == "off road" and term and not trunc and r == 0
    assert xs[-1] > fk.EDGE and all(x <= fk.EDGE for x in xs[:-1]) and len(xs) > fk.WALL_STEP


def test_fork_a_full_episode_ends_home_or_lost_on_the_last_step():
    env = fk.Fork()
    o, _ = env.reset(seed=0)
    outcome = None
    t = 0
    while outcome is None:
        o, r, term, trunc, info = env.step(fk.left_driver(o))
        t += 1
        outcome = info["outcome"]
    assert t == fk.STEPS and outcome == "home" and r == 1.0 and term and not trunc
    # turn out and never come back: lost
    env.reset(seed=0)
    steers = [0] * fk.TURN_STEP + [-1] * 8 + [0] * (fk.STEPS - fk.TURN_STEP - 8)
    out = run(env, steers)
    assert out[-1][4]["outcome"] == "lost" and out[-1][1] == 0.0 and abs(env.x) >= fk.HOME
    assert all(info["outcome"] is None for *_, info in out[:-1])


# ---------------------------------------------------------------- drivers

def test_drivers_go_straight_before_the_turning_step_whatever_x_is():
    for step in range(fk.TURN_STEP):
        for x in (-2.0, -0.3, 0.0, 0.3, 2.0):
            assert fk.left_driver(obs(x, step)) == 0 and fk.right_driver(obs(x, step)) == 0


def test_drivers_turn_out_to_their_side_until_clear_then_hold():
    for step in range(fk.TURN_STEP, fk.WALL_STEP):
        assert fk.left_driver(obs(0.0, step)) == -1 and fk.right_driver(obs(0.0, step)) == 1
        assert fk.left_driver(obs(0.4, step)) == -1   # even from the wrong side of the middle
        assert fk.left_driver(obs(-fk.CLEAR + 0.01, step)) == -1
        assert fk.left_driver(obs(-fk.CLEAR - 0.01, step)) == 0
        assert fk.right_driver(obs(fk.CLEAR + 0.01, step)) == 0


def test_drivers_come_back_after_the_wall():
    for step in range(fk.WALL_STEP, fk.STEPS):
        assert fk.left_driver(obs(-1.2, step)) == 1 and fk.right_driver(obs(1.2, step)) == -1
        assert fk.left_driver(obs(-fk.BACK + 0.01, step)) == 0
        assert fk.left_driver(obs(0.5, step)) == 0    # blown past the middle: no turning back
        assert fk.right_driver(obs(fk.BACK - 0.01, step)) == 0


def test_drivers_are_mirror_images_and_return_plain_ints():
    rng = np.random.default_rng(0)
    for _ in range(500):
        x, step = float(rng.uniform(-2.5, 2.5)), int(rng.integers(0, fk.STEPS))
        r = fk.right_driver(obs(x, step))
        assert r == -fk.left_driver(obs(-x, step))
        assert type(r) is int and type(fk.left_driver(obs(x, step))) is int


@pytest.mark.parametrize("driver,side", [(fk.left_driver, -1), (fk.right_driver, 1)])
def test_drivers_always_get_home_on_their_own_side(driver, side):
    episodes = fk.drive(driver, 200, seed=11)
    assert all(e.outcome == "home" for e in episodes)
    assert all(side * e.xs[fk.WALL_STEP] >= fk.WALL_HALF for e in episodes)  # x at the wall


# ---------------------------------------------------------------- drive

def test_drive_plays_the_same_episodes_as_rollout_and_keeps_more():
    act = fk.left_driver
    episodes = fk.drive(act, 4, seed=7)
    d = bc.rollout(fk.Fork(), act, 4, seed=7)
    lengths = torch.bincount(d.episode).tolist()
    assert [len(e.steers) for e in episodes] == lengths == [len(e.xs) - 1 for e in episodes]
    assert [float(a) for a in d.actions] == [s for e in episodes for s in e.steers]
    # x at the start of each step is the observation rollout recorded for that step
    for k, e in enumerate(episodes):
        rows = d.obs[d.episode == k]
        assert rows[:, 0].tolist() == pytest.approx(e.xs[:-1], abs=1e-6)
        assert abs(e.xs[0]) <= fk.START
    assert all(e.outcome == "home" for e in episodes) and d.returns == [1.0] * 4


def test_drive_records_outcomes_and_float_steering():
    episodes = fk.drive(lambda o: 0, 3, seed=0)
    assert [e.outcome for e in episodes] == ["wall"] * 3
    assert all(abs(e.xs[-1]) < fk.WALL_HALF and len(e.xs) == fk.WALL_STEP + 1 for e in episodes)
    assert all(len(e.steers) == fk.WALL_STEP and all(type(s) is float for s in e.steers) for e in episodes)
    assert isinstance(episodes[0], fk.Episode) and episodes[0]._fields == ("steers", "xs", "outcome")


# ---------------------------------------------------------------- coarse

def test_coarse_rounds_x_to_the_grid_and_leaves_the_step():
    o = torch.tensor([[0.0, 0.25], [0.2, 0.25], [0.26, 0.5], [-0.74, 0.5], [-0.76, 0.75], [1.3, 1.0]])
    before = o.clone()
    c = fk.coarse(o)
    assert c[:, 0].tolist() == [0.0, 0.0, 0.5, -0.5, -1.0, 1.5]
    assert torch.equal(c[:, 1], o[:, 1]) and torch.equal(o, before)
    assert fk.coarse(torch.tensor([0.25, 0.0]))[0] == 0.0 and fk.coarse(torch.tensor([0.75, 0.0]))[0] == 1.0  # halves to even
    assert fk.coarse(torch.tensor([0.3, 0.1]), grid=0.2)[0].item() == pytest.approx(0.4)
