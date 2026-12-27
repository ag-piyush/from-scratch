"""Tests for the fork script's helpers: the pooled recording, telling why an episode hit the wall
(switching sides, turning back too soon, too slow), summing up a copy's episodes, and pushing
CartPole with a fraction of its usual push.

Covers rl/behaviour_cloning/run_fork.py:
    record, switches, turned_back, cause, summarize, play_cartpole, run_view, playback, live_episodes

    uv run pytest rl/behaviour_cloning/test_run_fork.py
"""

import gymnasium as gym
import numpy as np
import pytest
import torch

import rl.behaviour_cloning.fork as fk
import rl.behaviour_cloning.heads as hd
from rl.behaviour_cloning.run_fork import (DEMOS, LIVE_SEED, NEAR, WAYS, cause, copies, live_episodes,
                                          play_cartpole, playback, record, run_view, summarize, switches,
                                          turned_back)


def test_record_is_the_left_drivers_episodes_then_the_right_drivers_all_home():
    d = record()
    assert len(d.returns) == 2 * DEMOS and d.returns == [1.0] * (2 * DEMOS)
    assert d.episode.unique().tolist() == list(range(2 * DEMOS))
    # every episode lasts the whole road; the first half turn left at the turning step, the rest right
    assert torch.equal(torch.bincount(d.episode), torch.full((2 * DEMOS,), fk.STEPS))
    turning = d.actions[d.obs[:, 1] == fk.TURN_STEP / fk.STEPS]
    assert turning[:DEMOS].tolist() == [-1] * DEMOS and turning[DEMOS:].tolist() == [1] * DEMOS


def episode(steers, outcome="home"):
    """An Episode with the x that the steering alone would give (no wind), starting at 0."""
    xs = [0.0]
    for st in steers:
        xs.append(xs[-1] + fk.STEER * st)
    return fk.Episode([float(st) for st in steers], xs, outcome)


def test_switches_counts_changes_of_direction_near_the_middle_before_the_wall():
    assert switches(episode([0] * 8 + [-1] * 8)) == 0
    assert switches(episode([0] * 8 + [-1, 1, -1, 1] + [0] * 4)) == 3
    assert switches(episode([0] * 8 + [-1, 0, 0, 1] + [0] * 4)) == 1      # straight steps in between don't break one
    assert switches(episode([0] * 8 + [-1, 0.3, -1] + [0] * 5)) == 0     # small steering doesn't count...
    assert switches(episode([0] * 8 + [-1, 0.5] + [0] * 6)) == 1         # ...halfway does
    assert switches(episode([0] * 8 + [-1] * 8 + [1, -1, 1])) == 0       # after the wall doesn't count
    # out to the side (|x| >= NEAR), turning back isn't a switch of sides
    out = [-1] * 4 + [1] + [0] * 11                                      # x is -0.6 when it steers right
    assert abs(episode(out).xs[4]) >= NEAR and switches(episode(out)) == 0
    assert switches(fk.Episode([], [0.0], "wall")) == 0


def test_turned_back_spots_steering_toward_the_middle_from_out_to_the_side():
    assert not turned_back(episode([0] * 8 + [-1] * 8))
    assert turned_back(episode([0] * 8 + [-1] * 7 + [1]))                # one step back, just before the wall
    assert not turned_back(episode([0] * 8 + [-1, 1] + [0] * 6))        # near the middle: that's a switch
    assert not turned_back(episode([0] * 8 + [-1] * 7 + [0.3]))         # less than halfway back doesn't count
    assert not turned_back(episode([0] * 8 + [-1] * 8 + [1] * 8))       # coming back after the wall is the plan


def test_cause_puts_switching_first_then_turning_back():
    assert cause(episode([0] * 8 + [-1, 1, -1] + [-1] * 5, "wall")) == "switched"
    assert cause(episode([0] * 8 + [-1, 1] + [1] * 5 + [-1], "wall")) == "switched"  # both: switched wins
    assert cause(episode([0] * 8 + [-1] * 7 + [1], "wall")) == "turned back"
    assert cause(episode([0] * 9 + [-1] * 7, "wall")) == "too slow"
    assert cause(episode([0.05] * 16, "wall")) == "too slow"


def test_summarize_counts_outcomes_causes_sides_and_switching():
    episodes = [
        episode([0] * 8 + [-1] * 8 + [1] * 8 + [0] * 8, "home"),        # passes left
        episode([0] * 8 + [1, -1, 1, -1] + [0] * 4, "wall"),            # switched
        episode([0] * 8 + [-1] * 7 + [1], "wall"),                      # turned back
        episode([0] * 16, "wall"),                                      # too slow
        episode([0] * 8 + [1] * 12, "off road"),                        # passes right, then off the road
        episode([0] * 8 + [-1] * 8 + [0] * 16, "lost"),                 # passes left, never comes back
        episode([1] * 5, "off road"),                                   # off the road before the wall
    ]
    s = summarize(episodes)
    assert (s["home"], s["wall"], s["lost"], s["off road"]) == (1, 3, 1, 2)
    assert (s["wall_switched"], s["wall_turned back"], s["wall_too slow"]) == (1, 1, 1)
    assert (s["passed_left"], s["passed_right"]) == (2, 1)
    assert s["switched"] == 1


def test_play_cartpole_pushes_with_a_fraction_of_the_usual_push():
    def by_hand(fraction, seed):
        env = gym.make("CartPole-v1")
        env.reset(seed=seed)
        env.unwrapped.force_mag *= abs(fraction)
        total, done = 0.0, False
        while not done:
            _, r, term, trunc, _ = env.step(int(fraction > 0))
            total += r
            done = term or trunc
        return total

    for fraction in (1.0, 0.5, -0.3, 0.0):
        assert play_cartpole(lambda o: fraction, 3, seed=10) == [by_hand(fraction, 10 + k) for k in range(3)]
    # opposite full pushes averaged give no push at all, which isn't the same as pushing left
    assert play_cartpole(lambda o: 0.0, 1, 4) != play_cartpole(lambda o: -1.0, 1, 4)


def test_run_view_scores_every_way_for_every_seed():
    d = record()
    ways, extras = run_view(d, hd.as_is, seeds=2, epochs=1, n_eval=3)
    assert set(ways) == {"mean", "argmax", "sample", "plan"} and len(extras) == 2
    for w in ways.values():
        assert len(w["seeds"]) == 2 and 0 <= w["home"] <= 1
        assert all(sum(s[o] for o in ("home", "wall", "lost", "off road")) == 3 for s in w["seeds"])
    assert set(extras[0]["final_loss"]) == {"mean", "choice", "plan"}
    assert len(extras[0]["at_turn"]["choice"]) == 3


def test_run_view_hands_every_seeds_networks_to_on_copy_and_changes_nothing():
    d = record()
    seen = []
    with_hook = run_view(d, hd.as_is, seeds=2, epochs=1, n_eval=3, on_copy=lambda s, nets: seen.append((s, set(nets))))
    without = run_view(d, hd.as_is, seeds=2, epochs=1, n_eval=3)
    assert seen == [(0, {"mean", "choice", "plan"}), (1, {"mean", "choice", "plan"})]
    assert with_hook == without


def test_playback_records_positions_view_steering_and_probe():
    out = playback(fk.left_driver, fk.coarse, seed=5, probe=lambda o: float(o[1]))
    n = len(out["steer"])
    assert n == fk.STEPS and out["outcome"] == "home"
    assert len(out["x"]) == n + 1 and len(out["seen"]) == n and len(out["probe"]) == n
    assert out["probe"] == pytest.approx([t / fk.STEPS for t in range(n)])
    assert all(abs(s - round(x / fk.GRID) * fk.GRID) < 1e-3 for s, x in zip(out["seen"], out["x"]))
    episodes = fk.drive(fk.left_driver, 1, seed=5)  # drive's first episode is reset with the same seed
    assert out["x"] == pytest.approx(episodes[0].xs, abs=1e-4) and out["steer"] == episodes[0].steers
    assert playback(lambda o: 0, hd.as_is, seed=5)["outcome"] == "wall"
    assert playback(lambda o: 0, hd.as_is, seed=5)["probe"] == []


def test_live_episodes_start_every_way_from_the_same_place_and_leave_scoring_alone():
    d = record()
    nets, policies, _ = copies(d, hd.as_is, seed=0, epochs=1)
    live = live_episodes(nets, hd.as_is, seed=0, n=3)
    assert set(live["ways"]) == set(WAYS) and set(live["drivers"]) == {"left", "right"}
    for k in range(3):
        starts = {round(eps[k]["x"][0], 6) for eps in (*live["ways"].values(), *live["drivers"].values())}
        assert len(starts) == 1  # every way and both drivers start episode k at the same x
        assert starts == {round(playback(fk.left_driver, hd.as_is, LIVE_SEED + k)["x"][0], 6)}
    assert all(e["outcome"] == "home" for eps in live["drivers"].values() for e in eps)
    plan_probe = live["ways"]["plan"][0]["probe"]
    assert all(len(p) == hd.PLAN and set(p) <= {-1, 0, 1} for p in plan_probe)
    assert all(len(p) == 3 and abs(sum(p) - 1) < 1e-3 for p in live["ways"]["sample"][0]["probe"])
    assert all(isinstance(p, float) for p in live["ways"]["mean"][0]["probe"])
    # the scored players' draws are untouched by the live episodes: they play exactly what a fresh
    # set of players, never watched, plays
    after = [fk.drive(policies[w], 3, 30_000) for w in ("sample", "plan")]
    _, fresh, _ = copies(d, hd.as_is, seed=0, epochs=1)
    assert [fk.drive(fresh[w], 3, 30_000) for w in ("sample", "plan")] == after
