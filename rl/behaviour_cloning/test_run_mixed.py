"""Tests for the mixed-recording script's helpers: recording a set number of rows, taking the first
rows of a recording in whole episodes, and filtering a mix while counting the expert's rows.

Covers rl/behaviour_cloning/run_mixed.py: record_rows, first_rows, filtered

    uv run pytest rl/behaviour_cloning/test_run_mixed.py
"""

import gymnasium as gym
import numpy as np
import pytest
import torch

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.dagger as dg
import rl.behaviour_cloning.mixed as mx
from rl.behaviour_cloning.run_mixed import filtered, first_rows, record_rows


def demos(obs, actions, episode, returns):
    return bc.Demos(obs=torch.tensor(obs, dtype=torch.float32),
                    actions=torch.tensor(actions, dtype=torch.int64),
                    episode=torch.tensor(episode, dtype=torch.int64),
                    returns=list(returns))


def test_record_rows_is_one_rollout_cut_at_the_first_episode_that_reaches_the_rows():
    act = lambda o: int(o[2] > 0)
    d = record_rows(act, 300, seed=3)
    k = len(d.returns)
    env = gym.make("CartPole-v1")
    same = bc.rollout(env, act, k, seed=3)
    env.close()
    assert torch.equal(d.obs, same.obs) and torch.equal(d.actions, same.actions)
    assert torch.equal(d.episode, same.episode) and d.returns == same.returns
    assert len(d.actions) >= 300 and len(d.actions) - d.returns[-1] < 300  # one episode fewer is too few


def test_first_rows_takes_the_fewest_whole_episodes():
    d = demos(np.arange(6, dtype=np.float32).reshape(6, 1), [0, 1, 1, 0, 1, 0], [0, 0, 1, 1, 1, 2],
              [2.0, 3.0, 1.0])
    for n_rows, n_episodes in [(1, 1), (2, 1), (3, 2), (5, 2), (6, 3)]:
        out = first_rows(d, n_rows)
        assert out.returns == d.returns[:n_episodes]
        assert out.obs.flatten().tolist() == list(range([0, 2, 5, 6][n_episodes]))
    empty = first_rows(d, 0)
    assert empty.returns == [] and empty.obs.shape == (0, 1)
    with pytest.raises(ValueError):
        first_rows(d, 7)


def test_filtered_keeps_the_best_episodes_and_counts_the_experts_rows():
    expert = demos(np.zeros((4, 2)), [1, 1, 0, 0], [0, 0, 1, 1], [10.0, 10.0])
    weak = demos(np.ones((5, 2)), [0, 0, 0, 1, 1], [0, 1, 1, 1, 2], [3.0, 12.0, 1.0])
    # ranked: weak 1 (3 rows), expert 0, expert 1, weak 0, weak 2; 9 rows in all
    for keep, want_rows, want_expert in [(1.0, 9, 4), (0.5, 5, 2), (0.3, 3, 0), (0.7, 7, 4)]:
        data, expert_rows = filtered(expert, weak, keep)
        assert len(data.actions) == want_rows and expert_rows == want_expert
        same = mx.best_episodes(dg.aggregate(expert, weak), keep)
        assert torch.equal(data.obs, same.obs) and torch.equal(data.actions, same.actions)
        assert data.returns == same.returns
