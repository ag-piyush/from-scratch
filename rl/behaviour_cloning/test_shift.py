"""Tests for measuring distribution shift: where a copy's own episodes take it, and how often the
expert would have acted differently there.

Covers rl/behaviour_cloning/shift.py:
    steps_to_end, distance_to_data, rate_by_bin

    uv run pytest rl/behaviour_cloning/test_shift.py -k steps_to_end
    uv run pytest rl/behaviour_cloning/test_shift.py -k distance
    uv run pytest rl/behaviour_cloning/test_shift.py -k rate_by_bin

The contract
------------
    steps_to_end(episode) -> tensor
        episode is an (N,) int64 tensor of episode numbers, laid out the way Demos.episode is: each
        episode's rows next to each other, in play order. Returns an (N,) int64 tensor with, for
        each row, how many rows of the same episode come after it: 0 on an episode's last step, 1
        on the step before, and so on. A new episode starts wherever the number differs from the
        row before; the numbers themselves don't matter.

    distance_to_data(obs, data, scale) -> tensor
        obs is (M, d), data is (N, d), scale is (d,) and positive, all float32. Divides every
        feature of obs and of data by scale, then returns an (M,) float32 tensor: for each row of
        obs, the Euclidean distance to the nearest row of data. With scale set to the training
        rows' standard deviation per feature, a distance of 1 means one standard deviation away
        from the closest thing the copy trained on. Leaves its inputs unchanged.

    rate_by_bin(values, hits, edges) -> (rates, counts)
        values is an (N,) tensor of numbers, hits an (N,) bool tensor, edges an increasing list of
        K + 1 numbers. Bin k holds the rows with edges[k] <= value < edges[k + 1]; rows outside
        every bin are left out, and float("inf") as the last edge makes the top bin open-ended.
        Returns two lists of length K: rates[k], the fraction of bin k's rows where hits is True,
        as a Python float (nan for an empty bin), and counts[k], the number of rows in bin k, as a
        Python int.
"""

import math

import numpy as np
import pytest
import torch

import rl.behaviour_cloning.shift as shift


def t(rows):
    return torch.tensor(rows, dtype=torch.float32)


# ---------------------------------------------------------------- steps_to_end

def test_steps_to_end_counts_down_to_zero_within_each_episode():
    episode = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
    assert shift.steps_to_end(episode).tolist() == [2, 1, 0, 1, 0, 3, 2, 1, 0]


def test_steps_to_end_returns_int64():
    out = shift.steps_to_end(torch.tensor([0, 0, 1]))
    assert isinstance(out, torch.Tensor) and out.dtype == torch.int64 and out.shape == (3,)


def test_steps_to_end_handles_one_long_episode():
    assert shift.steps_to_end(torch.full((6,), 4)).tolist() == [5, 4, 3, 2, 1, 0]


def test_steps_to_end_handles_one_row_episodes():
    assert shift.steps_to_end(torch.tensor([0, 1, 2, 3])).tolist() == [0, 0, 0, 0]


def test_steps_to_end_ignores_what_the_numbers_are():
    """Episodes numbered 3 and 7, and an episode 0 that isn't first, still count down to 0."""
    assert shift.steps_to_end(torch.tensor([3, 3, 7, 7, 7, 0, 0])).tolist() == [1, 0, 2, 1, 0, 1, 0]


# ---------------------------------------------------------------- distance_to_data

def test_distance_is_to_the_nearest_row():
    data = t([[0, 0], [3, 0]])
    obs = t([[0, 0], [1, 0], [3, 4], [2, 0]])
    d = shift.distance_to_data(obs, data, t([1, 1]))
    assert d.tolist() == pytest.approx([0.0, 1.0, 4.0, 1.0])


def test_distance_is_euclidean():
    d = shift.distance_to_data(t([[3, 4]]), t([[0, 0]]), t([1, 1]))
    assert d.item() == pytest.approx(5.0)


def test_distance_divides_obs_and_data_alike_by_scale():
    """Feature 1 scaled by 2: obs 2 -> 1 and data 6 -> 3, so the distance is 2."""
    d = shift.distance_to_data(t([[0, 2]]), t([[0, 6]]), t([1, 2]))
    assert d.item() == pytest.approx(2.0)


def test_distance_scales_each_feature_by_its_own_scale():
    """Scale (2, 1): the first feature shrinks and the second doesn't."""
    d = shift.distance_to_data(t([[6, 1]]), t([[0, 5]]), t([2, 1]))  # (3, 1) vs (0, 5)
    assert d.item() == pytest.approx(5.0)


def test_distance_returns_float32_one_per_obs_row():
    d = shift.distance_to_data(torch.randn(7, 4), torch.randn(3, 4), torch.ones(4))
    assert d.dtype == torch.float32 and d.shape == (7,)


def test_distance_leaves_its_inputs_unchanged():
    obs, data, scale = t([[0, 2]]), t([[0, 6]]), t([1, 2])
    copies = obs.clone(), data.clone(), scale.clone()
    shift.distance_to_data(obs, data, scale)
    for got, kept in zip((obs, data, scale), copies):
        assert torch.equal(got, kept)


def test_distance_matches_brute_force_at_cartpole_size():
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(400, 4, generator=g) * 2
    data = torch.randn(1000, 4, generator=g)
    scale = t([0.5, 1.0, 2.0, 4.0])
    a = obs.numpy() / scale.numpy()
    b = data.numpy() / scale.numpy()
    expected = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1)
    got = shift.distance_to_data(obs, data, scale)
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-3)


# ---------------------------------------------------------------- rate_by_bin

def test_rate_by_bin_gives_the_hit_rate_and_count_of_each_bin():
    values = torch.tensor([0, 10, 49, 50, 99])
    hits = torch.tensor([True, False, False, True, True])
    rates, counts = shift.rate_by_bin(values, hits, [0, 50, 100])
    assert rates == pytest.approx([1 / 3, 1.0])
    assert counts == [3, 2]


def test_rate_by_bin_lower_edge_in_upper_edge_out():
    """50 belongs to [50, 100), not [0, 50); 100 and -1 belong to no bin."""
    values = torch.tensor([-1, 0, 50, 100])
    hits = torch.tensor([True, False, True, True])
    rates, counts = shift.rate_by_bin(values, hits, [0, 50, 100])
    assert counts == [1, 1]
    assert rates == pytest.approx([0.0, 1.0])


def test_rate_by_bin_empty_bin_is_nan_with_count_zero():
    values = torch.tensor([1.0, 2.0, 30.0])
    hits = torch.tensor([True, False, True])
    rates, counts = shift.rate_by_bin(values, hits, [0, 10, 20, 40])
    assert counts == [2, 0, 1]
    assert rates[0] == pytest.approx(0.5) and math.isnan(rates[1]) and rates[2] == pytest.approx(1.0)


def test_rate_by_bin_open_top_bin_with_inf():
    values = torch.tensor([0.5, 3.0, 1e9])
    hits = torch.tensor([False, True, False])
    rates, counts = shift.rate_by_bin(values, hits, [0, 1, float("inf")])
    assert counts == [1, 2]
    assert rates == pytest.approx([0.0, 0.5])


def test_rate_by_bin_returns_python_floats_and_ints():
    rates, counts = shift.rate_by_bin(torch.tensor([0.2, 0.7]), torch.tensor([True, False]), [0, 0.5, 1])
    assert isinstance(rates, list) and isinstance(counts, list) and len(rates) == len(counts) == 2
    assert all(type(r) is float for r in rates) and all(type(c) is int for c in counts)


def test_rate_by_bin_works_on_integer_counts():
    """Integer counts straight from steps_to_end, binned in pairs: [0, 2) and [2, 4)."""
    left = shift.steps_to_end(torch.tensor([0, 0, 0, 0, 1, 1, 1]))  # 3 2 1 0 2 1 0
    hits = torch.tensor([False, True, True, True, False, False, True])
    rates, counts = shift.rate_by_bin(left, hits, [0, 2, 4])
    assert counts == [4, 3]
    assert rates == pytest.approx([0.75, 1 / 3])
