"""Measuring distribution shift in behaviour cloning: how far a copy's own episodes take it from the
states it trained on, and how often the expert would have acted differently along the way. Contract
in test_shift.py's docstring.

    uv run pytest rl/behaviour_cloning/test_shift.py -k steps_to_end
    uv run pytest rl/behaviour_cloning/test_shift.py -k distance
    uv run pytest rl/behaviour_cloning/test_shift.py -k rate_by_bin
"""

import torch


def steps_to_end(episode):
    """For each row, how many rows of the same episode come after it: 0 on each episode's last step.

    >>> steps_to_end(torch.tensor([0, 0, 0, 1, 1]))
    tensor([2, 1, 0, 1, 0])
    """
    left = torch.zeros(len(episode), dtype=torch.int64)
    for i in range(len(episode) - 2, -1, -1):  # backwards, from the second-to-last row
        if episode[i] == episode[i + 1]:       # the next row belongs to the same episode
            left[i] = left[i + 1] + 1
    return left

def distance_to_data(obs, data, scale):
    """For each row of obs, the Euclidean distance to the nearest row of data, after dividing every
    feature of both by scale. With scale = the training rows' standard deviation per feature, a
    distance of 1 means one standard deviation away from the closest thing the copy trained on.

    >>> distance_to_data(torch.tensor([[1.0, 0.0], [3.0, 4.0]]),
    ...                  torch.tensor([[0.0, 0.0], [3.0, 0.0]]), torch.tensor([1.0, 1.0]))
    tensor([1., 4.])
    """
    if len(data) == 0:
        return torch.full((len(obs),), float("inf"))
    scaled_obs = obs / scale
    scaled_data = data / scale
    dists = torch.cdist(scaled_obs, scaled_data, compute_mode="donot_use_mm_for_euclid_dist")  # (len(obs), len(data))
    return dists.min(dim=1).values

def rate_by_bin(values, hits, edges):
    """Split rows into bins by value and give each bin's hit rate. Bin k holds the rows with
    edges[k] <= value < edges[k + 1]; rows outside every bin are left out. Returns (rates, counts):
    per bin, the fraction of its rows where hits is True (nan for an empty bin) and its row count.

    >>> rate_by_bin(torch.tensor([0, 10, 50, 99]), torch.tensor([True, False, True, True]), [0, 50, 100])
    ([0.5, 1.0], [2, 2])
    """
    rates, counts = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):  # consecutive pairs of edges: one pair per bin
        in_bin = (values >= lo) & (values < hi)
        n = int(in_bin.sum())
        counts.append(n)
        rates.append(hits[in_bin].float().mean().item() if n > 0 else float("nan"))
    return rates, counts