"""Tests for the baselines run script: every weighting starts from the same policy and plays the
same first batch, the kept policies are snapshots taken at the right moments, and the spread
measurement covers every weighting on the same batches.

Covers rl/policy_gradient/run_baselines.py: VARIANTS, keep_policies, measure_spread, and the
make_baseline argument of rl/policy_gradient/run_reinforce.py's run

    uv run pytest rl/policy_gradient/test_run_baselines.py
"""

import torch

from rl.dqn.q_net import QNet
from rl.policy_gradient.run_baselines import VARIANTS, keep_policies, measure_spread
from rl.policy_gradient.run_reinforce import run


def test_every_weighting_starts_from_the_same_policy_and_plays_the_same_first_batch():
    plain = run(seed=2, iterations=1, batch=3, lr=1e-2)
    for weight_fn, make_baseline in VARIANTS.values():
        out = run(seed=2, iterations=1, batch=3, lr=1e-2, weight_fn=weight_fn, make_baseline=make_baseline)
        assert out["returns"][0] == plain["returns"][0]


def test_kept_policies_are_copies_taken_at_the_start_and_on_the_way():
    kept = keep_policies(seed=1, iterations=3, batch=2, lr=1e-2)
    torch.manual_seed(1)
    start = QNet(4, 2)
    assert all(torch.equal(p, q) for p, q in zip(kept["start"].parameters(), start.parameters()))
    assert set(kept) <= {"start", "100+", "all 500"}


def test_measure_spread_covers_every_weighting_on_the_same_batches():
    torch.manual_seed(0)
    net = QNet(4, 2)
    a = measure_spread(net, n_batches=3, batch=2, seed=7)
    b = measure_spread(net, n_batches=3, batch=2, seed=7)
    assert a == b  # its own generator and seeds: repeatable
    assert list(a["weightings"]) == ["return", "reward-to-go", "return - batch mean",
                                     "reward-to-go - batch mean", "reward-to-go - V(s)"]
    assert all(w["spread"] >= 0 for w in a["weightings"].values())
    assert abs(a["weightings"]["reward-to-go - V(s)"]["cos_with_v"] - 1.0) < 1e-5
    assert a["mean_length"] > 0
