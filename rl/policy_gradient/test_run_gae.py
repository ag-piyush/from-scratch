"""Tests for the GAE run script: every lambda starts from the same policy as REINFORCE and plays the
same first batch, lambda is the only thing that differs from actor-critic's setting, lambda = 0
trains exactly what run_actor_critic does, and a run repeats exactly.

Covers rl/policy_gradient/run_gae.py: LAMBDAS, run

    uv run pytest rl/policy_gradient/test_run_gae.py
"""

import rl.policy_gradient.run_actor_critic as rac
import rl.policy_gradient.run_gae as rg
import rl.policy_gradient.run_reinforce as rr
from rl.policy_gradient.run_gae import LAMBDAS, run


def test_the_sweep():
    assert LAMBDAS == (0.5, 0.9, 0.95, 1.0)


def test_every_lambda_plays_reinforces_first_batch():
    plain = rr.run(seed=2, iterations=1, batch=3, lr=1e-2)
    for lam in LAMBDAS:
        assert run(seed=2, iterations=1, batch=3, lr=1e-2, lam=lam)["returns"][0] == plain["returns"][0]


def test_run_passes_lambda_and_actor_critics_setting(monkeypatch):
    seen = []
    real = rg.train_actor_critic

    def recording(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(rg, "train_actor_critic", recording)
    for lam in LAMBDAS:
        run(seed=0, iterations=1, batch=1, lr=1e-2, lam=lam)
    assert [(k["lam"], k["critic_steps"], k["bootstrap_at_time_limit"], k["gamma"]) for k in seen] == [
        (lam, 20, True, 0.99) for lam in LAMBDAS]


def test_lambda_0_trains_exactly_what_actor_critic_does():
    a = run(seed=1, iterations=2, batch=2, lr=1e-2, lam=0.0)
    b = rac.run(seed=1, iterations=2, batch=2, lr=1e-2)
    assert a["returns"] == b["returns"]
    assert a["greedy"] == b["greedy"]
    assert a["start_values"] == b["start_values"]
    assert a["mean_grade"] == b["mean_delta"]


def test_run_repeats_exactly():
    a = run(seed=1, iterations=2, batch=2, lr=1e-2, lam=0.95)
    b = run(seed=1, iterations=2, batch=2, lr=1e-2, lam=0.95)
    assert a == b
    assert a["lam"] == 0.95
    assert len(a["returns"]) == 2 and len(a["mean_grade"]) == 2 and len(a["start_values"]) == 20
