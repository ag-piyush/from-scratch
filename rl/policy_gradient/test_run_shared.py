"""Tests for the one-network run script: the three settings split the steps the way their names say,
everything else is run_gae's λ = 0.95 setting, the network starts from the seed, and a run repeats
exactly.

Covers rl/policy_gradient/run_shared.py: SETTINGS, run

    uv run pytest rl/policy_gradient/test_run_shared.py
"""

import torch

import rl.policy_gradient.run_shared as rs
from rl.policy_gradient.run_shared import LAM, SETTINGS, VALUE_COEF, run
from rl.policy_gradient.shared import TwoHeads


def test_the_settings():
    assert SETTINGS == {
        "one combined step": dict(steps=1, critic_steps=0),
        "combined + 19 critic-only": dict(steps=1, critic_steps=19),
        "20 combined steps": dict(steps=20, critic_steps=0),
    }
    assert (LAM, VALUE_COEF) == (0.95, 0.5)


def test_run_passes_each_setting_and_the_rest_of_gaes(monkeypatch):
    seen = []
    real = rs.train_shared

    def recording(env, net, optimizer, *args, **kwargs):
        seen.append((kwargs, type(optimizer), optimizer.defaults["lr"],
                     sum(p.numel() for g in optimizer.param_groups for p in g["params"]),
                     sum(p.numel() for p in net.parameters())))
        return real(env, net, optimizer, *args, **kwargs)

    monkeypatch.setattr(rs, "train_shared", recording)
    for kwargs in SETTINGS.values():
        run(seed=0, iterations=1, batch=1, lr=1e-2, **kwargs)
    assert [(k["steps"], k["critic_steps"], k["lam"], k["value_coef"], k["gamma"], k["bootstrap_at_time_limit"])
            for k, *_ in seen] == [(1, 0, 0.95, 0.5, 0.99, True), (1, 19, 0.95, 0.5, 0.99, True),
                                   (20, 0, 0.95, 0.5, 0.99, True)]
    for _, opt_type, lr, in_optimizer, in_net in seen:
        assert opt_type is torch.optim.Adam and lr == 1e-2
        assert in_optimizer == in_net  # one optimizer for the whole network


def test_the_network_starts_from_the_seed(monkeypatch):
    starts = []
    real = rs.train_shared

    def recording(env, net, *args, **kwargs):
        starts.append(torch.cat([p.detach().reshape(-1) for p in net.parameters()]).clone())
        return real(env, net, *args, **kwargs)

    monkeypatch.setattr(rs, "train_shared", recording)
    run(seed=4, iterations=1, batch=1, lr=1e-2, steps=1, critic_steps=0)
    torch.manual_seed(4)
    expected = torch.cat([p.detach().reshape(-1) for p in TwoHeads(4, 2).parameters()])
    assert torch.equal(starts[0], expected)


def test_run_repeats_exactly():
    a = run(seed=1, iterations=2, batch=2, lr=1e-2, steps=2, critic_steps=3)
    b = run(seed=1, iterations=2, batch=2, lr=1e-2, steps=2, critic_steps=3)
    assert a == b
    assert (a["combined_steps"], a["critic_only_steps"], a["value_coef"]) == (2, 3, 0.5)
    assert len(a["returns"]) == 2 and len(a["kl_combined"]) == 2 and len(a["kl_critic"]) == 2
    assert len(a["mean_grade"]) == 2 and len(a["greedy"]) == 20 and len(a["start_values"]) == 20
    assert all(k > 0 for k in a["kl_combined"] + a["kl_critic"])
