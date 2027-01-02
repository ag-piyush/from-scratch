"""Tests for the freezing run script: the policy is trained exactly as run_shared's one-combined-step
setting, each setting carries on from the same trained network the way its name says, and a run
repeats exactly.

Covers rl/policy_gradient/run_freeze.py: SETTINGS, train_policy, carry_on, run

    uv run pytest rl/policy_gradient/test_run_freeze.py
"""

import torch

import rl.policy_gradient.run_shared as rs
from rl.policy_gradient.run_freeze import SETTINGS, carry_on, run, train_policy


def flat(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def test_the_settings():
    assert SETTINGS == {
        "same optimizer, gradients set to None": dict(optimizer="same", set_to_none=True, fresh_head=False),
        "same optimizer, gradients zeroed": dict(optimizer="same", set_to_none=False, fresh_head=False),
        "new optimizer on the value head": dict(optimizer="new", set_to_none=False, fresh_head=False),
        "fresh value head, new optimizer": dict(optimizer="new", set_to_none=False, fresh_head=True),
    }


def test_the_policy_is_run_shareds_one_combined_step():
    _, _, history = train_policy(seed=2, iterations=2, batch=2, lr=1e-2)
    assert history == rs.run(seed=2, iterations=2, batch=2, lr=1e-2, steps=1, critic_steps=0)["returns"]


def test_each_setting_carries_on_from_the_same_trained_network():
    trained, optimizer, _ = train_policy(seed=1, iterations=2, batch=2, lr=1e-2)
    weights = flat(trained).clone()
    for name, how in SETTINGS.items():
        net, opt = carry_on(trained, optimizer, 1e-2, how, head_seed=123)
        assert all(not p.requires_grad for p in net.body.parameters())
        assert all(not p.requires_grad for p in net.policy_head.parameters())
        assert all(p.requires_grad for p in net.value_head.parameters())
        assert torch.equal(flat(net.body), flat(trained.body)) and torch.equal(flat(net.policy_head), flat(trained.policy_head))
        assert torch.equal(flat(net.value_head), flat(trained.value_head)) != how["fresh_head"]
        held = [p for g in opt.param_groups for p in g["params"]]
        if how["optimizer"] == "same":
            assert len(held) == len(list(net.parameters()))    # every weight, frozen ones included
            assert len(opt.state) == len(held)                 # with Adam's memory of each
            assert all(torch.equal(a.grad, b.grad) for a, b in zip(net.parameters(), trained.parameters()))
        else:
            assert len(held) == 2 and held[0] is net.value_head.weight and held[1] is net.value_head.bias
            assert len(opt.state) == 0
    assert torch.equal(flat(trained), weights)                  # the trained network itself is untouched
    assert all(p.requires_grad for p in trained.parameters())


def test_run_repeats_exactly():
    a = run(seed=0, iterations=2, batch=2, lr=1e-2, fit_iterations=1)
    b = run(seed=0, iterations=2, batch=2, lr=1e-2, fit_iterations=1)
    assert a == b
    assert set(a["settings"]) == set(SETTINGS)
    gone = a["settings"]["same optimizer, gradients zeroed"]
    kept = a["settings"]["new optimizer on the value head"]
    assert gone["body_max_change"] > 0 and kept["body_max_change"] == 0 and kept["policy_kl"] == 0
