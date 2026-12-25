"""Tests for the distribution-shift script: its per-row measurements line up with the pieces they
come from, and an expert measured against itself never disagrees.

Covers rl/behaviour_cloning/run_shift.py: measure

    uv run pytest rl/behaviour_cloning/test_run_shift.py
"""

import gymnasium as gym
import pytest
import torch
from torch import nn

import rl.behaviour_cloning.bc as bc
from rl.behaviour_cloning.run_shift import MAX_STEPS, measure


def rule_net(w_angle, w_spin):
    """A linear policy that pushes right (action 1) when w_angle * angle + w_spin * angular velocity > 0."""
    net = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[0.0, 0.0, -w_angle, -w_spin], [0.0, 0.0, w_angle, w_spin]]))
    return net


def recording(net, n_episodes, seed):
    env = gym.make("CartPole-v1")
    d = bc.rollout(env, bc.greedy(net), n_episodes, seed=seed)
    env.close()
    return d


def test_an_expert_measured_against_itself_never_disagrees():
    teacher = rule_net(1.0, 0.5)
    train, val = recording(teacher, 2, seed=1), recording(teacher, 2, seed=2)
    m = measure(teacher, teacher, train, val, n_eval=2, eval_seed=3)
    assert not m["val_disagree"].any() and not m["own_disagree"].any()


def test_measure_rows_line_up_with_the_copys_own_episodes():
    copy, teacher = rule_net(1.0, 0.0), rule_net(1.0, 0.5)
    train, val = recording(teacher, 2, seed=1), recording(teacher, 2, seed=2)
    m = measure(copy, teacher, train, val, n_eval=3, eval_seed=7)
    own = recording(copy, 3, seed=7)  # the same episodes, played again
    n = len(own.actions)
    assert m["returns"] == own.returns
    for key in ("own_disagree", "own_distance", "own_steps_left", "own_failed"):
        assert m[key].shape == (n,), key
    assert m["own_steps_left"].tolist() == [
        int(r) - 1 - k for r in own.returns for k in range(int(r))]  # CartPole: return = length
    assert m["own_failed"].tolist() == [r < MAX_STEPS for r in own.returns for _ in range(int(r))]
    ask = bc.greedy(teacher)
    assert m["own_disagree"].tolist() == [ask(o.numpy()) != a for o, a in zip(own.obs, own.actions.tolist())]
    assert m["own_disagree"].any()  # these two policies do disagree, so the check means something


def test_measure_on_held_out_rows_is_one_minus_accuracy():
    copy, teacher = rule_net(1.0, 0.0), rule_net(1.0, 0.5)
    train, val = recording(teacher, 2, seed=1), recording(teacher, 2, seed=2)
    m = measure(copy, teacher, train, val, n_eval=1, eval_seed=7)
    assert m["val_disagree"].shape == (len(val.actions),) and m["val_distance"].shape == (len(val.actions),)
    assert 1 - m["val_disagree"].float().mean().item() == pytest.approx(bc.accuracy(copy, val.obs, val.actions))

