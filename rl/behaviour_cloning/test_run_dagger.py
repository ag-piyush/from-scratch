"""Tests for the DAgger script's helpers: taking the first episodes of a recording, and scoring a copy.

Covers rl/behaviour_cloning/run_dagger.py: first_episodes, score

    uv run pytest rl/behaviour_cloning/test_run_dagger.py
"""

import gymnasium as gym
import pytest
import torch
from torch import nn

import rl.behaviour_cloning.bc as bc
from rl.behaviour_cloning.run_dagger import first_episodes, score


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


def test_first_episodes_keeps_whole_episodes_from_the_start():
    d = bc.Demos(obs=torch.arange(12, dtype=torch.float32).reshape(6, 2),
                 actions=torch.tensor([0, 1, 1, 0, 1, 0]), episode=torch.tensor([0, 0, 1, 1, 1, 2]),
                 returns=[2.0, 3.0, 1.0])
    two = first_episodes(d, 2)
    assert two.obs.tolist() == d.obs[:5].tolist() and two.actions.tolist() == [0, 1, 1, 0, 1]
    assert two.episode.tolist() == [0, 0, 1, 1, 1] and two.returns == [2.0, 3.0]
    assert len(first_episodes(d, 0).actions) == 0 and first_episodes(d, 0).returns == []
    assert first_episodes(d, 3).returns == d.returns and len(first_episodes(d, 3).actions) == 6


def test_score_matches_a_replay_of_the_copys_episodes():
    copy, teacher = rule_net(1.0, 0.0), rule_net(1.0, 0.5)
    val = recording(teacher, 2, seed=2)
    s = score(copy, teacher, val, n_eval=3, eval_seed=7)
    own = recording(copy, 3, seed=7)  # the same episodes, played again
    ask = bc.greedy(teacher)
    differs = [ask(o.numpy()) != a for o, a in zip(own.obs, own.actions.tolist())]
    assert s["returns"] == own.returns and s["return"] == pytest.approx(sum(own.returns) / 3)
    assert s["disagree"] == pytest.approx(sum(differs) / len(differs)) and 0 < s["disagree"] < 1
    assert s["val_acc"] == pytest.approx(bc.accuracy(copy, val.obs, val.actions))


def test_score_of_the_teacher_against_itself():
    teacher = rule_net(1.0, 0.5)
    s = score(teacher, teacher, recording(teacher, 1, seed=2), n_eval=2, eval_seed=3)
    assert s["disagree"] == 0.0 and s["val_acc"] == 1.0
