"""Tests for the actor-critic run script: every setting starts from the same policy as REINFORCE and
plays the same first batch, the settings differ only where they say, a run repeats exactly, and the
grades at the two ends of full-length episodes are picked out of the batch correctly.

Covers rl/policy_gradient/run_actor_critic.py: SETTINGS, run, full_episode_edges, start_values

    uv run pytest rl/policy_gradient/test_run_actor_critic.py
"""

import torch
from torch import nn

import rl.policy_gradient.run_actor_critic as rac
import rl.policy_gradient.run_reinforce as rr
from rl.policy_gradient.actor_critic import Transitions
from rl.policy_gradient.run_actor_critic import SETTINGS, full_episode_edges, run, start_values


def fake_episode(T):
    return Transitions(obs=torch.zeros(T, 4), actions=torch.zeros(T, dtype=torch.int64), rewards=torch.ones(T),
                       next_obs=torch.zeros(T, 4), terminated=torch.zeros(T, dtype=torch.bool))


def test_every_setting_plays_reinforces_first_batch():
    plain = rr.run(seed=2, iterations=1, batch=3, lr=1e-2)
    for kwargs in SETTINGS.values():
        out = run(seed=2, iterations=1, batch=3, lr=1e-2, **kwargs)
        assert out["returns"][0] == plain["returns"][0]


def test_settings_differ_only_where_they_say():
    assert SETTINGS == {
        "actor-critic": {"critic_steps": 20, "bootstrap_at_time_limit": True},
        "time limit counted as a fall": {"critic_steps": 20, "bootstrap_at_time_limit": False},
        "one critic step per batch": {"critic_steps": 1, "bootstrap_at_time_limit": True},
    }


def test_run_passes_each_setting_to_training(monkeypatch):
    seen = []
    real = rac.train_actor_critic

    def recording(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(rac, "train_actor_critic", recording)
    for kwargs in SETTINGS.values():
        run(seed=0, iterations=1, batch=1, lr=1e-2, **kwargs)
    assert [(k["critic_steps"], k["bootstrap_at_time_limit"], k["gamma"]) for k in seen] == [
        (20, True, 0.99), (20, False, 0.99), (1, True, 0.99)]


def test_run_repeats_exactly():
    a = run(seed=1, iterations=2, batch=2, lr=1e-2)
    b = run(seed=1, iterations=2, batch=2, lr=1e-2)
    assert a == b
    assert len(a["returns"]) == 2 and len(a["mean_delta"]) == 2 and len(a["start_values"]) == 20
    assert {"full_first_delta", "full_last_delta", "full_final_delta", "full_episodes"} <= set(a)


def test_full_episode_edges_picks_only_full_length_episodes():
    episodes = [fake_episode(4), fake_episode(6), fake_episode(6)]  # rows 0-3, 4-9, 10-15
    first, last = full_episode_edges(episodes, torch.arange(16, dtype=torch.float32), length=6, n=2)
    assert first == [4.0, 5.0, 10.0, 11.0]
    assert last == [8.0, 9.0, 14.0, 15.0]


def test_full_episode_edges_with_no_full_episode_is_empty():
    first, last = full_episode_edges([fake_episode(3), fake_episode(2)], torch.ones(5), length=6, n=2)
    assert first == [] and last == []


def test_start_values_reads_the_critic_on_the_evaluation_starts():
    class FirstFeature(nn.Module):
        def forward(self, x):
            return x[:, :1]

    a = start_values(FirstFeature())
    assert len(a) == 20 and a == start_values(FirstFeature())  # the same starts every time
    assert all(abs(v) <= 0.05 for v in a)  # CartPole starts the cart within 0.05 of the centre
