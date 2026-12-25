"""Behaviour cloning: record an expert, split the recording by episode, train a copy of the expert
with cross-entropy on its (observation, action) pairs, and score the copy. Contract in test_bc.py's
docstring.

    uv run pytest rl/behaviour_cloning/test_bc.py -k greedy
    uv run pytest rl/behaviour_cloning/test_bc.py -k rollout
    uv run pytest rl/behaviour_cloning/test_bc.py -k split
    uv run pytest rl/behaviour_cloning/test_bc.py -k accuracy
    uv run pytest rl/behaviour_cloning/test_bc.py -k train_bc
    uv run pytest rl/behaviour_cloning/test_bc.py -k relabel
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

import rl.q_regression.data as qd
import rl.q_regression.train as tr


class Demos(NamedTuple):
    """A recording, one row per step."""

    obs: torch.Tensor      # (N, obs_dim) float32: the observation each action was chosen from
    actions: torch.Tensor  # (N,) int64: the action chosen
    episode: torch.Tensor  # (N,) int64: which episode the row belongs to, 0, 1, 2, ... in play order
    returns: list          # one Python float per episode: its total reward


def greedy(net):
    """A policy act(obs) -> int that plays the network's highest output for one observation.
    Turns a network into a policy for rollout. The network is not frozen, so it can be trained while
    being rolled out, but the policy will see the network's current weights at each step."""
    def act(obs):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)  # (1, obs_dim)
        with torch.no_grad():
            q_values = net(x)[0]      # (n_actions,): Q-values for the expert, logits for a copy
        return int(q_values.argmax().item())
    return act


def rollout(env, act, n_episodes, seed=None):
    """Play n_episodes episodes with act and record them as Demos. Only the first reset is seeded,
    so the same seed replays the same episodes."""
    obs_list, action_list, episode_list, returns = [], [], [], []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed) if episode == 0 else env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = act(obs)
            obs_list.append(np.array(obs, dtype=np.float32))  # a copy: some envs reuse one array
            action_list.append(action)
            episode_list.append(episode)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated
        returns.append(total_reward)

    return Demos(
        obs=torch.tensor(np.asarray(obs_list), dtype=torch.float32),
        actions=torch.tensor(np.asarray(action_list), dtype=torch.int64),
        episode=torch.tensor(np.asarray(episode_list), dtype=torch.int64),
        returns=returns
    )


def split_episodes(demos, n_val, seed):
    """Hold out n_val whole episodes, picked at random from seed. Returns (train, val) Demos; in each,
    the episodes keep their original order and are renumbered 0, 1, 2, ..."""
    n_episodes = len(demos.returns)
    if not 0 < n_val < n_episodes:
        raise ValueError(f"n_val must be between 1 and {n_episodes - 1}, got {n_val}")
    rng = np.random.default_rng(seed)
    val_ids = np.sort(rng.choice(n_episodes, size=n_val, replace=False))
    train_ids = np.setdiff1d(np.arange(n_episodes), val_ids)

    def take(ids):
        """The rows of the episodes in ids (sorted), renumbered 0, 1, 2, ... in that order."""
        episode = demos.episode.numpy()
        mask = np.isin(episode, ids)
        renumbered = np.searchsorted(ids, episode[mask])  # ids is sorted, so ids[k] becomes k
        rows = torch.from_numpy(mask)
        return Demos(
            obs=demos.obs[rows],
            actions=demos.actions[rows],
            episode=torch.as_tensor(renumbered, dtype=torch.int64),
            returns=[demos.returns[i] for i in ids],
        )

    return take(train_ids), take(val_ids)


def accuracy(net, obs, actions):
    """Fraction of rows where the network's highest output is the given action, as a Python float."""
    with torch.no_grad():
        q_values = net(obs)      # (N, n_actions)
        predicted_actions = q_values.argmax(dim=1)  # (N,)
        correct_predictions = (predicted_actions == actions).sum().item()
        total_predictions = actions.size(0)
        return correct_predictions / total_predictions if total_predictions > 0 else float('nan')


def train_bc(net, demos, epochs, batch_size, optimizer, seed):
    """Behaviour cloning: cross-entropy against the recorded actions, reshuffled every epoch from
    seed. Returns each epoch's mean loss per sample."""
    dataset = TensorDataset(demos.obs, demos.actions)
    loader = qd.make_loader(dataset, batch_size=batch_size, shuffle=True, seed=seed)
    loss_fn = nn.CrossEntropyLoss(reduction="mean")
    return tr.train_epochs(net, loader, optimizer, epochs, loss_fn)


def relabel(net, demos):
    """The same rows as demos, with each action replaced by the network's action with the highest output
    for that observation. Returns, obs and episode are carried over unchanged."""
    with torch.no_grad():
        actions = net(demos.obs).argmax(dim=1)
    return demos._replace(actions=actions)
