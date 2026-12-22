"""Cliff Walking's Q* as a supervised dataset: one row per state, the state one-hot in, its four Q*
values out. Contract in test_data.py.

    uv run pytest rl/q_regression/test_data.py
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rl.tabular import cliff_walking as cw
from rl.tabular.dp import value_iteration
from rl.tabular.operators import q_from_v

# Every state the agent can stand in: the three rows above the cliff (0..35), plus S = 36.
STATES = list(range(cw.START + 1))


def cliff_q_star(gamma=1.0):
    """Exact Q* for Cliff Walking, shape (48, 4), by value iteration on the grid's model.

    The model is read off cliff_walking.step. G and the cliff cells are absorbing with reward 0,
    so their rows of Q* are 0 (nobody ever stands there) and value iteration converges at gamma = 1.
    """
    S, A = cw.N_STATES, cw.N_ACTIONS
    p = np.zeros((S, A, S))
    R = np.zeros((S, A))
    for s in range(S):
        for a in range(A):
            if s == cw.GOAL or cw.START < s < cw.GOAL:
                p[s, a, s] = 1.0
                continue
            s_next, r, _ = cw.step(s, a)
            p[s, a, s_next] = 1.0
            R[s, a] = r
    _, v, _ = value_iteration(p, R, gamma, tol=1e-9)
    return q_from_v(p, R, v, gamma)

def features(states, kind="one_hot"):
    """The network's input for each state: one row per state, float32.

    "one_hot": (N, 48), the one-hot of each state.
    "coords":  (N, 2), each state's (row, column) on the 4 x 12 grid; row 0 is the top row.
    """
    idx = list(states)
    if kind == "one_hot":
        return torch.eye(cw.N_STATES, dtype=torch.float32)[idx]
    if kind == "coords":
        t = torch.tensor(idx)
        return torch.stack([t // cw.N_COLS, t % cw.N_COLS], dim=1).float()
    raise ValueError(f"unknown kind {kind!r}")

class QStarDataset(Dataset):
    """Q* as rows, one per state in `states`: the state one-hot in, its four Q* values out."""

    def __init__(self, q_star, states, kind="one_hot", mean=None, std=None):
        idx = list(states)
        self.mean = mean
        self.std = std
        self.x = features(states, kind=kind)
        self.x = (self.x - mean) / std if mean is not None and std is not None else self.x
        self.y = torch.tensor(np.asarray(q_star)[idx], dtype=torch.float32)  # (len(states), 4)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

def make_loader(dataset, batch_size, shuffle, seed=None, drop_last=False):
    """A torch DataLoader over `dataset`, with the given batch_size and shuffle.

    shuffle=True: a new random order every epoch (every `for batch in loader`), and the same
    sequence of orders for the same seed. seed=None: a different sequence on every call.
    shuffle=False: the stored order, every epoch.
    drop_last=True: leave out the last batch if it would be short.
    """
    if shuffle:
        if seed is not None:
            generator = torch.Generator()
            generator.manual_seed(seed)
            return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last, generator=generator)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    else:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=drop_last)

def split_states(states, n_val, seed):
    """Split `states` into train and validation sets, with `n_val` states in the validation set.

    The split is random but reproducible with the same seed.
    """
    if 0 < n_val < len(states):
        generator = torch.Generator()
        generator.manual_seed(seed)
        perm = torch.randperm(len(states), generator=generator)
        val_states = sorted([states[i] for i in perm[:n_val]])
        train_states = sorted([states[i] for i in perm[n_val:]])
        return train_states, val_states
    raise ValueError(f"n_val {n_val} must be in (0, {len(states)})")

def make_split(q_star, states, n_val, seed, kind="one_hot"):
    """Split `states` into train and validation sets, and return two QStarDatasets."""
    train, val = split_states(states, n_val, seed)

    if kind == "coords":
        train_x = features(train, kind=kind)
        mean = train_x.mean(dim=0)
        std = train_x.std(dim=0)
    else:
        mean = None
        std = None
    train_dataset = QStarDataset(q_star, train, kind=kind, mean=mean, std=std)
    val_dataset = QStarDataset(q_star, val, kind=kind, mean=mean, std=std)
    return train_dataset, val_dataset