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

class QStarDataset(Dataset):
    """Q* as rows, one per state in `states`: the state one-hot in, its four Q* values out."""

    def __init__(self, q_star, states):
        idx = list(states)
        self.x = torch.eye(cw.N_STATES, dtype=torch.float32)[idx]  # (len(states), 48)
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