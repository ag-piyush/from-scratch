"""Tests for Cliff Walking's Q* as a supervised dataset, written before the implementation.

Covers rl/q_regression/data.py:
    cliff_q_star, STATES, QStarDataset, make_loader

    uv run pytest rl/q_regression/test_data.py -k q_star
    uv run pytest rl/q_regression/test_data.py -k dataset
    uv run pytest rl/q_regression/test_data.py -k loader

The contract
------------
    cliff_q_star(gamma=1.0) -> np.ndarray (48, 4)
        Exact Q* by value iteration on the grid's model. Rows for G and the cliff cells are 0:
        nobody ever stands there.
    STATES = [0, 1, ..., 36]
        Every state the agent can stand in: the three rows above the cliff, plus S = 36.

    QStarDataset(q_star, states)
        A map-style torch Dataset (subclass torch.utils.data.Dataset): one row per state in
        `states`, in that order.
            len(ds)  == len(states)
            ds[i] -> (x, y)
                x  float32 (48,)  one-hot of states[i]
                y  float32 (4,)   q_star[states[i]]
        Build both tensors once in __init__, as copies, so a later change to q_star can't leak in;
        __getitem__ only indexes them.

    make_loader(dataset, batch_size, shuffle, seed=None, drop_last=False) -> torch DataLoader
        shuffle=True: a new random order every epoch (every `for batch in loader`), and the same
        sequence of orders for the same seed. seed=None: a different sequence on every call.
        shuffle=False: the stored order, every epoch.
        drop_last=True: leave out the last batch if it would be short.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

import rl.q_regression.data as qd


def epoch_order(loader):
    """One epoch over a dataset of row ids: the ids in the order they came, batch by batch."""
    return [batch[0].tolist() for batch in loader]


def ids(n):
    """A dataset whose row i is just the number i, so a batch shows which rows it holds."""
    return TensorDataset(torch.arange(n))


# ---------------------------------------------------------------- Q* from value iteration

def test_q_star_shape_and_states():
    q = qd.cliff_q_star()
    assert q.shape == (48, 4)
    assert qd.STATES == list(range(37))


def test_q_star_hand_values():
    q = qd.cliff_q_star()
    # From S: north starts the 13-step path; south and west hit the wall (-1, stay at S, worth -13);
    # east steps into the cliff (-100, back to S).
    np.testing.assert_allclose(q[36], [-13.0, -14.0, -113.0, -14.0])
    # Just above G: one step south and it's over.
    assert q[35, 1] == -1.0
    # Top-left corner is the farthest state from G.
    assert q[0].max() == -14.0
    # Nobody stands on G or the cliff.
    assert np.all(q[37:] == 0.0)


# ---------------------------------------------------------------- QStarDataset

def test_dataset_is_a_torch_dataset():
    assert isinstance(qd.QStarDataset(qd.cliff_q_star(), qd.STATES), Dataset)


def test_dataset_len():
    q = qd.cliff_q_star()
    assert len(qd.QStarDataset(q, qd.STATES)) == 37
    assert len(qd.QStarDataset(q, [3, 7])) == 2


def test_dataset_item_shapes_and_dtypes():
    x, y = qd.QStarDataset(qd.cliff_q_star(), qd.STATES)[0]
    assert x.shape == (48,) and x.dtype == torch.float32
    assert y.shape == (4,) and y.dtype == torch.float32


def test_dataset_rows_follow_states_order():
    q = qd.cliff_q_star()
    states = [35, 36, 0]
    ds = qd.QStarDataset(q, states)
    for i, s in enumerate(states):
        x, y = ds[i]
        expected_x = torch.zeros(48)
        expected_x[s] = 1.0
        torch.testing.assert_close(x, expected_x)
        torch.testing.assert_close(y, torch.tensor(q[s], dtype=torch.float32))


def test_dataset_keeps_its_own_copy():
    q = qd.cliff_q_star()
    ds = qd.QStarDataset(q, qd.STATES)
    before = ds[36][1].clone()
    q[36] = 999.0
    torch.testing.assert_close(ds[36][1], before)


def test_dataset_batches_stack_in_a_dataloader():
    ds = qd.QStarDataset(qd.cliff_q_star(), qd.STATES)
    x, y = next(iter(DataLoader(ds, batch_size=8)))
    assert x.shape == (8, 48) and y.shape == (8, 4)


# ---------------------------------------------------------------- make_loader

def test_loader_is_a_dataloader():
    assert isinstance(qd.make_loader(ids(10), batch_size=4, shuffle=True, seed=0), DataLoader)


def test_loader_batch_sizes():
    order = epoch_order(qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=0))
    assert [len(b) for b in order] == [8, 8, 8, 8, 5]


def test_loader_drop_last():
    order = epoch_order(qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=0, drop_last=True))
    assert [len(b) for b in order] == [8, 8, 8, 8]


def test_loader_every_row_once_per_epoch():
    loader = qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=0)
    for _ in range(3):
        seen = [i for b in epoch_order(loader) for i in b]
        assert sorted(seen) == list(range(37))


def test_loader_reshuffles_every_epoch():
    loader = qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=0)
    first, second = epoch_order(loader), epoch_order(loader)
    assert first != second


def test_loader_same_seed_same_orders():
    a = qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=3)
    b = qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=3)
    assert epoch_order(a) == epoch_order(b)
    assert epoch_order(a) == epoch_order(b)  # the second epoch too


def test_loader_different_seed_different_order():
    a = qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=3)
    b = qd.make_loader(ids(37), batch_size=8, shuffle=True, seed=4)
    assert epoch_order(a) != epoch_order(b)


def test_loader_no_seed_is_random():
    a = qd.make_loader(ids(37), batch_size=8, shuffle=True)
    b = qd.make_loader(ids(37), batch_size=8, shuffle=True)
    assert epoch_order(a) != epoch_order(b)


def test_loader_no_shuffle_keeps_stored_order():
    loader = qd.make_loader(ids(10), batch_size=4, shuffle=False, seed=0)
    for _ in range(2):
        assert epoch_order(loader) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]