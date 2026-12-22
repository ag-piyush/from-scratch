"""Tests for Cliff Walking's Q* as a supervised dataset, written before the implementation.

Covers rl/q_regression/data.py:
    cliff_q_star, STATES, QStarDataset, make_loader, features, split_states, make_split

    uv run pytest rl/q_regression/test_data.py -k q_star
    uv run pytest rl/q_regression/test_data.py -k dataset
    uv run pytest rl/q_regression/test_data.py -k loader
    uv run pytest rl/q_regression/test_data.py -k features
    uv run pytest rl/q_regression/test_data.py -k split

The contract
------------
    cliff_q_star(gamma=1.0) -> np.ndarray (48, 4)
        Exact Q* by value iteration on the grid's model. Rows for G and the cliff cells are 0:
        nobody ever stands there.
    STATES = [0, 1, ..., 36]
        Every state the agent can stand in: the three rows above the cliff, plus S = 36.

    features(states, kind="one_hot") -> float32 tensor, one row per state
        "one_hot": (N, 48), the one-hot of each state.
        "coords":  (N, 2), each state's (row, column) on the 4 x 12 grid; row 0 is the top row.
        Any other kind: ValueError.

    QStarDataset(q_star, states, kind="one_hot", mean=None, std=None)
        A map-style torch Dataset (subclass torch.utils.data.Dataset): one row per state in
        `states`, in that order.
            len(ds)  == len(states)
            ds[i] -> (x, y)
                x  float32, features(states, kind)[i], normalised as (x - mean) / std when a
                   mean is given (one-hot: (48,), coords: (2,))
                y  float32 (4,)   q_star[states[i]]
            ds.mean, ds.std   the statistics it was given (None if none)
        Build both tensors once in __init__, as copies, so a later change to q_star can't leak in;
        __getitem__ only indexes them.

    split_states(states, n_val, seed) -> (train_states, val_states)
        Holds out n_val of `states` for validation, chosen at random but the same for the same
        seed. Both lists sorted, no state in both, and together they are all of `states`.
        ValueError unless 0 < n_val < len(states).

    make_split(q_star, states, n_val, seed, kind="one_hot") -> (train_ds, val_ds)
        Splits with split_states, then builds a QStarDataset for each side. For "coords", both
        are normalised with the mean and standard deviation (torch's default x.std(dim=0)) of
        the TRAINING states' features only: the validation states must stay unseen, statistics
        included. One-hot inputs are not normalised.

    make_loader(dataset, batch_size, shuffle, seed=None, drop_last=False) -> torch DataLoader
        shuffle=True: a new random order every epoch (every `for batch in loader`), and the same
        sequence of orders for the same seed. seed=None: a different sequence on every call.
        shuffle=False: the stored order, every epoch.
        drop_last=True: leave out the last batch if it would be short.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

import pytest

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


# ---------------------------------------------------------------- features

def test_features_one_hot():
    x = qd.features([35, 36, 0])
    assert x.dtype == torch.float32 and x.shape == (3, 48)
    torch.testing.assert_close(x, torch.eye(48)[[35, 36, 0]])


def test_features_coords():
    x = qd.features([0, 11, 12, 36, 35], "coords")
    assert x.dtype == torch.float32
    torch.testing.assert_close(x, torch.tensor([[0.0, 0.0], [0.0, 11.0], [1.0, 0.0], [3.0, 0.0], [2.0, 11.0]]))


def test_features_unknown_kind_raises():
    with pytest.raises(ValueError):
        qd.features([0], "pixels")


def test_dataset_takes_features_and_normalises_with_given_stats():
    q = qd.cliff_q_star()
    plain = qd.QStarDataset(q, [36, 0], "coords")
    torch.testing.assert_close(plain[0][0], torch.tensor([3.0, 0.0]))
    assert plain.mean is None and plain.std is None
    mean, std = torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0])
    ds = qd.QStarDataset(q, [36, 0], "coords", mean, std)
    torch.testing.assert_close(ds[0][0], torch.tensor([1.0, -0.5]))   # ([3, 0] - [1, 2]) / [2, 4]
    torch.testing.assert_close(ds[1][0], torch.tensor([-0.5, -0.5]))  # ([0, 0] - [1, 2]) / [2, 4]
    torch.testing.assert_close(ds.mean, mean)
    torch.testing.assert_close(ds[0][1], torch.tensor(q[36], dtype=torch.float32))


# ---------------------------------------------------------------- split_states

def test_split_sizes_and_cover():
    train, val = qd.split_states(qd.STATES, 7, seed=0)
    assert len(train) == 30 and len(val) == 7
    assert not set(train) & set(val)
    assert sorted(train + val) == qd.STATES


def test_split_lists_are_sorted():
    train, val = qd.split_states(qd.STATES, 7, seed=0)
    assert train == sorted(train) and val == sorted(val)


def test_split_same_seed_same_split():
    assert qd.split_states(qd.STATES, 7, seed=5) == qd.split_states(qd.STATES, 7, seed=5)


def test_split_different_seed_different_split():
    assert qd.split_states(qd.STATES, 7, seed=5)[1] != qd.split_states(qd.STATES, 7, seed=6)[1]


def test_split_is_not_just_the_last_states():
    vals = {tuple(qd.split_states(qd.STATES, 7, seed=s)[1]) for s in range(5)}
    assert len(vals) > 1 and (30, 31, 32, 33, 34, 35, 36) not in vals


def test_split_rejects_bad_n_val():
    for n_val in (0, 37):
        with pytest.raises(ValueError):
            qd.split_states(qd.STATES, n_val, seed=0)


# ---------------------------------------------------------------- make_split

def test_make_split_rows_follow_the_split():
    q = qd.cliff_q_star()
    train, val = qd.split_states(qd.STATES, 7, seed=2)
    train_ds, val_ds = qd.make_split(q, qd.STATES, 7, seed=2)
    assert len(train_ds) == 30 and len(val_ds) == 7
    torch.testing.assert_close(val_ds.y, torch.tensor(q[val], dtype=torch.float32))
    torch.testing.assert_close(train_ds.y, torch.tensor(q[train], dtype=torch.float32))


def test_make_split_leaves_one_hot_alone():
    train_ds, val_ds = qd.make_split(qd.cliff_q_star(), qd.STATES, 7, seed=2)
    _, val = qd.split_states(qd.STATES, 7, seed=2)
    torch.testing.assert_close(val_ds.x, torch.eye(48)[val])
    assert train_ds.mean is None and val_ds.mean is None


def test_make_split_coords_uses_training_stats_only():
    train, val = qd.split_states(qd.STATES, 7, seed=0)
    train_ds, val_ds = qd.make_split(qd.cliff_q_star(), qd.STATES, 7, seed=0, kind="coords")
    raw_train, raw_val = qd.features(train, "coords"), qd.features(val, "coords")
    mean, std = raw_train.mean(dim=0), raw_train.std(dim=0)
    torch.testing.assert_close(train_ds.mean, mean)
    torch.testing.assert_close(train_ds.std, std)
    torch.testing.assert_close(val_ds.x, (raw_val - mean) / std)    # the training mean, not its own
    torch.testing.assert_close(train_ds.x.mean(dim=0), torch.zeros(2), atol=1e-5, rtol=0)
    torch.testing.assert_close(train_ds.x.std(dim=0), torch.ones(2))
