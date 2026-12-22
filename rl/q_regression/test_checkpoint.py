"""Tests for keeping the weights from the epoch with the lowest validation loss.

Covers rl/q_regression/checkpoint.py:
    BestCheckpoint

    uv run pytest rl/q_regression/test_checkpoint.py

The contract
------------
    ckpt = BestCheckpoint()
        ckpt.best_val = math.inf, ckpt.epoch = None, ckpt.state = None until the first update.

    ckpt.update(model, val_loss, epoch) -> bool
        If val_loss is strictly lower than ckpt.best_val: record val_loss and epoch, store a copy of
        model.state_dict(), and return True. Otherwise change nothing and return False.
        The copy has to be a photo, not a view: model.state_dict() hands back the model's own
        tensors, which keep changing as training goes on.

    ckpt.restore(model)
        Loads the stored weights into `model`. RuntimeError if nothing has been stored yet.
        Evaluating the restored model on the validation data gives back best_val.

    ckpt.save(path)
        torch.save of {"model": the stored state, "epoch": ..., "best_val": ...}, readable with
        torch.load(path, weights_only=True). RuntimeError if nothing has been stored yet.
"""

import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import rl.q_regression.data as qd
import rl.q_regression.train as tr
from rl.dqn.q_net import QNet
import rl.q_regression.checkpoint as ck


def weights(model):
    return [p.detach().clone() for p in model.parameters()]


def nudge(model, amount=1.0):
    with torch.no_grad():
        for p in model.parameters():
            p.add_(amount)


def test_starts_empty():
    ckpt = ck.BestCheckpoint()
    assert ckpt.best_val == math.inf and ckpt.epoch is None and ckpt.state is None


def test_update_keeps_only_strict_improvements():
    torch.manual_seed(0)
    model, ckpt = nn.Linear(2, 1), ck.BestCheckpoint()
    results = [ckpt.update(model, v, e) for e, v in enumerate([5.0, 3.0, 4.0, 2.0, 2.0, 2.5], start=1)]
    assert results == [True, True, False, True, False, False]
    assert ckpt.best_val == 2.0 and ckpt.epoch == 4


def test_update_stores_a_photo_not_a_view():
    torch.manual_seed(0)
    model, ckpt = nn.Linear(2, 1), ck.BestCheckpoint()
    ckpt.update(model, 1.0, epoch=1)
    saved = weights(model)
    nudge(model)  # training goes on and changes the weights in place
    for stored, s in zip(ckpt.state.values(), saved):
        torch.testing.assert_close(stored, s)


def test_rejected_update_leaves_the_photo_alone():
    torch.manual_seed(0)
    model, ckpt = nn.Linear(2, 1), ck.BestCheckpoint()
    ckpt.update(model, 1.0, epoch=1)
    saved = weights(model)
    nudge(model)
    assert ckpt.update(model, 2.0, epoch=2) is False
    for stored, s in zip(ckpt.state.values(), saved):
        torch.testing.assert_close(stored, s)


def test_restore_loads_the_best_weights_back():
    torch.manual_seed(0)
    model, ckpt = nn.Linear(2, 1), ck.BestCheckpoint()
    ckpt.update(model, 1.0, epoch=1)
    saved = weights(model)
    nudge(model)
    ckpt.restore(model)
    for p, s in zip(model.parameters(), saved):
        torch.testing.assert_close(p, s)


def test_restore_before_any_update_raises():
    with pytest.raises(RuntimeError):
        ck.BestCheckpoint().restore(nn.Linear(2, 1))


def test_save_writes_state_epoch_and_best_val(tmp_path):
    torch.manual_seed(0)
    model, ckpt = nn.Linear(2, 1), ck.BestCheckpoint()
    ckpt.update(model, 0.5, epoch=3)
    ckpt.save(tmp_path / "best.pt")
    loaded = torch.load(tmp_path / "best.pt", weights_only=True)
    assert set(loaded) == {"model", "epoch", "best_val"}
    assert loaded["epoch"] == 3 and loaded["best_val"] == 0.5
    for k, v in model.state_dict().items():
        torch.testing.assert_close(loaded["model"][k], v)


def test_save_before_any_update_raises(tmp_path):
    with pytest.raises(RuntimeError):
        ck.BestCheckpoint().save(tmp_path / "best.pt")


def test_restored_model_scores_best_val_again_after_more_training():
    torch.manual_seed(0)
    train_ds, val_ds = qd.make_split(qd.cliff_q_star(), qd.STATES, 7, seed=1, kind="coords")
    loader = qd.make_loader(train_ds, batch_size=8, shuffle=True, seed=1)
    val_loader = DataLoader(val_ds, batch_size=len(val_ds))
    model = QNet(2, 4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ckpt = ck.BestCheckpoint()
    for epoch in range(1, 151):
        tr.train_epoch(model, loader, opt)
        ckpt.update(model, tr.evaluate(model, val_loader), epoch)
    assert ckpt.epoch < 150  # the lowest validation loss came before the end
    assert tr.evaluate(model, val_loader) > ckpt.best_val
    ckpt.restore(model)
    assert abs(tr.evaluate(model, val_loader) - ckpt.best_val) < 1e-6
