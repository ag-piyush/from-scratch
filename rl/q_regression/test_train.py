"""Tests for training and measuring a model on a fixed dataset, and for two checks to run first.

Covers rl/q_regression/train.py:
    train_epoch, evaluate, zero_baseline, overfit_batch

    uv run pytest rl/q_regression/test_train.py -k train_epoch
    uv run pytest rl/q_regression/test_train.py -k evaluate
    uv run pytest rl/q_regression/test_train.py -k "zero_baseline or overfit"

The contract
------------
    train_epoch(model, loader, optimizer, loss_fn=None) -> float
        One pass over `loader`. Put the model in training mode first, then for each batch (x, y)
        do one optimizer update on loss_fn(model(x), y). loss_fn defaults to nn.MSELoss(), which
        averages over the batch.
        Returns the epoch's mean loss per sample, as a Python float, over the samples the loader
        actually gave.

    evaluate(model, loader, loss_fn=None) -> float
        The model's mean loss per sample over `loader`, as a Python float, without training it:
        model in evaluation mode, nothing recorded for autograd (torch.no_grad), weights and
        gradients untouched. loss_fn defaults to nn.MSELoss(). Leaves the model in eval mode.

    zero_baseline(loader, loss_fn=None) -> float
        The mean loss per sample of always predicting 0, over `loader`, as a Python float. A freshly
        built network's outputs start close to 0, so its starting loss should be close to this; if
        it isn't, something is wired wrong. loss_fn defaults to nn.MSELoss().

    overfit_batch(model, x, y, optimizer, steps, loss_fn=None) -> list of floats
        `steps` updates on the one batch (x, y), model in training mode, and the loss before each
        update, as Python floats: losses[0] is the starting loss. A working model and loop drive it
        to almost zero, because a network this size can memorise a handful of rows; if it can't,
        there's a bug. loss_fn defaults to nn.MSELoss().
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from rl.dqn.q_net import QNet
import rl.q_regression.data as qd
import rl.q_regression.train as tr


def tiny_data():
    """5 rows, 2 features, 1 target; the targets make the three batches' losses very different."""
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    y = torch.tensor([[0.0], [1.0], [2.0], [10.0], [-10.0]])
    return TensorDataset(x, y)


def frozen_linear():
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    return model, torch.optim.SGD(model.parameters(), lr=0.0)  # lr 0: the weights never move


def per_sample_mse(model, x, y):
    with torch.no_grad():
        return ((model(x) - y) ** 2).mean(dim=1)


class CountingSGD(torch.optim.SGD):
    def __init__(self, params, lr):
        super().__init__(params, lr=lr)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure)


class GradRecordingSGD(torch.optim.SGD):
    """Remembers each parameter's .grad at the moment step() is called."""

    def __init__(self, params, lr):
        super().__init__(params, lr=lr)
        self.seen = []

    def step(self, closure=None):
        self.seen.append([p.grad.clone() for g in self.param_groups for p in g["params"]])
        return super().step(closure)


class ModeRecorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 1)
        self.modes = []
        self.grad_enabled = []

    def forward(self, x):
        self.modes.append(self.training)
        self.grad_enabled.append(torch.is_grad_enabled())
        return self.lin(x)


# ---------------------------------------------------------------- what it returns

def test_train_epoch_returns_python_float():
    model, opt = frozen_linear()
    out = tr.train_epoch(model, DataLoader(tiny_data(), batch_size=2), opt)
    assert type(out) is float


def test_train_epoch_returns_mean_per_sample_not_mean_of_batches():
    model, opt = frozen_linear()
    ds = tiny_data()
    out = tr.train_epoch(model, DataLoader(ds, batch_size=2), opt)  # batches of 2, 2, 1
    expected = per_sample_mse(model, ds.tensors[0], ds.tensors[1]).mean().item()
    assert abs(out - expected) < 1e-5


def test_train_epoch_averages_over_samples_seen():
    model, opt = frozen_linear()
    ds = tiny_data()
    out = tr.train_epoch(model, DataLoader(ds, batch_size=2, drop_last=True), opt)  # rows 0-3 only
    expected = per_sample_mse(model, ds.tensors[0][:4], ds.tensors[1][:4]).mean().item()
    assert abs(out - expected) < 1e-5


def test_train_epoch_uses_given_loss_fn():
    model, opt = frozen_linear()
    ds = tiny_data()
    out = tr.train_epoch(model, DataLoader(ds, batch_size=5), opt, loss_fn=nn.L1Loss())
    with torch.no_grad():
        expected = (model(ds.tensors[0]) - ds.tensors[1]).abs().mean().item()
    assert abs(out - expected) < 1e-5


# ---------------------------------------------------------------- how it trains

def test_train_epoch_one_update_per_batch():
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    opt = CountingSGD(model.parameters(), lr=0.01)
    tr.train_epoch(model, DataLoader(tiny_data(), batch_size=2), opt)
    assert opt.steps == 3


def test_train_epoch_each_update_uses_only_its_own_batch():
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    opt = GradRecordingSGD(model.parameters(), lr=0.0)
    ds = tiny_data()
    tr.train_epoch(model, DataLoader(ds, batch_size=2), opt)
    x, y = ds.tensors
    for k, (lo, hi) in enumerate([(0, 2), (2, 4), (4, 5)]):
        loss = nn.functional.mse_loss(model(x[lo:hi]), y[lo:hi])
        expected = torch.autograd.grad(loss, list(model.parameters()))
        for got, want in zip(opt.seen[k], expected):
            torch.testing.assert_close(got, want)


def test_train_epoch_puts_model_in_training_mode():
    torch.manual_seed(0)
    model = ModeRecorder()
    model.eval()
    tr.train_epoch(model, DataLoader(tiny_data(), batch_size=2),
                torch.optim.SGD(model.parameters(), lr=0.0))
    assert model.modes and all(model.modes)


def test_train_epoch_loss_falls_on_cliff_q_star():
    torch.manual_seed(0)
    model = QNet(48, 4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ds = qd.QStarDataset(qd.cliff_q_star(), qd.STATES)
    loader = qd.make_loader(ds, batch_size=8, shuffle=True, seed=0)
    losses = [tr.train_epoch(model, loader, opt) for _ in range(150)]
    assert losses[-1] < losses[0] / 20


# ---------------------------------------------------------------- evaluate

def test_evaluate_returns_python_float():
    model, _ = frozen_linear()
    assert type(tr.evaluate(model, DataLoader(tiny_data(), batch_size=2))) is float


def test_evaluate_returns_mean_per_sample():
    model, _ = frozen_linear()
    ds = tiny_data()
    out = tr.evaluate(model, DataLoader(ds, batch_size=2))  # batches of 2, 2, 1
    expected = per_sample_mse(model, ds.tensors[0], ds.tensors[1]).mean().item()
    assert abs(out - expected) < 1e-5


def test_evaluate_uses_given_loss_fn():
    model, _ = frozen_linear()
    ds = tiny_data()
    out = tr.evaluate(model, DataLoader(ds, batch_size=5), loss_fn=nn.L1Loss())
    with torch.no_grad():
        expected = (model(ds.tensors[0]) - ds.tensors[1]).abs().mean().item()
    assert abs(out - expected) < 1e-5


def test_evaluate_runs_in_eval_mode_without_autograd():
    torch.manual_seed(0)
    model = ModeRecorder()
    model.train()
    tr.evaluate(model, DataLoader(tiny_data(), batch_size=2))
    assert model.modes and not any(model.modes)
    assert not any(model.grad_enabled)
    assert not model.training


def test_evaluate_leaves_weights_and_grads_alone():
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    before = [p.clone() for p in model.parameters()]
    tr.evaluate(model, DataLoader(tiny_data(), batch_size=2))
    for p, b in zip(model.parameters(), before):
        assert torch.equal(p, b) and p.grad is None


# ---------------------------------------------------------------- zero_baseline

def test_zero_baseline_is_mean_loss_of_predicting_zero():
    ds = tiny_data()
    out = tr.zero_baseline(DataLoader(ds, batch_size=2))  # batches of 2, 2, 1
    assert type(out) is float
    assert abs(out - (ds.tensors[1] ** 2).mean().item()) < 1e-5  # (0 + 1 + 4 + 100 + 100) / 5 = 41


def test_zero_baseline_uses_given_loss_fn():
    ds = tiny_data()
    out = tr.zero_baseline(DataLoader(ds, batch_size=2), loss_fn=nn.L1Loss())
    assert abs(out - ds.tensors[1].abs().mean().item()) < 1e-5  # (0 + 1 + 2 + 10 + 10) / 5 = 4.6


def test_fresh_network_starts_near_the_zero_baseline():
    loader = DataLoader(qd.QStarDataset(qd.cliff_q_star(), qd.STATES), batch_size=37)
    base = tr.zero_baseline(loader)
    assert abs(base - 1031.18) < 0.01
    for seed in range(3):
        torch.manual_seed(seed)
        assert abs(tr.evaluate(QNet(48, 4), loader) - base) < 0.01 * base


# ---------------------------------------------------------------- overfit_batch

def eight_rows():
    ds = qd.QStarDataset(qd.cliff_q_star(), qd.STATES)
    return ds.x[[0, 5, 12, 20, 24, 30, 35, 36]], ds.y[[0, 5, 12, 20, 24, 30, 35, 36]]


def test_overfit_batch_returns_loss_before_each_update():
    torch.manual_seed(0)
    model = nn.Linear(48, 4)
    x, y = eight_rows()
    with torch.no_grad():
        start = nn.functional.mse_loss(model(x), y).item()
    losses = tr.overfit_batch(model, x, y, torch.optim.SGD(model.parameters(), lr=0.0), steps=5)
    assert len(losses) == 5 and all(type(v) is float for v in losses)
    assert all(abs(v - start) < 1e-4 for v in losses)  # lr 0: nothing moves


def test_overfit_batch_one_update_per_step_in_training_mode():
    torch.manual_seed(0)
    model = ModeRecorder()
    model.eval()
    opt = CountingSGD(model.parameters(), lr=0.01)
    x, y = tiny_data().tensors
    tr.overfit_batch(model, x, y, opt, steps=7)
    assert opt.steps == 7
    assert len(model.modes) == 7 and all(model.modes)


def test_overfit_batch_drives_eight_rows_to_almost_zero():
    torch.manual_seed(0)
    model = QNet(48, 4)
    x, y = eight_rows()
    losses = tr.overfit_batch(model, x, y, torch.optim.Adam(model.parameters(), lr=1e-2), steps=300)
    assert losses[-1] < losses[0] / 1000
