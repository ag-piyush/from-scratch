"""One training epoch over a fixed dataset. Contract in test_train.py.

    uv run pytest rl/q_regression/test_train.py
"""

from torch import nn
import torch


def train_epoch(model, loader, optimizer, loss_fn=None):
    """One pass over `loader`, with one optimizer update per batch.

    loss_fn defaults to nn.MSELoss(), the mean over the batch. Returns the epoch's mean loss per
    sample, as a Python float, over the samples the loader actually gave.
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss(reduction="mean")

    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        x, y = batch
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)  # Multiply by batch size to get total loss
        total_samples += x.size(0)

    mean_loss = total_loss / total_samples if total_samples > 0 else float('nan')
    return mean_loss

def train_epochs(model, loader, optimizer, epochs, loss_fn=None):
    """Train the model for `epochs` passes over `loader`, returning each epoch's mean loss per sample
    as a list of Python floats."""
    losses = []
    for _ in range(epochs):
        epoch_loss = train_epoch(model, loader, optimizer, loss_fn)
        losses.append(epoch_loss)
    return losses

def evaluate(model, loader, loss_fn=None):
    """Evaluate the model on the dataset provided by `loader`.

    loss_fn defaults to nn.MSELoss(), the mean over the batch. Returns the mean loss per sample,
    as a Python float, over the samples the loader actually gave.
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss(reduction="mean")

    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            x, y = batch
            y_pred = model(x)
            loss = loss_fn(y_pred, y)

            total_loss += loss.item() * x.size(0)  # Multiply by batch size to get total loss
            total_samples += x.size(0)

    mean_loss = total_loss / total_samples if total_samples > 0 else float('nan')
    return mean_loss

def zero_baseline(loader, loss_fn=None):
    """Evaluate the zero baseline on the dataset provided by `loader`.

    loss_fn defaults to nn.MSELoss(), the mean over the batch. Returns the mean loss per sample,
    as a Python float, over the samples the loader actually gave.
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss(reduction="mean")

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        x, y = batch
        y_pred = torch.zeros_like(y)  # Zero baseline prediction
        loss = loss_fn(y_pred, y)

        total_loss += loss.item() * x.size(0)  # Multiply by batch size to get total loss
        total_samples += x.size(0)

    mean_loss = total_loss / total_samples if total_samples > 0 else float('nan')
    return mean_loss

def overfit_batch(model, x, y, optimizer, steps, loss_fn=None):
    """Train the model on a single batch (x, y) for `steps` steps.

    loss_fn defaults to nn.MSELoss(), the mean over the batch. Returns the loss before each update,
    as a list of Python floats.
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss(reduction="mean")

    model.train()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return losses