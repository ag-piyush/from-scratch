"""Keeping the weights from the epoch with the lowest validation loss. Contract in test_checkpoint.py.

    uv run pytest rl/q_regression/test_checkpoint.py
"""
import torch


class BestCheckpoint:
    """A copy of a model's weights from the epoch with the lowest validation loss so far."""

    def __init__(self):
        self.best_val = float('inf')
        self.state = None
        self.epoch = None

    def update(self, model, val_loss, epoch):
        """On a strict new low, keep a copy of the weights and return True; otherwise return False."""
        if val_loss < self.best_val:
            self.best_val = val_loss
            self.state = {k: v.clone() for k, v in model.state_dict().items()}
            self.epoch = epoch
            return True
        return False

    def restore(self, model):
        """Load the kept weights back into `model`."""
        if self.state is not None:
            model.load_state_dict(self.state)
        else:
            raise RuntimeError("No best weights to restore; call update() first.")

    def save(self, path):
        """Write the kept weights, their epoch and their validation loss to `path`."""
        if self.state is not None:
            torch.save({
                'epoch': self.epoch,
                'best_val': self.best_val,
                'model': self.state
            }, path)
        else:
            raise RuntimeError("No best weights to save; call update() first.")