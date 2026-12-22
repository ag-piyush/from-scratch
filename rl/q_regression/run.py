"""Fit Cliff Walking's Q* with the DQN Q-network, one epoch at a time, and watch the batches go by.

    uv run python -m rl.q_regression.run                          # all 37 states, one-hot, shuffled
    uv run python -m rl.q_regression.run --live                   # same, played back in your browser
    uv run python -m rl.q_regression.run --live --no-shuffle      # stored order, every epoch
    uv run python -m rl.q_regression.run --val 7                  # hold out 7 states for validation
    uv run python -m rl.q_regression.run --val 7 --features coords   # (row, column) in, not one-hot
    uv run python -m rl.q_regression.run --check                  # two sanity checks before training
    uv run python -m rl.q_regression.run --val 7 --features coords --seed 1 --keep-best
                                                                  # end on the best epoch's weights

Prints the epoch loss at a few checkpoints, then how close the network got: the largest and mean
|Q - Q*|, and in how many states the network's greedy action is an optimal one. With --val, the
held-out states are reported separately, next to the validation loss after every epoch.

--check first compares a fresh network's loss with the loss of always predicting 0 (they should be
close), then trains a fresh network on one batch for 300 updates (its loss should reach almost 0).

--keep-best (needs --val) keeps a copy of the weights from the epoch with the lowest validation loss
and puts them back at the end, then evaluates again to confirm the same validation loss.

--live serves live.html (through rl/dqn/live.py) at http://127.0.0.1:8765/ and streams every update:
which states the batch held and the network's Q for every state afterwards. Training takes a
second or two, so the page plays the run back at its own pace, with a slider.
"""

import argparse
import dataclasses
import math
import pathlib
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import rl.q_regression.data as qd
import rl.q_regression.train as tr
from rl.dqn.q_net import QNet

EPOCHS = 300
BATCH_SIZE = 8
LR = 1e-2
PAGE = pathlib.Path(__file__).with_name("live.html")


class Recorder:
    """Watches a run without changing it.

    Stands in for the loader, so it sees which states each batch holds (by matching each input row
    to the inputs of all 37 states), and hooks the optimizer, so after every update it can read the
    network's Q for every state. Both reads happen outside autograd and draw no random numbers.
    """

    def __init__(self, loader, net, optimizer, x_all, on_step):
        self.loader, self.net, self.x_all, self.on_step = loader, net, x_all, on_step
        self.dataset = loader.dataset
        self.batch, self.k = None, 0
        self.handle = optimizer.register_step_post_hook(self._after_step)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.k = 0
        for x, y in self.loader:
            self.batch = torch.cdist(x, self.x_all).argmin(dim=1).tolist()
            yield x, y

    def _after_step(self, optimizer, args, kwargs):
        with torch.no_grad():
            q = self.net(self.x_all)
        self.on_step(self.k, self.batch, q)
        self.k += 1

    def close(self):
        self.handle.remove()


@dataclasses.dataclass
class Run:
    net: torch.nn.Module
    losses: list          # epoch loss from train_epoch, one per epoch
    val_losses: list      # evaluate on the held-out states after each epoch (empty without --val)
    q_star: np.ndarray
    train_states: list
    val_states: list
    x_all: torch.Tensor   # the network's input for all 37 states, normalised like the training data
    best_epoch: int = None     # with keep_best: the epoch whose weights the run ends with
    best_val: float = None     # ...its validation loss
    restored_val: float = None  # ...and the validation loss measured again after restoring them


def build_data(seed=0, n_val=0, kind="one_hot"):
    """The datasets for one run: (q_star, train_ds, val_ds or None, train_states, val_states, x_all)."""
    q_star = qd.cliff_q_star()
    if n_val:
        train_ds, val_ds = qd.make_split(q_star, qd.STATES, n_val, seed, kind)
        train_states, val_states = qd.split_states(qd.STATES, n_val, seed)
    else:
        mean = std = None
        if kind == "coords":  # no held-out states, so every state's statistics are training statistics
            raw = qd.features(qd.STATES, kind)
            mean, std = raw.mean(dim=0), raw.std(dim=0)
        train_ds, val_ds = qd.QStarDataset(q_star, qd.STATES, kind, mean, std), None
        train_states, val_states = list(qd.STATES), []

    x_all = qd.features(qd.STATES, kind)
    if train_ds.mean is not None:
        x_all = (x_all - train_ds.mean) / train_ds.std
    return q_star, train_ds, val_ds, train_states, val_states, x_all


def check(seed=0, n_val=0, kind="one_hot", batch_size=BATCH_SIZE, lr=LR, steps=300):
    """The two sanity checks, on fresh networks: starting loss vs always predicting 0, and one batch overfit.

    Returns {"start", "zero", "overfit_first", "overfit_last"}.
    """
    _, train_ds, _, _, _, x_all = build_data(seed, n_val, kind)
    everything = DataLoader(train_ds, batch_size=len(train_ds))
    torch.manual_seed(seed)
    start = tr.evaluate(QNet(x_all.shape[1], 4), everything)
    x, y = next(iter(qd.make_loader(train_ds, batch_size=batch_size, shuffle=True, seed=seed)))
    torch.manual_seed(seed)
    net = QNet(x_all.shape[1], 4)
    losses = tr.overfit_batch(net, x, y, torch.optim.Adam(net.parameters(), lr=lr), steps)
    return {"start": start, "zero": tr.zero_baseline(everything), "overfit_first": losses[0], "overfit_last": losses[-1]}


def fit(seed=0, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, shuffle=True, n_val=0, kind="one_hot",
        on_step=None, on_epoch=None, keep_best=False):
    """Train a fresh Q-network on Q*, holding out n_val states for validation if n_val > 0.

    on_step(epoch, k, batch_states, q_all) after each update; on_epoch(epoch, loss, val_loss) after
    each epoch (epochs counted from 1; val_loss is None without a split). keep_best (needs n_val > 0)
    ends the run on the weights from the epoch with the lowest validation loss.
    """
    if keep_best and not n_val:
        raise ValueError("keep_best needs a validation split (n_val > 0)")
    torch.manual_seed(seed)
    q_star, train_ds, val_ds, train_states, val_states, x_all = build_data(seed, n_val, kind)
    loader = qd.make_loader(train_ds, batch_size=batch_size, shuffle=shuffle, seed=seed)
    val_loader = DataLoader(val_ds, batch_size=len(val_ds)) if val_ds is not None else None
    net = QNet(x_all.shape[1], 4)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    epoch = 0
    rec = None
    if on_step:
        rec = Recorder(loader, net, opt, x_all, lambda k, b, q: on_step(epoch, k, b, q))

    best = None
    if keep_best:
        from rl.q_regression.checkpoint import BestCheckpoint
        best = BestCheckpoint()

    losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        losses.append(tr.train_epoch(net, rec or loader, opt))
        val = tr.evaluate(net, val_loader) if val_loader is not None else None
        if val is not None:
            val_losses.append(val)
            if best:
                best.update(net, val, epoch)
        if on_epoch:
            on_epoch(epoch, losses[-1], val)
    if rec:
        rec.close()
    run = Run(net, losses, val_losses, q_star, train_states, val_states, x_all)
    if best:
        best.restore(net)
        run.best_epoch, run.best_val, run.restored_val = best.epoch, best.best_val, tr.evaluate(net, val_loader)
    return run


def report(run, states):
    """Largest and mean |Q - Q*| over `states`, and how many of them have an optimal greedy action."""
    with torch.no_grad():
        q = run.net(run.x_all[states]).numpy()
    target = run.q_star[states]
    err = np.abs(q - target)
    greedy_ok = target[np.arange(len(states)), q.argmax(axis=1)] == target.max(axis=1)
    wrong = [s for s, ok in zip(states, greedy_ok) if not ok]
    return err.max(), err.mean(), int(greedy_ok.sum()), wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-shuffle", action="store_true", help="go through the states in stored order every epoch")
    ap.add_argument("--val", type=int, default=0, help="hold out this many states for validation")
    ap.add_argument("--features", choices=["one_hot", "coords"], default="one_hot",
                    help="the network's input: one-hot over the 48 cells, or the (row, column) of the state")
    ap.add_argument("--check", action="store_true", help="run the two sanity checks before training")
    ap.add_argument("--keep-best", action="store_true",
                    help="end on the weights from the epoch with the lowest validation loss (needs --val)")
    ap.add_argument("--live", action="store_true", help="watch the run in your browser (WebGL)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    shuffle = not args.no_shuffle
    train_states, val_states = (qd.split_states(qd.STATES, args.val, args.seed) if args.val
                                else (list(qd.STATES), []))

    if args.check:
        c = check(args.seed, args.val, args.features, args.batch_size, args.lr)
        print(f"check: starting loss {c['start']:.1f}; always predicting 0 gives {c['zero']:.1f} (should be close)")
        print(f"check: one batch of {args.batch_size}, 300 updates: loss {c['overfit_first']:.3g} -> "
              f"{c['overfit_last']:.3g} (should be near 0)")

    live = None
    on_step = on_epoch = None
    if args.live:
        from rl.dqn.live import Live
        live = Live(args.port, page=PAGE)
        live.send({"type": "config", "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                   "seed": args.seed, "shuffle": shuffle, "features": args.features, "states": qd.STATES,
                   "val_states": val_states, "n_batches": math.ceil(len(train_states) / args.batch_size),
                   "q_star": qd.cliff_q_star()[qd.STATES].round(3).tolist()})
        live.open()
        time.sleep(1.5)
        on_step = lambda e, k, b, q: live.send({"type": "step", "epoch": e, "k": k, "batch": b,
                                                "q": q.numpy().round(2).tolist()})
        on_epoch = lambda e, loss, val: live.send({"type": "epoch", "epoch": e, "loss": loss, "val_loss": val})

    t0 = time.time()
    if args.keep_best and not args.val:
        ap.error("--keep-best needs --val")
    run = fit(args.seed, args.epochs, args.batch_size, args.lr, shuffle, args.val, args.features, on_step, on_epoch,
              keep_best=args.keep_best)
    marks = [e for e in (1, 10, 50, 100, 200, 300, 500, 1000) if e <= len(run.losses)]
    order = "shuffled" if shuffle else "stored order"
    print(f"{len(run.losses)} epochs, batches of {args.batch_size}, {order}, {args.features} inputs, "
          f"Adam {args.lr} ({time.time() - t0:.1f}s)")
    print("epoch loss:       " + "   ".join(f"{e}: {run.losses[e - 1]:.3g}" for e in marks))
    if run.val_states:
        print(f"held out:         {run.val_states}")
        print("validation loss:  " + "   ".join(f"{e}: {run.val_losses[e - 1]:.3g}" for e in marks))
        best = int(np.argmin(run.val_losses))
        print(f"lowest validation loss {run.val_losses[best]:.3g}, after epoch {best + 1}")
    if run.best_epoch:
        print(f"kept the weights from epoch {run.best_epoch} (validation loss {run.best_val:.4g}); "
              f"evaluated again after restoring them: {run.restored_val:.4g}. The numbers below are for these weights.")
    groups = [("training states", run.train_states)] + ([("held-out states", run.val_states)] if run.val_states else [])
    for name, states in groups:
        worst, mean, ok, wrong = report(run, states)
        print(f"{name} ({len(states)}): |Q - Q*| max {worst:.2f}, mean {mean:.3f}; greedy action optimal in {ok}"
              + (f"; not in {wrong}" if wrong else ""))

    if live:
        text = f"Final epoch loss {run.losses[-1]:.3g}."
        if run.val_states:
            worst, _, ok, _ = report(run, run.val_states)
            text += (f" Validation loss {run.val_losses[-1]:.3g} (lowest {min(run.val_losses):.3g}); on the held-out"
                     f" states, max |Q − Q*| {worst:.2f} and the greedy action is optimal in {ok} of {len(run.val_states)}.")
        live.send({"type": "done", "text": text})
        input("training done. The page stays up until you press Enter here... ")


if __name__ == "__main__":
    main()
