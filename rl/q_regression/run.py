"""Fit Cliff Walking's Q* with the DQN Q-network, one epoch at a time, and watch the batches go by.

    uv run python -m rl.q_regression.run                 # 300 epochs, batches of 8, shuffled
    uv run python -m rl.q_regression.run --live          # same, played back in your browser (WebGL)
    uv run python -m rl.q_regression.run --live --no-shuffle    # stored order, every epoch

Prints the epoch loss at a few checkpoints, then how close the network got: the largest and mean
|Q - Q*| over the 37 states, and in how many of them the network's greedy action is an optimal one.

--live serves live.html (through rl/dqn/live.py) at http://127.0.0.1:8765/ and streams every update:
which states the batch held and the network's Q for every state afterwards. Training takes a
second or two, so the page plays the run back at its own pace, with a slider.
"""

import argparse
import math
import pathlib
import time

import numpy as np
import torch

from rl.dqn.q_net import QNet
import rl.q_regression.data as qd
import rl.q_regression.train as tr

EPOCHS = 300
BATCH_SIZE = 8
LR = 1e-2
PAGE = pathlib.Path(__file__).with_name("live.html")


class Recorder:
    """Watches a run without changing it.

    Stands in for the loader, so it sees which states each batch holds (the argmax of the one-hot
    x), and hooks the optimizer, so after every update it can read the network's Q for every
    state. Both reads happen outside autograd and draw no random numbers.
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
            self.batch = x.argmax(dim=1).tolist()
            yield x, y

    def _after_step(self, optimizer, args, kwargs):
        with torch.no_grad():
            q = self.net(self.x_all)
        self.on_step(self.k, self.batch, q)
        self.k += 1

    def close(self):
        self.handle.remove()


def fit(seed=0, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, shuffle=True, on_step=None,
        on_epoch=None):
    """Train a fresh QNet(48, 4) on Q*. on_step(epoch, k, batch_states, q_all) after each update,
    on_epoch(epoch, loss) after each epoch (epochs counted from 1). Returns (net, losses, q_star)."""
    torch.manual_seed(seed)
    q_star = qd.cliff_q_star()
    ds = qd.QStarDataset(q_star, qd.STATES)
    loader = qd.make_loader(ds, batch_size=batch_size, shuffle=shuffle, seed=seed)
    net = QNet(48, 4)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    epoch = 0
    rec = None
    if on_step:
        x_all = torch.stack([ds[i][0] for i in range(len(ds))])
        rec = Recorder(loader, net, opt, x_all, lambda k, b, q: on_step(epoch, k, b, q))

    losses = []
    for epoch in range(1, epochs + 1):
        losses.append(tr.train_epoch(net, rec or loader, opt))
        if on_epoch:
            on_epoch(epoch, losses[-1])
    if rec:
        rec.close()
    return net, losses, q_star


def report(net, q_star):
    """Largest and mean |Q - Q*| over the 37 states, and in how many the greedy action is optimal."""
    with torch.no_grad():
        q = net(torch.eye(48)[qd.STATES]).numpy()
    target = q_star[qd.STATES]
    err = np.abs(q - target)
    best = target.max(axis=1, keepdims=True)
    greedy_ok = target[np.arange(len(qd.STATES)), q.argmax(axis=1)] == best[:, 0]
    wrong = [s for s, ok in zip(qd.STATES, greedy_ok) if not ok]
    return err.max(), err.mean(), int(greedy_ok.sum()), wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-shuffle", action="store_true", help="go through the states in stored order every epoch")
    ap.add_argument("--live", action="store_true", help="watch the run in your browser (WebGL)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    shuffle = not args.no_shuffle

    live = None
    on_step = on_epoch = None
    if args.live:
        from rl.dqn.live import Live
        live = Live(args.port, page=PAGE)
        live.send({"type": "config", "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                   "seed": args.seed, "shuffle": shuffle, "states": qd.STATES,
                   "n_batches": math.ceil(len(qd.STATES) / args.batch_size),
                   "q_star": qd.cliff_q_star()[qd.STATES].round(3).tolist()})
        live.open()
        time.sleep(1.5)
        on_step = lambda e, k, b, q: live.send({"type": "step", "epoch": e, "k": k, "batch": b,
                                                "q": q.numpy().round(2).tolist()})
        on_epoch = lambda e, loss: live.send({"type": "epoch", "epoch": e, "loss": loss})

    t0 = time.time()
    net, losses, q_star = fit(args.seed, args.epochs, args.batch_size, args.lr, shuffle, on_step, on_epoch)
    marks = [e for e in (1, 10, 50, 100, 200, 300, 500, 1000) if e <= len(losses)]
    order = "shuffled" if shuffle else "stored order"
    print(f"{len(losses)} epochs, batches of {args.batch_size}, {order}, Adam {args.lr} ({time.time() - t0:.1f}s)")
    print("epoch loss:  " + "   ".join(f"{e}: {losses[e - 1]:.3g}" for e in marks))
    worst, mean, ok, wrong = report(net, q_star)
    print(f"|Q - Q*| over the {len(qd.STATES)} states: max {worst:.2f}, mean {mean:.3f}")
    print(f"greedy action is optimal in {ok} of {len(qd.STATES)} states"
          + (f"; not in {wrong}" if wrong else ""))

    if live:
        live.send({"type": "done", "text": f"Final epoch loss {losses[-1]:.3g}. Max |Q − Q*| {worst:.2f}; "
                                           f"greedy action optimal in {ok} of {len(qd.STATES)} states."})
        input("training done. The page stays up until you press Enter here... ")


if __name__ == "__main__":
    main()
