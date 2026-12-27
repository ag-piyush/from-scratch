"""Three heads for one copy of two drivers, all trained on the same recording:

    mean     one output, trained with mean squared error against the steering. It learns the
             average steering in each situation and steers by exactly that much.
    choice   one output per steering value (left, straight, right), trained with cross-entropy. It
             learns how often each was chosen in each situation. Played two ways: take the most
             frequent (argmax), or draw one at those frequencies (sample).
    plan     one output per sequence of the next PLAN steering values, 3 ** PLAN of them, trained
             with cross-entropy. Played by drawing a whole sequence, following it for PLAN steps,
             then drawing the next.

Every head is the same two-layer network as the DQN's, and sees the observation through a view
(fork.coarse, or the observation as it is). Contract in test_heads.py's docstring.

    uv run pytest rl/behaviour_cloning/test_heads.py -k plan_targets   # plan_targets, plan_steers
    uv run pytest rl/behaviour_cloning/test_heads.py -k train          # train
    uv run pytest rl/behaviour_cloning/test_heads.py -k policy         # the four ways to play
"""

import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

import rl.behaviour_cloning.fork as fk
import rl.behaviour_cloning.viz as viz
import rl.q_regression.data as qd
import rl.q_regression.train as tr
from rl.dqn.q_net import QNet

STEERS = (-1, 0, 1)  # output index -> steering: left, straight, right
PLAN = 4             # steps per plan
EPOCHS = 150
BATCH_SIZE = 256
LR = 1e-3


def as_is(obs):
    """The view that changes nothing."""
    return obs


def plan_targets(demos, k=PLAN):
    """For each row, the steering at that row and the next k - 1 rows of the same episode, as one
    class index in [0, 3 ** k). Steps past the episode's end count as straight. Steering s is the
    digit s + 1, and the row's own step is the most significant digit."""
    n = len(demos.actions)
    index = torch.zeros(n, dtype=torch.int64)
    for j in range(k):
        digit = torch.ones(n, dtype=torch.int64)  # straight unless the step j ahead is in the same episode
        if j < n:
            same = demos.episode[j:] == demos.episode[:n - j]
            digit[:n - j] = torch.where(same, demos.actions[j:] + 1, 1)
        index = index * 3 + digit
    return index


def plan_steers(index, k=PLAN):
    """plan_targets in reverse: the k steering values coded by one index, first step first."""
    digits = []
    for _ in range(k):
        index, d = divmod(int(index), 3)
        digits.append(d - 1)
    return digits[::-1]


def train(head, demos, view, seed, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, trace=None, trace_every=None,
          title=None):
    """A fresh network for head ("mean", "choice" or "plan"), its weights and batch order seeded from
    seed, trained with Adam on view(demos.obs). Returns (net, each epoch's mean loss per sample).

    trace: a .jsonl path to record the network's updates into for the nnviz viewer (viz.py), one in
    every trace_every (default: the first update of every epoch), with title as the viewer's
    heading. The mean and choice heads only. Tracing changes nothing."""
    if head == "mean":
        n_out, targets, loss_fn = 1, demos.actions.float().unsqueeze(1), nn.MSELoss()
    elif head == "choice":
        n_out, targets, loss_fn = len(STEERS), demos.actions + 1, nn.CrossEntropyLoss()
    elif head == "plan":
        n_out, targets, loss_fn = 3 ** PLAN, plan_targets(demos), nn.CrossEntropyLoss()
    else:
        raise ValueError(f"unknown head {head!r}")
    torch.manual_seed(seed)
    net = QNet(demos.obs.shape[1], n_out)
    loader = qd.make_loader(TensorDataset(view(demos.obs), targets), batch_size, shuffle=True, seed=seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    tracer = watching = None
    if trace:
        every = trace_every or math.ceil(len(targets) / batch_size)
        tracer = viz.make_head_tracer(net, head, trace, every, title or f"Fork, {head} head")
        watching = viz.watch_head(net, optimizer, tracer, head, demos, view, batch_size)
        loss_fn = watching.loss(loss_fn)  # the same loss, but the watcher sees each batch's labels
    losses = tr.train_epochs(net, loader, optimizer, epochs, loss_fn)
    if watching:
        watching.remove()
        tracer.close()
    net.eval()
    return net, losses


def _outputs(net, view, obs):
    with torch.no_grad():
        return net(view(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)))[0]


def mean_policy(net, view):
    """Steer by the mean head's output, clipped to [-1, 1]."""
    return lambda obs: float(_outputs(net, view, obs)[0].clamp(-1.0, 1.0))


def argmax_policy(net, view):
    """Steer by the choice head's most likely steering value."""
    return lambda obs: STEERS[int(_outputs(net, view, obs).argmax())]


def _draw(logits, rng):
    p = torch.softmax(logits.double(), dim=0).numpy()
    return int(rng.choice(len(p), p=p / p.sum()))


def sample_policy(net, view, rng):
    """Steer by a steering value drawn from the choice head's softmax with rng, afresh every step."""
    return lambda obs: STEERS[_draw(_outputs(net, view, obs), rng)]


def plan_policy(net, view, rng, k=PLAN):
    """Draw a plan from the plan head's softmax with rng at every step that's a multiple of k, and
    whenever none has been drawn yet. At every step, steer by the plan's entry step % k. The plan
    being followed is kept on the player as act.plan (None before the first step)."""

    def act(obs):
        step = round(float(obs[1]) * fk.STEPS)
        if act.plan is None or step % k == 0:
            act.plan = plan_steers(_draw(_outputs(net, view, obs), rng), k)
        return act.plan[step % k]

    act.plan = None
    return act
