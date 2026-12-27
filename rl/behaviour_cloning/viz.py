"""What nnviz shows for one behaviour-cloning update. run.py's clone() calls watch() and heads.train
calls watch_head() when given a trace path; the run scripts' --trace sets that up and opens the viewer.

    uv run python -m rl.behaviour_cloning.run --seeds 1 --trace          # Batch, Loss, Backprop, Update
    uv run python -m rl.behaviour_cloning.run_dagger --seeds 1 --trace   # the last round's DAgger copy
    uv run python -m rl.behaviour_cloning.run_mixed --drivers lean --weak 1 --keep 1 --seeds 1 --trace
    uv run python -m rl.behaviour_cloning.run_fork --seeds 1 --trace mean     # the fork: the mean head...
    uv run python -m rl.behaviour_cloning.run_fork --seeds 1 --trace choice   # ...or the choice head
    uv run python -m nnviz runs/bc_seed0.jsonl                           # reopen a finished trace later

The training loop (rl/q_regression's train_epoch, which bc.train_bc and heads.train both run) is not
changed and doesn't know it's being watched. It's listened to from the outside with PyTorch hooks:

    a forward pre-hook on the network   keeps the batch the loop just ran forward
    optimizer step pre-hook             before the weights move: Batch, Loss and Backprop
    optimizer step post-hook            after they moved: Update, then the record is written

The loop hands its batch to the network and its labels to the loss, not to us, so the labels are
found one of two ways:

    watch()        CartPole copies: by matching the batch's rows against the recording (the loader
                   serves exact copies of its rows). That also tells which episode and step each
                   row came from, and who played and labelled it.
    watch_head()   the fork's heads: from the loss itself, which heads.train wraps with
                   handle.loss(...). Matching can't work there: in the rounded view many rows look
                   exactly alike and carry different labels. The panel counts those look-alikes.

The panel text is here: change what each stage shows in the `groups` below.
"""

import math

import torch
import torch.nn.functional as F

import rl.behaviour_cloning.fork as fk
from nnviz import Tracer

ACTIONS = ["Left", "Right"]
TITLE = "Behaviour cloning · CartPole-v1"


def make_tracer(net, path, every, title=TITLE):
    return Tracer(net, path, every=every, title=title,
                  input_names=["Cart position", "Cart velocity", "Pole angle", "Pole velocity"],
                  output_names=["Left logit", "Right logit"],
                  layer_names=["Input", "Hidden 1", "Hidden 2", "Logits"])


def find_rows(obs, x):
    """For each row of x, the index of the same row in obs (the first, if it appears twice).
    Raises RuntimeError if a row of x isn't in obs at all."""
    same = (x.unsqueeze(1) == obs.unsqueeze(0)).all(dim=2)  # (len(x), len(obs)): row b of x is row n of obs
    if not bool(same.any(dim=1).all()):
        raise RuntimeError("a batch row isn't in the recording given to watch(); pass the data the copy trains on")
    return same.int().argmax(dim=1)  # argmax returns the first of several equal maxima


def watch(net, optimizer, tracer, data, batch_size, who=None):
    """Record one update in every tracer.every for the nnviz viewer while bc.train_bc trains `net`
    on `data` with `optimizer`. who: one (played by, labelled by) pair of texts per episode of data,
    for the panel (default: the expert, both). Returns a handle; call .remove() when training is done.
    Watching changes nothing: every pass it runs is under torch.no_grad() or through
    torch.autograd.grad, so .grad, the weights, the optimizer and the loader's random order are left alone."""
    return _CopyWatch(net, optimizer, tracer, data, batch_size, who)


class _Watch:
    """The hooks, shared by both kinds of watching. Subclasses say what to record: _learn(rec, x)
    before the step, returning what _update(rec, ctx) needs after it."""

    def __init__(self, net, optimizer, tracer, n_rows, batch_size):
        self.net, self.tracer = net, tracer
        self.n_batches = math.ceil(n_rows / batch_size)  # the loader keeps the last, short batch
        self.updates = 0       # optimizer steps taken: the step number shown in the viewer
        self.batch = None      # the input of the last forward pass run with gradients on
        self.rec, self.ctx = None, None
        self.handles = [net.register_forward_pre_hook(self._keep_batch),
                        optimizer.register_step_pre_hook(self._before_step),
                        optimizer.register_step_post_hook(self._after_step)]

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _keep_batch(self, module, args):
        # Read in _before_step, which runs right after the loop's own forward and backward for this
        # batch, so it's always the batch this step trains on. Passes under no_grad (clone()'s
        # per-epoch numbers, most of ours) are skipped; Backprop's one-row pass with gradients does
        # land here, but only after the batch has been read, and the next batch replaces it.
        if torch.is_grad_enabled():
            self.batch = args[0]

    def _before_step(self, optimizer, args, kwargs):
        step = self.updates
        self.updates += 1
        epoch, batch = divmod(step, self.n_batches)
        rec = self.tracer.begin(step, epoch=epoch + 1, batch=f"{batch + 1} of {self.n_batches}")
        if rec is None:
            return
        self.ctx = self._learn(rec, self.batch.detach())
        self.rec = rec

    def _after_step(self, optimizer, args, kwargs):
        if self.rec is None:
            return
        self._update(self.rec, self.ctx)
        self.rec.save()
        self.rec, self.ctx = None, None


# ------------------------------------------------------------------------- CartPole copies


class _CopyWatch(_Watch):
    def __init__(self, net, optimizer, tracer, data, batch_size, who):
        n_episodes = len(data.returns)
        if who is not None and len(who) != n_episodes:
            raise ValueError(f"who needs one (played by, labelled by) pair per episode ({n_episodes}), got {len(who)}")
        self.data = data
        self.who = list(who) if who is not None else [("Expert", "Expert")] * n_episodes
        super().__init__(net, optimizer, tracer, len(data.actions), batch_size)

    def _learn(self, rec, x):
        """Batch, Loss and Backprop, before optimizer.step(). Follows row 0 of the batch: the loader
        reshuffles every epoch, so that's a random row of the recording. Returns what Update needs."""
        net, d = self.net, self.data
        rows = find_rows(d.obs, x)
        y = d.actions[rows]                  # the label of every row in the batch
        i, label = int(rows[0]), int(y[0])   # the followed row: its index in the recording, and its label
        episode = int(d.episode[i])
        in_episode = (d.episode == episode).nonzero().flatten()
        step, length = i - int(in_episode[0]) + 1, len(in_episode)
        name = ACTIONS[label].lower()

        logits = rec.forward("Batch", x, row=0,
                             note=f"The update trains on {len(x)} rows of the recording, drawn in a fresh "
                                  f"order every epoch. This one is followed through the rest of the step.")
        choice = int(logits[0].argmax())
        played_by, labelled_by = self.who[episode]
        rec.panel({f"Row 1 of {len(x)}": {
            "Played by": played_by,
            "Episode": f"{episode + 1} of {len(d.returns)} (return {d.returns[episode]:g})",
            "Step": f"{step} of {length}",
            "Labelled by": labelled_by,
            "Label": ACTIONS[label],
            "Copy\u2019s top action now": ACTIONS[choice] + (" (agrees)" if choice == label else " (disagrees)")}})

        p = logits.softmax(dim=1)
        batch_loss = F.cross_entropy(logits, y)
        rec.info("Loss", note="Softmax turns the two logits into probabilities. The loss is \u2212log of the "
                              "probability the copy gives the label: 0 when it\u2019s sure of it, large when "
                              "it\u2019s sure of the other action.",
                 groups={"This row": {"Label": ACTIONS[label], "p(left)": p[0, 0], "p(right)": p[0, 1],
                                      f"Cross-entropy \u2212log p({name})": F.cross_entropy(logits[:1], y[:1])},
                         f"Batch of {len(x)}": {"Mean cross-entropy, minimised": batch_loss}})

        # d(cross-entropy)/d(logit k) = p(k) - 1 for the label's logit, p(k) for the other one
        x0, y0 = x[:1], y[:1]
        grad = p[0] - F.one_hot(y0, num_classes=p.shape[1])[0]
        minus_one = " \u2212 1"
        rec.backward("Backprop", lambda: F.cross_entropy(net(x0), y0),
                     note=f"This row\u2019s gradient. Both outputs get one, the same size with opposite signs: "
                          f"the {name} logit is pushed up and the other one down. (In DQN only the action "
                          f"taken got a gradient.) The optimizer gets the mean over all {len(x)} rows, so "
                          f"this is one share of the push.",
                     groups={"Gradient at the output": {
                         "\u2202L/\u2202 left logit = p(left)" + (minus_one if label == 0 else ""): grad[0],
                         "\u2202L/\u2202 right logit = p(right)" + (minus_one if label == 1 else ""): grad[1]}})
        return dict(x=x, y=y, label=label, name=name, p=p[0, label], batch_loss=batch_loss)

    def _update(self, rec, ctx):
        """Update, after optimizer.step(): every weight's change, and the followed row and the batch
        before and after it."""
        x, y = ctx["x"], ctx["y"]
        with torch.no_grad():
            logits = self.net(x)
        rec.update("Update", x[:1],
                   note=f"Adam moves every weight. Did the step make {ctx['name']} more likely on this row, "
                        f"and lower the loss on the batch it trained on?",
                   groups={f"p({ctx['name']}) on this row": {"Before the step": ctx["p"],
                                                             "After the step": logits.softmax(dim=1)[0, ctx["label"]]},
                           f"Mean cross-entropy, batch of {len(x)}": {"Before the step": ctx["batch_loss"],
                                                                      "After the step": F.cross_entropy(logits, y)}})


# ------------------------------------------------------------------------------ the fork's heads

STEERS = (-1, 0, 1)                              # the steering values, in the choice head's output order
STEER_NAMES = {-1: "Left", 0: "Straight", 1: "Right"}
HEADS = ("mean", "choice")                       # the heads nnviz can draw


def make_head_tracer(net, head, path, every, title):
    """A tracer for one of the fork's heads. Only the mean and choice heads: nnviz draws every output
    unit, and the plan head's 81 don't fit on a screen."""
    if head == "mean":
        outputs, last = ["Steering"], "Steering"
    elif head == "choice":
        outputs, last = ["Left logit", "Straight logit", "Right logit"], "Logits"
    else:
        raise ValueError(f"nnviz can draw the {' and '.join(HEADS)} heads, not {head!r}: it draws every output, "
                         f"and the plan head has 81")
    return Tracer(net, path, every=every, title=title,
                  input_names=["Position, as seen", "Step / 32"],
                  output_names=outputs, layer_names=["Input", "Hidden 1", "Hidden 2", last])


def watch_head(net, optimizer, tracer, head, demos, view, batch_size):
    """Record one update in every tracer.every while heads.train trains the fork's mean or choice head
    `net` on view(demos.obs). Returns a handle: train with handle.loss(loss_fn) in place of loss_fn,
    so the handle sees each batch's labels, and call .remove() when training is done. Watching
    changes nothing, as with watch()."""
    return _HeadWatch(net, optimizer, tracer, head, demos, view, batch_size)


class _HeadWatch(_Watch):
    def __init__(self, net, optimizer, tracer, head, demos, view, batch_size):
        if head not in HEADS:
            raise ValueError(f"nnviz can draw the {' and '.join(HEADS)} heads, not {head!r}")
        self.head = head
        self.seen = view(demos.obs)   # every row as the copy sees it
        self.steer = demos.actions    # every row's steering, -1, 0 or +1
        self.target = None            # the labels the loss got last, with gradients on
        super().__init__(net, optimizer, tracer, len(demos.actions), batch_size)

    def loss(self, loss_fn):
        """loss_fn, but keeping the labels it's called with, so the stages know each batch's labels."""
        def keep_labels(prediction, target):
            if torch.is_grad_enabled():   # the training loop's call; ours run under no_grad or skip this
                self.target = target
            return loss_fn(prediction, target)
        return keep_labels

    def _alike(self, x0):
        """How the recording's rows that look exactly like x0 steer: {steering: count}, and how many."""
        same = (self.seen == x0).all(dim=1)
        steers = self.steer[same]
        return {s: int((steers == s).sum()) for s in STEERS}, int(same.sum())

    def _learn(self, rec, x):
        net, y = self.net, self.target.detach()
        x0, y0 = x[:1], y[:1]
        label = int(round(float(y0.flatten()[0]))) if self.head == "mean" else int(y0[0]) - 1   # steering -1, 0, +1
        counts, n = self._alike(x0[0])
        alike = {"In the recording": n, **{f"Steering {STEER_NAMES[s].lower()}": f"{counts[s]:,} ({counts[s] / n:.0%})"
                                           for s in STEERS}}
        average = sum(s * c for s, c in counts.items()) / n

        out = rec.forward("Batch", x, row=0,
                          note=f"The update trains on {len(x)} rows of the recording, drawn in a fresh order every "
                               f"epoch. This one is followed through the rest of the step. The panel counts the rows "
                               f"that look exactly like it to the copy, and how those rows steer.")
        row = {"Step": round(float(x0[0, 1]) * fk.STEPS), "Position, as seen": float(x0[0, 0]) + 0.0,  # + 0.0: no "-0"
               "Label: the driver\u2019s steering": STEER_NAMES[label]}
        if self.head == "mean":
            row["Copy\u2019s steering now"] = out[0, 0]
            alike["Their average steering"] = average
        else:
            row["Copy\u2019s most likely now"] = STEER_NAMES[STEERS[int(out[0].argmax())]]
        rec.panel({f"Row 1 of {len(x)}": row, "Rows that look the same": alike})

        if self.head == "mean":
            batch_loss = F.mse_loss(out, y)
            steering = float(out[0, 0])
            rec.info("Loss", note="Squared error: how far the steering is from this row\u2019s label, squared. Over "
                                  "rows that look the same, it\u2019s smallest at their average steering.",
                     groups={"This row": {"Steering now": steering, "Label": label,
                                          "Squared error (steering \u2212 label)\u00b2": (steering - label) ** 2},
                             f"Batch of {len(x)}": {"Mean squared error, minimised": batch_loss}})
            rec.backward("Backprop", lambda: F.mse_loss(net(x0), y0),
                         note="This row\u2019s gradient pulls the steering toward its label. Rows that look the same "
                              "but carry the other driver\u2019s label pull the other way, so over the recording the "
                              "steering settles at their average.",
                         groups={"Gradient at the output": {
                             "\u2202L/\u2202 steering = 2 \u00d7 (steering \u2212 label)": 2 * (steering - label)},
                                 "Rows that look the same": {"Their average steering": average}})
            return dict(x=x, y=y, label=label, before=steering, batch_loss=batch_loss, average=average)

        p = out.softmax(dim=1)
        batch_loss = F.cross_entropy(out, y)
        rec.info("Loss", note="Softmax turns the three logits into probabilities. The loss is \u2212log of the "
                              "probability given to the label. Over rows that look the same, it\u2019s smallest when "
                              "the probabilities match how often each steering appears there.",
                 groups={"This row": {"Label": STEER_NAMES[label],
                                      **{f"p({STEER_NAMES[s].lower()})": p[0, k] for k, s in enumerate(STEERS)},
                                      "Cross-entropy": F.cross_entropy(out[:1], y0)},
                         "Rows that look the same": {f"Share {STEER_NAMES[s].lower()}": counts[s] / n for s in STEERS},
                         f"Batch of {len(x)}": {"Mean cross-entropy, minimised": batch_loss}})
        grad = p[0] - F.one_hot(y0, num_classes=len(STEERS))[0]
        rec.backward("Backprop", lambda: F.cross_entropy(net(x0), y0),
                     note=f"This row raises the {STEER_NAMES[label].lower()} logit and lowers the other two. Rows "
                          f"that look the same but carry the other driver\u2019s label push the other way, so the "
                          f"probabilities settle at how often each steering appears there, and both sides stay.",
                     groups={"Gradient at the output": {
                         f"\u2202L/\u2202 {STEER_NAMES[s].lower()} logit = p({STEER_NAMES[s].lower()})"
                         + (" \u2212 1" if s == label else ""): grad[k] for k, s in enumerate(STEERS)},
                             "Rows that look the same": {f"Share {STEER_NAMES[s].lower()}": counts[s] / n for s in STEERS}})
        return dict(x=x, y=y, label=label, before=float(p[0, label + 1]), batch_loss=batch_loss)

    def _update(self, rec, ctx):
        x, y, label = ctx["x"], ctx["y"], ctx["label"]
        with torch.no_grad():
            out = self.net(x)
        if self.head == "mean":
            rec.update("Update", x[:1],
                       note="Adam moves every weight. Did the steering on this row move toward its label, and "
                            "toward the average of the rows that look the same?",
                       groups={"Steering on this row": {"Before the step": ctx["before"], "After the step": out[0, 0],
                                                        "Label": label, "Average of look-alikes": ctx["average"]},
                               f"Mean squared error, batch of {len(x)}": {"Before the step": ctx["batch_loss"],
                                                                          "After the step": F.mse_loss(out, y)}})
            return
        name = STEER_NAMES[label].lower()
        rec.update("Update", x[:1],
                   note=f"Adam moves every weight. Did the step make {name} more likely on this row, and lower "
                        f"the loss on the batch it trained on?",
                   groups={f"p({name}) on this row": {"Before the step": ctx["before"],
                                                      "After the step": out.softmax(dim=1)[0, label + 1]},
                           f"Mean cross-entropy, batch of {len(x)}": {"Before the step": ctx["batch_loss"],
                                                                      "After the step": F.cross_entropy(out, y)}})
