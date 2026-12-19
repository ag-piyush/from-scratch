"""nnviz tracer: record what one training step does to a small network.

Every `every` steps, a Record collects the stages you name, in order:

    forward   run the model (or a copy of it, like a target network) on an input and keep every activation
    backward  one sample's backward pass: the gradient at every unit and on every weight
    update    after optimizer.step(): how much every weight moved, and the output before vs after
    info      no network work, just numbers for the side panel (a TD target, a loss)

Records are appended to a JSON Lines file that `python -m nnviz <file>` draws.

Works with any model whose nn.Linear layers run one after another with elementwise
activations between them (an MLP, like rl/dqn/q_net.py).
"""

import json
import time
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call


def _num(x, sig=5):
    if isinstance(x, torch.Tensor):
        x = x.detach()
    return float(f"{float(x):.{sig}g}")


def _fmt(v):
    """A value for the side panel, as display text."""
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu()
        v = v.item() if v.numel() == 1 else v.flatten().tolist()
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, int):
        return f"{v:,}".replace("-", "\u2212")
    if isinstance(v, float):
        return f"{v:.5g}".replace("-", "\u2212")
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x) for x in v)
    return str(v)


def _groups(groups):
    """{"Group title": {"Row": value, ...}, ...} -> [{"title", "rows": [[label, text], ...]}]."""
    return [{"title": t, "rows": [[k, _fmt(v)] for k, v in rows.items()]} for t, rows in (groups or {}).items()]


class Tracer:
    def __init__(self, model, path, every=500, units=8, title=None,
                 input_names=None, output_names=None, layer_names=None):
        """
        model         the network to watch (an MLP of nn.Linear layers)
        path          the .jsonl trace file to write (overwritten)
        every         record one step in every `every` (begin() returns None otherwise)
        units         how many units of each hidden layer to draw (the first `units`)
        input_names   one label per input, e.g. ["Cart position", ...]
        output_names  one label per output, e.g. ["Q(s, left)", "Q(s, right)"]
        layer_names   one caption per column, input first, e.g. ["Input", ..., "Q-values"]
        """
        self.model = model
        self.linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
        if not self.linears:
            raise ValueError("nnviz needs a model with at least one nn.Linear")
        for a, b in zip(self.linears, self.linears[1:]):
            if a.out_features != b.in_features:
                raise ValueError("nnviz expects the nn.Linear layers to feed one another in order (an MLP)")
        self.sizes = [self.linears[0].in_features] + [l.out_features for l in self.linears]
        last = len(self.sizes) - 1
        self.shown = [list(range(n)) if i in (0, last) else list(range(min(n, units)))
                      for i, n in enumerate(self.sizes)]
        self.every = every
        self._count = 0
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._mode = None      # None: ignore forwards; "all": keep every forward; "grad": only grad-enabled ones
        self._calls = []       # one entry per forward pass: [(input, output) per Linear]
        self._hooks = [l.register_forward_hook(self._hook) for l in self.linears]

        header = {
            "type": "header",
            "title": title or type(model).__name__,
            "sizes": self.sizes,
            "shown": self.shown,
            "input_names": input_names or [f"x{i + 1}" for i in range(self.sizes[0])],
            "output_names": output_names or [f"out{i + 1}" for i in range(self.sizes[-1])],
            "layer_names": layer_names or (["Input"] + [f"Hidden {i}" for i in range(1, last)] + ["Output"]),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.path.write_text(json.dumps(header) + "\n")

    def _hook(self, module, inputs, output):
        if self._mode is None or (self._mode == "grad" and not torch.is_grad_enabled()):
            return
        i = self.linears.index(module)
        if i == 0:
            self._calls.append([None] * len(self.linears))
        if self._calls:
            self._calls[-1][i] = (inputs[0], output)

    def begin(self, step=None, /, **meta):
        """A Record for this step if it is one to keep, else None. Call it once per step, before
        anything changes the weights in that step. Without `step`, the tracer counts the calls itself
        (handy when the training loop restarts its own counter). meta (episode=..., ...) is shown in
        the viewer's toolbar after the step number."""
        if step is None:
            step = self._count
        self._count = step + 1
        if step % self.every:
            return None
        return Record(self, step, meta)

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []


class Record:
    def __init__(self, tracer, step, meta):
        self.t = tracer
        self.step = step
        self.meta = {k: _fmt(v) for k, v in meta.items()}
        self.stages = []
        # weights as they are now, before this step's optimizer.step()
        self._before = {k: v.detach().clone() for k, v in tracer.model.state_dict().items()}

    # -- helpers ---------------------------------------------------------------------------

    def _capture(self, mode, fn):
        t = self.t
        t._mode, t._calls = mode, []
        try:
            result = fn()
        finally:
            t._mode = None
        calls = [c for c in t._calls if all(x is not None for x in c)]
        t._calls = []
        return result, calls

    def _acts(self, call, row):
        """Activations of the shown units, one list per column: input, hidden..., output."""
        sh = self.t.shown
        cols = [call[0][0][row]] + [call[i][0][row] for i in range(1, len(call))] + [call[-1][1][row]]
        return [[_num(c[j]) for j in sh[k]] for k, c in enumerate(cols)]

    def _edges(self, mats):
        """For each Linear, the shown block of a (out, in) matrix: rows = shown outputs, cols = shown inputs."""
        sh = self.t.shown
        return [[[_num(m[o, i]) for i in sh[k]] for o in sh[k + 1]] for k, m in enumerate(mats)]

    def _row(self, x, row):
        x = torch.as_tensor(x, dtype=torch.float32)
        return (x.unsqueeze(0), 0) if x.dim() == 1 else (x, row)

    def _run_other(self, model, x):
        """Run another network with the watched one's layer sizes, no gradient. Returns its output,
        one (input, output) per nn.Linear, and those nn.Linear layers."""
        linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
        sizes = [linears[0].in_features] + [l.out_features for l in linears] if linears else []
        if sizes != self.t.sizes:
            raise ValueError(f"model= needs the watched network's layer sizes {self.t.sizes}, got {sizes}")
        call = [None] * len(linears)
        hooks = [l.register_forward_hook(lambda m, i, o, k=k: call.__setitem__(k, (i[0], o)))
                 for k, l in enumerate(linears)]
        try:
            with torch.no_grad():
                out = model(x)
        finally:
            for h in hooks:
                h.remove()
        return out, call, linears

    # -- stages ----------------------------------------------------------------------------

    def forward(self, name, x, row=0, note="", groups=None, output_names=None, model=None):
        """Run the model on x (one input, or a batch with `row` picking the one to draw), no gradient.
        output_names relabels the outputs for this stage only (say, Q(s', ...) for a next state).
        model runs a different network with the same layer sizes instead (a target network, an EMA
        copy), and the stage draws its activations and weights. Returns the output so you can use it."""
        x, row = self._row(x, row)
        if model is None or model is self.t.model:
            with torch.no_grad():
                out, calls = self._capture("all", lambda: self.t.model(x))
            call, linears = calls[-1], self.t.linears
        else:
            out, call, linears = self._run_other(model, x)
        self.stages.append({
            "name": name, "mode": "forward", "note": note, "groups": _groups(groups),
            "acts": self._acts(call, row),
            "w": self._edges([l.weight.detach() for l in linears]),
            **({"output_names": list(output_names)} if output_names else {}),
        })
        return out

    def backward(self, name, loss_fn, row=0, note="", groups=None):
        """One sample's backward pass. loss_fn() computes the loss for that sample alone and runs the
        model inside it (forwards under torch.no_grad(), like a TD target, are ignored). Gradients come
        from torch.autograd.grad, so .grad, the optimizer and your training step are untouched.
        Returns the loss."""
        loss, calls = self._capture("grad", loss_fn)
        if not calls:
            raise RuntimeError("loss_fn ran no forward pass of the model with gradients enabled")
        if len(calls) > 1:
            warnings.warn("loss_fn ran the model more than once with gradients on; drawing the last pass")
        call = calls[-1]
        pre = [out for _, out in call]                      # z = Wx + b for every Linear, last one = output
        weights = [l.weight for l in self.t.linears]
        grads = torch.autograd.grad(loss, pre + weights, allow_unused=True, retain_graph=False)
        g_pre = [torch.zeros_like(z) if g is None else g for z, g in zip(pre, grads[:len(pre)])]
        g_w = [torch.zeros_like(w) if g is None else g for w, g in zip(weights, grads[len(pre):])]
        sh = self.t.shown
        self.stages.append({
            "name": name, "mode": "backward", "note": note, "groups": _groups(groups),
            "acts": self._acts(call, row),
            "w": self._edges([w.detach() for w in weights]),
            "g_unit": [None] + [[_num(g[row, j]) for j in sh[k + 1]] for k, g in enumerate(g_pre)],
            "g_w": self._edges(g_w),
            "loss": _num(loss.detach()),
            "norm_g": [_num(g.norm()) for g in g_w],
        })
        return loss.detach()

    def update(self, name, x=None, row=0, note="", groups=None):
        """Call after optimizer.step(). Draws every weight's change; with x, also the output on x
        before and after the step (did the step move it where the loss wanted?)."""
        model = self.t.model
        names = {id(p): n for n, p in model.named_parameters()}
        after = [l.weight.detach() for l in self.t.linears]
        dw = [w - self._before[names[id(l.weight)]] for w, l in zip(after, self.t.linears)]
        stage = {
            "name": name, "mode": "update", "note": note, "groups": _groups(groups),
            "dw": self._edges(dw),
            "w": self._edges(after),
            "ratio": [_num(d.norm() / (w.norm() + 1e-12)) for d, w in zip(dw, after)],
        }
        if x is not None:
            x, row = self._row(x, row)
            with torch.no_grad():
                out_before = functional_call(model, self._before, (x,))[row]
                out, calls = self._capture("all", lambda: model(x))
            stage["acts"] = self._acts(calls[-1], row)
            stage["out_before"] = [_num(v) for v in out_before]
            stage["out_after"] = [_num(v) for v in out[row]]
        self.stages.append(stage)

    def panel(self, groups):
        """Add side-panel groups to the stage just recorded, for numbers that only exist after it ran
        (say, the greedy action from forward()'s output)."""
        self.stages[-1]["groups"] += _groups(groups)

    def info(self, name, note="", groups=None):
        """A stage with no network work: only numbers for the side panel."""
        self.stages.append({"name": name, "mode": "none", "note": note, "groups": _groups(groups)})

    def save(self):
        """Append this record to the trace file."""
        rec = {"type": "record", "step": self.step, "meta": self.meta, "stages": self.stages}
        with self.t.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
