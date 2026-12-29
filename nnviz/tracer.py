"""nnviz tracer: record what one training step does to a small network.

Every `every` steps, a Record collects the stages you name, in order:

    forward   run the model (or a copy of it, like a target network) on an input and keep every activation
    backward  one sample's backward pass: the gradient at every unit and on every weight
    update    after optimizer.step(): how much every weight moved, and the output before vs after
    info      no network work, just numbers for the side panel (a TD target, a loss)

Records are appended to a JSON Lines file that `python -m nnviz <file>` draws.

Works with any model whose nn.Linear layers run one after another with elementwise
activations between them (an MLP, like rl/dqn/q_net.py), and with small CNNs: nn.Conv2d
layers first, then nn.Linear layers, with activations, pooling and a flatten in between.
A layer's outputs are drawn as units, or as feature maps when it's a conv layer.
"""

import json
import math
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

LAYERS = (nn.Linear, nn.Conv2d)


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


def _layers(model):
    return [m for m in model.modules() if isinstance(m, LAYERS)]


def _shape(layers):
    return [(type(l).__name__, tuple(l.weight.shape)) for l in layers]


def _kinds(layers):
    """What each column holds, input first: "units" (one number each) or "maps" (one 2D map per
    channel). Checks that the layers feed one another in an order nnviz can draw."""
    for l in layers:
        if isinstance(l, nn.Conv2d) and l.groups != 1:
            raise ValueError("nnviz draws nn.Conv2d layers with groups=1 only")
    if not isinstance(layers[-1], nn.Linear):
        raise ValueError("nnviz needs the last layer to be an nn.Linear")
    for a, b in zip(layers, layers[1:]):
        if isinstance(a, nn.Linear) and isinstance(b, nn.Conv2d):
            raise ValueError("nnviz expects the nn.Conv2d layers to come before the nn.Linear layers")
        if isinstance(a, nn.Conv2d):
            fits = a.out_channels == b.in_channels if isinstance(b, nn.Conv2d) else b.in_features % a.out_channels == 0
        else:
            fits = a.out_features == b.in_features
        if not fits:
            raise ValueError("nnviz expects the layers to feed one another in order "
                             "(an MLP, or conv layers then linear ones)")
    conv = [isinstance(l, nn.Conv2d) for l in layers]
    return ["maps" if c else "units" for c in conv[:1] + conv]


def _conv_flow(conv, x):
    """(out, in): how much input map i adds to output map o, averaged over the output's positions
    (bias left out). Summed over i, plus the bias, it gives the output map's mean."""
    w = conv.weight.detach()
    c_out, c_in = w.shape[:2]
    x, pad = x.detach().unsqueeze(0), conv.padding
    if conv.padding_mode != "zeros":
        x, pad = F.pad(x, conv._reversed_padding_repeated_twice, mode=conv.padding_mode), 0
    # groups=c_in convolves each input map with each of its kernels on its own: channel i*c_out + o
    per = F.conv2d(x, w.transpose(0, 1).reshape(c_in * c_out, 1, *w.shape[2:]), None,
                   conv.stride, pad, conv.dilation, groups=c_in)
    return per.mean((2, 3)).reshape(c_in, c_out).T


class Tracer:
    def __init__(self, model, path, every=500, units=8, title=None,
                 input_names=None, output_names=None, layer_names=None):
        """
        model         the network to watch: an MLP, or a small CNN (nn.Conv2d layers, then nn.Linear ones)
        path          the .jsonl trace file to write (overwritten)
        every         record one step in every `every` (begin() returns None otherwise)
        units         how many units of each hidden layer to draw (the first `units`), and how many
                      feature maps of any conv column, the input's included
        input_names   one label per input (per input channel for a CNN), e.g. ["Cart position", ...]
        output_names  one label per output, e.g. ["Q(s, left)", "Q(s, right)"]
        layer_names   one caption per column, input first, e.g. ["Input", ..., "Q-values"]
        """
        self.model = model
        self.layers = _layers(model)
        if not self.layers:
            raise ValueError("nnviz needs a model with at least one nn.Linear")
        self.kinds = _kinds(self.layers)
        self.has_maps = "maps" in self.kinds
        first = self.layers[0]
        self.sizes = [first.in_channels if isinstance(first, nn.Conv2d) else first.in_features] + \
                     [l.out_channels if isinstance(l, nn.Conv2d) else l.out_features for l in self.layers]
        last = len(self.sizes) - 1
        self.shown = [list(range(n)) if i in (0, last) and kind == "units" else list(range(min(n, units)))
                      for i, (n, kind) in enumerate(zip(self.sizes, self.kinds))]
        self.every = every
        self._count = 0
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._mode = None      # None: ignore forwards; "all": keep every forward; "grad": only grad-enabled ones
        self._calls = []       # one entry per forward pass: [(input, output) per layer]
        self._flat = []        # per-sample shapes of what nn.Flatten layers flattened, while capturing
        self._grids = {}       # column -> (channels, height, width) for maps that reach a Linear flattened
        self._hooks = [l.register_forward_hook(self._hook) for l in self.layers]
        self._hooks += [m.register_forward_hook(self._flatten_hook) for m in model.modules()
                        if isinstance(m, nn.Flatten)]

        header = {
            "type": "header",
            "title": title or type(model).__name__,
            "sizes": self.sizes,
            "kinds": self.kinds,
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
        i = self.layers.index(module)
        if i == 0:
            self._calls.append([None] * len(self.layers))
        if self._calls:
            self._calls[-1][i] = (inputs[0], output)

    def _flatten_hook(self, module, inputs, output):
        if self._mode is not None:
            self._flat.append(tuple(inputs[0].shape[1:]))

    def grid(self, k, conv_out):
        """(channels, height, width) to draw column k, the flat input of a Linear that follows a conv
        layer, as feature maps. Taken from an nn.Flatten if the model has one; otherwise the conv
        layer's own output shape if the sizes match (no pooling), else square maps."""
        if k not in self._grids:
            c, feats = self.sizes[k], self.layers[k].in_features
            seen = [s for s in self._flat if len(s) == 3 and s[0] == c and math.prod(s) == feats]
            if seen:
                g = seen[-1]
            elif c * conv_out.shape[-2] * conv_out.shape[-1] == feats:
                g = (c, conv_out.shape[-2], conv_out.shape[-1])
            else:
                side = math.isqrt(feats // c)
                if c * side * side != feats:
                    raise ValueError(f"can't tell the shape of the {c} maps flattened into {feats} inputs; "
                                     "flatten them with an nn.Flatten layer")
                g = (c, side, side)
            self._grids[k] = tuple(int(n) for n in g)
        return self._grids[k]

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
        t._mode, t._calls, t._flat = mode, [], []
        try:
            result = fn()
        finally:
            t._mode = None
        calls = [c for c in t._calls if all(x is not None for x in c)]
        t._calls = []
        return result, calls

    def _column(self, k, v, call):
        """Column k's shown values for one sample: a number per unit, or a 2D map per channel."""
        sh = self.t.shown[k]
        if self.t.kinds[k] == "units":
            return [_num(v[j]) for j in sh]
        if v.dim() == 1:                                    # flattened on its way into a Linear
            v = v.reshape(self.t.grid(k, call[k - 1][1]))
        return [[[_num(p) for p in line] for line in v[j]] for j in sh]

    def _acts(self, call, row):
        """Activations of what's shown, one list per column: input, hidden..., output."""
        cols = [call[0][0][row]] + [call[i][0][row] for i in range(1, len(call))] + [call[-1][1][row]]
        return [self._column(k, c, call) for k, c in enumerate(cols)]

    def _block(self, k, m, how):
        """Layer k's (out, in) edge values: the weight matrix itself between two unit columns; else one
        number per kernel, or per input map's block of weights: their sum, or their norm for gradients."""
        t = self.t
        if isinstance(t.layers[k], nn.Conv2d):
            m = m.flatten(2)                                 # (out, in, kernel positions)
        elif t.kinds[k] == "maps":
            m = m.reshape(m.shape[0], t.sizes[k], -1)        # (out, maps, positions per map)
        else:
            return m
        return m.sum(-1) if how == "sum" else m.norm(dim=-1)

    def _shown(self, mats):
        """For each layer, the shown block of an (out, in) matrix: rows = shown outputs, cols = shown inputs."""
        sh = self.t.shown
        return [[[_num(m[o, i]) for i in sh[k]] for o in sh[k + 1]] for k, m in enumerate(mats)]

    def _edges(self, mats, how="sum"):
        return self._shown([self._block(k, m, how) for k, m in enumerate(mats)])

    def _flow(self, call, layers, row):
        """For each layer, how much each input adds to each output for this sample: weight times
        activation between units, and per input map its contribution (averaged over the positions
        of an output map, summed over a map's positions into a unit)."""
        out = []
        for k, layer in enumerate(layers):
            x, w = call[k][0][row].detach(), layer.weight.detach()
            if isinstance(layer, nn.Conv2d):
                out.append(_conv_flow(layer, x))
            elif self.t.kinds[k] == "maps":
                out.append((w * x.reshape(1, -1)).reshape(w.shape[0], self.t.sizes[k], -1).sum(-1))
            else:
                out.append(w * x)
        return self._shown(out)

    def _row(self, x, row):
        x = torch.as_tensor(x, dtype=torch.float32)
        one = 3 if self.t.kinds[0] == "maps" else 1          # the number of dims of a single input
        return (x.unsqueeze(0), 0) if x.dim() == one else (x, row)

    def _run_other(self, model, x):
        """Run another network with the watched one's layer shapes, no gradient. Returns its output,
        one (input, output) per layer, and those layers."""
        layers = _layers(model)
        if _shape(layers) != _shape(self.t.layers):
            raise ValueError(f"model= needs the watched network's layer sizes and shapes "
                             f"{_shape(self.t.layers)}, got {_shape(layers)}")
        call = [None] * len(layers)
        hooks = [l.register_forward_hook(lambda m, i, o, k=k: call.__setitem__(k, (i[0], o)))
                 for k, l in enumerate(layers)]
        hooks += [m.register_forward_hook(self.t._flatten_hook) for m in model.modules()
                  if isinstance(m, nn.Flatten)]
        self.t._mode, self.t._flat = "other", []
        try:
            with torch.no_grad():
                out = model(x)
        finally:
            self.t._mode = None
            for h in hooks:
                h.remove()
        return out, call, layers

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
            call, layers = calls[-1], self.t.layers
        else:
            out, call, layers = self._run_other(model, x)
        self.stages.append({
            "name": name, "mode": "forward", "note": note, "groups": _groups(groups),
            "acts": self._acts(call, row),
            "w": self._edges([l.weight.detach() for l in layers]),
            **({"flow": self._flow(call, layers, row)} if self.t.has_maps else {}),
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
        pre = [out for _, out in call]                      # z = Wx + b for every layer, last one = output
        weights = [l.weight for l in self.t.layers]
        grads = torch.autograd.grad(loss, pre + weights, allow_unused=True, retain_graph=False)
        g_pre = [torch.zeros_like(z) if g is None else g for z, g in zip(pre, grads[:len(pre)])]
        g_w = [torch.zeros_like(w) if g is None else g for w, g in zip(weights, grads[len(pre):])]
        self.stages.append({
            "name": name, "mode": "backward", "note": note, "groups": _groups(groups),
            "acts": self._acts(call, row),
            "w": self._edges([w.detach() for w in weights]),
            # the gradient at each layer's output z, drawn in the column that layer feeds
            "g_unit": [None] + [self._column(k + 1, g[row], call) for k, g in enumerate(g_pre)],
            "g_w": self._edges(g_w, how="norm"),
            "loss": _num(loss.detach()),
            "norm_g": [_num(g.norm()) for g in g_w],
        })
        return loss.detach()

    def update(self, name, x=None, row=0, note="", groups=None):
        """Call after optimizer.step(). Draws every weight's change; with x, also the output on x
        before and after the step (did the step move it where the loss wanted?)."""
        model = self.t.model
        names = {id(p): n for n, p in model.named_parameters()}
        after = [l.weight.detach() for l in self.t.layers]
        dw = [w - self._before[names[id(l.weight)]] for w, l in zip(after, self.t.layers)]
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
