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

The chain can also end in several heads instead of one last layer: nn.Linear layers that all
read the same features, like a policy head and a value head on a shared body. Name them with
heads=; they're drawn as one output column, head after head, as if their weight matrices were
stacked into one layer (which is what they add up to).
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


class _Heads:
    """Several nn.Linear heads that read the same features, drawn as one layer: their weight
    matrices stacked, so output j of the column is output j of whichever head it falls in."""

    def __init__(self, heads):
        self.heads = list(heads)
        self.in_features = self.heads[0].in_features
        self.out_features = sum(h.out_features for h in self.heads)

    @property
    def weight(self):
        return torch.cat([h.weight for h in self.heads])


def _kinds(layers):
    """What each column holds, input first: "units" (one number each) or "maps" (one 2D map per
    channel). Checks that the layers feed one another in an order nnviz can draw."""
    for l in layers:
        if isinstance(l, nn.Conv2d) and l.groups != 1:
            raise ValueError("nnviz draws nn.Conv2d layers with groups=1 only")
    if isinstance(layers[-1], nn.Conv2d):
        raise ValueError("nnviz needs the last layer to be an nn.Linear")
    for a, b in zip(layers, layers[1:]):
        if not isinstance(a, nn.Conv2d) and isinstance(b, nn.Conv2d):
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
                 input_names=None, output_names=None, layer_names=None, heads=None):
        """
        model         the network to watch: an MLP, or a small CNN (nn.Conv2d layers, then nn.Linear ones)
        path          the .jsonl trace file to write (overwritten)
        every         record one step in every `every` (begin() returns None otherwise)
        units         how many units of each hidden layer to draw (the first `units`), and how many
                      feature maps of any conv column, the input's included
        input_names   one label per input (per input channel for a CNN), e.g. ["Cart position", ...]
        output_names  one label per output, e.g. ["Q(s, left)", "Q(s, right)"]; with heads, the
                      heads' outputs in the order the heads are given
        layer_names   one caption per column, input first, e.g. ["Input", ..., "Q-values"]
        heads         for a chain that ends in several nn.Linear heads reading the same features:
                      {"Policy head": net.policy_head, "Value head": net.value_head}. They're drawn
                      as one output column, in this order. A forward pass is drawn only if it ran
                      every head.
        """
        self.model = model
        found = _layers(model)
        if not found:
            raise ValueError("nnviz needs a model with at least one nn.Linear")
        heads = dict(heads or {})
        for name, h in heads.items():
            if not isinstance(h, nn.Linear):
                raise ValueError(f"nnviz draws nn.Linear heads only; {name!r} is a {type(h).__name__}")
            if not any(h is l for l in found):
                raise ValueError(f"head {name!r} isn't a layer of the model")
        if len({id(h) for h in heads.values()}) < len(heads):
            raise ValueError("each head can be given only once")
        if len({h.in_features for h in heads.values()}) > 1:
            raise ValueError("nnviz needs every head to read the same features (the same in_features)")
        self.heads = list(heads.values())
        chain = [l for l in found if not any(l is h for h in self.heads)]
        self._parts = chain + self.heads                     # every layer with a hook, heads last
        self._pos = [next(i for i, l in enumerate(found) if l is p) for p in self._parts]   # place in _layers(model)
        self._shapes = _shape(found)
        self.layers = chain + ([_Heads(self.heads)] if self.heads else [])   # what's drawn: the heads as one layer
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
        self._calls = []       # one entry per forward pass: [(input, output) per hooked layer, heads last]
        self._flat = []        # per-sample shapes of what nn.Flatten layers flattened, while capturing
        self._grids = {}       # column -> (channels, height, width) for maps that reach a Linear flattened
        self._hooks = [l.register_forward_hook(lambda m, i, o, k=k: self._hook(k, i, o))
                       for k, l in enumerate(self._parts)]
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
        if self.heads:
            header["heads"] = [{"name": n, "size": h.out_features} for n, h in heads.items()]
        self.path.write_text(json.dumps(header) + "\n")

    def _hook(self, k, inputs, output):
        if self._mode is None or (self._mode == "grad" and not torch.is_grad_enabled()):
            return
        if k == 0:
            self._calls.append([None] * len(self._parts))
        if self._calls:
            self._calls[-1][k] = (inputs[0], output)

    def merge(self, parts, dim):
        """One entry per hooked layer (heads last) -> one per drawn layer: the heads' entries
        joined along dim into the last one."""
        n = len(self._parts) - len(self.heads)
        if not self.heads:
            return list(parts)
        return list(parts[:n]) + [torch.cat(list(parts[n:]), dim=dim)]

    def _drawn(self, call):
        """A forward pass's (input, output) per hooked layer -> per drawn layer: the heads become
        one layer, whose input is the features they all read and whose output is theirs joined."""
        if not self.heads:
            return call
        n = len(self._parts) - len(self.heads)
        return call[:n] + [(call[n][0], self.merge([out for _, out in call], -1)[-1])]

    def weights(self, state=None):
        """Every drawn layer's weight matrix, detached: as it is now, or as in `state` (a state_dict)."""
        if state is None:
            ws = [p.weight.detach() for p in self._parts]
        else:
            names = {id(p): n for n, p in self.model.named_parameters()}
            ws = [state[names[id(p.weight)]] for p in self._parts]
        return self.merge(ws, 0)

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
        # weights as they are now, before this step's optimizer.step(); update() moves this on
        self._before = self._snapshot()

    # -- helpers ---------------------------------------------------------------------------

    def _snapshot(self):
        return {k: v.detach().clone() for k, v in self.t.model.state_dict().items()}

    def _capture(self, mode, fn):
        """Run fn with the hooks listening. Returns its result and every complete forward pass it ran
        (one that reached every hooked layer, each head included), one (input, output) per hooked layer."""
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
        one (input, output) per drawn layer, and its drawn layers."""
        t = self.t
        found = _layers(model)
        if _shape(found) != t._shapes:
            raise ValueError(f"model= needs the watched network's layer sizes and shapes "
                             f"{t._shapes}, got {_shape(found)}")
        parts = [found[i] for i in t._pos]                   # its layers in the places the watched one's are
        call = [None] * len(parts)
        hooks = [l.register_forward_hook(lambda m, i, o, k=k: call.__setitem__(k, (i[0], o)))
                 for k, l in enumerate(parts)]
        hooks += [m.register_forward_hook(t._flatten_hook) for m in model.modules()
                  if isinstance(m, nn.Flatten)]
        t._mode, t._flat = "other", []
        try:
            with torch.no_grad():
                out = model(x)
        finally:
            t._mode = None
            for h in hooks:
                h.remove()
        if any(c is None for c in call):
            raise RuntimeError("model= ran without reaching every layer" + (", every head included" if t.heads else ""))
        n = len(parts) - len(t.heads)
        layers = parts[:n] + ([_Heads(parts[n:])] if t.heads else [])
        return out, t._drawn(call), layers

    def _last_pass(self, calls, what):
        if not calls:
            raise RuntimeError(f"{what} ran no complete forward pass of the model"
                               + (" (one that runs every head)" if self.t.heads else ""))
        return calls[-1]

    # -- stages ----------------------------------------------------------------------------

    def forward(self, name, x, row=0, note="", groups=None, output_names=None, model=None):
        """Run the model on x (one input, or a batch with `row` picking the one to draw), no gradient.
        output_names relabels the outputs for this stage only (say, Q(s', ...) for a next state).
        model runs a different network with the same layer sizes instead (a target network, an EMA
        copy), and the stage draws its activations and weights. Returns what the model returns, so you
        can use it."""
        x, row = self._row(x, row)
        if model is None or model is self.t.model:
            with torch.no_grad():
                out, calls = self._capture("all", lambda: self.t.model(x))
            call, layers = self.t._drawn(self._last_pass(calls, "the model")), self.t.layers
        else:
            out, call, layers = self._run_other(model, x)
        self.stages.append({
            "name": name, "mode": "forward", "note": note, "groups": _groups(groups), **self._frozen(),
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
        An output the loss doesn't use gets a gradient of 0, and so does a frozen layer (weights with
        requires_grad False): autograd computes nothing for it, or for the layers before it that only
        feed frozen ones. Returns the loss."""
        t = self.t
        loss, calls = self._capture("grad", loss_fn)
        if not calls:
            raise RuntimeError("loss_fn ran no forward pass of the model with gradients enabled"
                               + (" that reached every head" if t.heads else ""))
        if len(calls) > 1:
            warnings.warn("loss_fn ran the model more than once with gradients on; drawing the last pass")
        raw = calls[-1]
        call = t._drawn(raw)
        pre = [out for _, out in raw]                       # z = Wx + b for every hooked layer, heads last
        weights = [p.weight for p in t._parts]
        wanted = pre + weights
        live = [k for k, v in enumerate(wanted) if v.requires_grad]   # frozen layers aren't in the graph at all
        grads = [None] * len(wanted)
        if live and loss.requires_grad:
            got = torch.autograd.grad(loss, [wanted[k] for k in live], allow_unused=True, retain_graph=False)
            for k, g in zip(live, got):
                grads[k] = g
        g_pre = t.merge([torch.zeros_like(z) if g is None else g for z, g in zip(pre, grads[:len(pre)])], -1)
        g_w = t.merge([torch.zeros_like(w) if g is None else g for w, g in zip(weights, grads[len(pre):])], 0)
        self.stages.append({
            "name": name, "mode": "backward", "note": note, "groups": _groups(groups), **self._frozen(),
            "acts": self._acts(call, row),
            "w": self._edges(t.weights()),
            # the gradient at each layer's output z, drawn in the column that layer feeds
            "g_unit": [None] + [self._column(k + 1, g[row], call) for k, g in enumerate(g_pre)],
            "g_w": self._edges(g_w, how="norm"),
            "loss": _num(loss.detach()),
            "norm_g": [_num(g.norm()) for g in g_w],
        })
        return loss.detach()

    def update(self, name, x=None, row=0, note="", groups=None):
        """Call after optimizer.step(). Draws how far every weight moved since the record began, or
        since the record's previous update stage if it has one (so a step of several phases can show
        each phase's change). With x, also the output on x before and after (did the step move it where
        the loss wanted?)."""
        t, model = self.t, self.t.model
        after = t.weights()
        dw = [w - b for w, b in zip(after, t.weights(self._before))]
        stage = {
            "name": name, "mode": "update", "note": note, "groups": _groups(groups), **self._frozen(),
            "dw": self._edges(dw),
            "w": self._edges(after),
            "ratio": [_num(d.norm() / (w.norm() + 1e-12)) for d, w in zip(dw, after)],
        }
        if x is not None:
            x, row = self._row(x, row)
            with torch.no_grad():
                _, before = self._capture("all", lambda: functional_call(model, self._before, (x,)))
                _, calls = self._capture("all", lambda: model(x))
            call = t._drawn(self._last_pass(calls, "the model"))
            out_before = t._drawn(self._last_pass(before, "the model"))[-1][1][row]
            stage["acts"] = self._acts(call, row)
            stage["out_before"] = [_num(v) for v in out_before]
            stage["out_after"] = [_num(v) for v in call[-1][1][row]]
        self.stages.append(stage)
        self._before = self._snapshot()                     # the next update stage starts from here

    def _frozen(self):
        """{"frozen": [...]}, one flag per hooked layer (heads last), when any of them is frozen."""
        flags = [not p.weight.requires_grad for p in self.t._parts]
        return {"frozen": flags} if any(flags) else {}

    def panel(self, groups):
        """Add side-panel groups to the stage just recorded, for numbers that only exist after it ran
        (say, the greedy action from forward()'s output)."""
        self.stages[-1]["groups"] += _groups(groups)

    def info(self, name, note="", groups=None):
        """A stage with no network work: only numbers for the side panel."""
        self.stages.append({"name": name, "mode": "none", "note": note, "groups": _groups(groups), **self._frozen()})

    def save(self):
        """Append this record to the trace file."""
        rec = {"type": "record", "step": self.step, "meta": self.meta, "stages": self.stages}
        with self.t.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
