"""Tests for nnviz's tracer, each checked against plain PyTorch doing the same thing by hand.

    uv run pytest nnviz
"""

import json

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nnviz.tracer import Tracer


def mlp(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))


def read(path):
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    return lines[0], lines[1:]


@pytest.fixture
def setup(tmp_path):
    model = mlp()
    tr = Tracer(model, tmp_path / "t.jsonl", every=10, units=16)   # draw every unit, so we can compare all of them
    x = torch.randn(8, 4)
    y = torch.randn(8, 2)
    return model, tr, x, y, tmp_path / "t.jsonl"


def close(a, b, tol=1e-3):
    a, b = torch.tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    return torch.allclose(a, b, rtol=tol, atol=1e-6)


def test_header_and_schedule(setup):
    model, tr, *_, path = setup
    assert tr.begin(3) is None and tr.begin(10) is not None
    header, records = read(path)
    assert header["sizes"] == [4, 16, 16, 2] and records == []


def test_begin_counts_steps_itself_when_not_given_one(setup):
    _, tr, *_ = setup
    got = [tr.begin() for _ in range(21)]
    assert [r.step for r in got if r] == [0, 10, 20]


def test_viewer_server_serves_the_page_and_the_trace(setup):
    import urllib.request

    from nnviz.server import serve
    *_, path = setup
    url = serve(path, port=8790, open_browser=False)
    assert b"nnviz" in urllib.request.urlopen(url).read()
    assert urllib.request.urlopen(url + "trace.jsonl").read() == path.read_bytes()


def test_forward_matches_manual(setup):
    model, tr, x, _, path = setup
    rec = tr.begin(0)
    rec.forward("F", x, row=5)
    rec.save()
    st = read(path)[1][0]["stages"][0]
    l1, l2, l3 = model[0], model[2], model[4]
    h1 = torch.relu(l1(x[5]))
    h2 = torch.relu(l2(h1))
    assert close(st["acts"][0], x[5]) and close(st["acts"][1], h1) and close(st["acts"][2], h2)
    assert close(st["acts"][3], l3(h2))
    assert close(st["w"][1], l2.weight)
    assert "flow" not in st                     # MLP traces stay as they were; the viewer works out w * a


def test_forward_can_draw_another_network_of_the_same_shape(setup):
    """A target network: same layer sizes, different weights. The stage draws that network."""
    model, tr, x, _, path = setup
    other = mlp(seed=1)
    rec = tr.begin(0)
    out = rec.forward("Other", x, row=5, model=other)
    rec.forward("Watched", x, row=5)
    rec.save()
    st_other, st_watched = read(path)[1][0]["stages"]
    l1, l2, l3 = other[0], other[2], other[4]
    h1 = torch.relu(l1(x[5]))
    h2 = torch.relu(l2(h1))
    assert close(st_other["acts"][1], h1) and close(st_other["acts"][2], h2) and close(st_other["acts"][3], l3(h2))
    assert close(st_other["w"][1], l2.weight) and torch.allclose(out, other(x))
    assert close(st_watched["w"][1], model[2].weight)                # the watched one is still drawn as itself
    assert all(not l._forward_hooks for l in (l1, l2, l3))            # no hooks left behind on the other network


def test_forward_with_another_network_needs_the_same_sizes(setup):
    _, tr, x, *_ = setup
    rec = tr.begin(0)
    with pytest.raises(ValueError, match="layer sizes"):
        rec.forward("Other", x, model=nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)))


def test_backward_matches_a_plain_backward_and_leaves_grad_alone(setup):
    model, tr, x, y, path = setup
    i = 3
    rec = tr.begin(0)
    rec.backward("B", lambda: 0.5 * ((model(x[i:i + 1]) - y[i:i + 1]) ** 2).sum())
    rec.save()
    assert all(p.grad is None for p in model.parameters())          # training's .grad untouched
    st = read(path)[1][0]["stages"][0]

    ref = mlp()                                                     # same weights, plain backward
    z1 = ref[0](x[i:i + 1]); z1.retain_grad()
    z2 = ref[2](torch.relu(z1)); z2.retain_grad()
    out = ref[4](torch.relu(z2)); out.retain_grad()
    (0.5 * ((out - y[i:i + 1]) ** 2).sum()).backward()
    assert close(st["g_unit"][1], z1.grad[0]) and close(st["g_unit"][2], z2.grad[0])
    assert close(st["g_unit"][3], out.grad[0])
    for k, j in enumerate((0, 2, 4)):
        assert close(st["g_w"][k], ref[j].weight.grad)


def test_backward_ignores_no_grad_forwards(setup):
    """Like dqn_loss: a TD target runs the net under no_grad first, then Q(s, a) runs with grad."""
    model, tr, x, _, path = setup

    def loss_fn():
        with torch.no_grad():
            target = model(x[1:2]).max() + 1.0          # bootstrap from s' (row 1)
        return 0.5 * (target - model(x[0:1])[0, 1]) ** 2

    rec = tr.begin(0)
    rec.backward("B", loss_fn)
    rec.save()
    st = read(path)[1][0]["stages"][0]
    assert close(st["acts"][0], x[0])                    # drew s (row 0), not s'
    assert st["g_unit"][3][0] == 0.0 and st["g_unit"][3][1] != 0.0   # only the taken output gets gradient


def test_update_matches_weight_difference_and_outputs(setup):
    model, tr, x, y, path = setup
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    w_before = model[2].weight.detach().clone()
    out_before = model(x[2]).detach()
    rec = tr.begin(0)
    loss = 0.5 * ((model(x) - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    rec.update("U", x[2])
    rec.save()
    st = read(path)[1][0]["stages"][0]
    assert close(st["dw"][1], model[2].weight.detach() - w_before)
    assert close(st["out_before"], out_before) and close(st["out_after"], model(x[2]).detach())


def test_only_the_first_units_are_drawn(tmp_path):
    model = mlp()
    tr = Tracer(model, tmp_path / "t.jsonl", units=3)
    assert tr.shown == [[0, 1, 2, 3], [0, 1, 2], [0, 1, 2], [0, 1]]
    rec = tr.begin(0)
    rec.forward("F", torch.randn(4))
    assert [len(a) for a in rec.stages[0]["acts"]] == [4, 3, 3, 2]
    assert [len(w) for w in rec.stages[0]["w"]] == [3, 3, 2] and len(rec.stages[0]["w"][0][0]) == 4


def test_side_panel_values_are_formatted(setup):
    model, tr, *_, path = setup
    rec = tr.begin(0)
    rec.info("I", groups={"TD target": {"y": torch.tensor(41.9563), "done": False, "update": 47213}})
    assert rec.stages[0]["groups"] == [{"title": "TD target", "rows": [["y", "41.956"], ["done", "No"], ["update", "47,213"]]}]


# ---- small CNNs: conv layers drawn as feature maps --------------------------------------------

def cnn(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(1, 3, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # (1, 8, 8) -> (3, 4, 4)
        nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # -> (4, 2, 2)
        nn.Flatten(), nn.Linear(16, 5), nn.ReLU(), nn.Linear(5, 2))


@pytest.fixture
def cnn_setup(tmp_path):
    model = cnn()
    tr = Tracer(model, tmp_path / "t.jsonl", every=10, units=8)       # every map and unit is drawn
    x = torch.randn(6, 1, 8, 8)
    y = torch.tensor([0, 1, 1, 0, 1, 0])
    return model, tr, x, y, tmp_path / "t.jsonl"


def by_hand(model, x):
    """The CNN's forward pass written out: every layer's output z and every activation."""
    c1, c2, l1, l2 = model[0], model[3], model[7], model[9]
    z1 = c1(x); a1 = F.max_pool2d(torch.relu(z1), 2)
    z2 = c2(a1); a2 = F.max_pool2d(torch.relu(z2), 2)
    z3 = l1(a2.flatten(1)); a3 = torch.relu(z3)
    return (z1, z2, z3, l2(a3)), (x, a1, a2, a3)


def test_cnn_header_says_which_columns_are_maps(cnn_setup):
    *_, path = cnn_setup
    header, _ = read(path)
    assert header["kinds"] == ["maps", "maps", "maps", "units", "units"]
    assert header["sizes"] == [1, 3, 4, 5, 2]


def test_mlp_header_has_only_unit_columns(setup):
    *_, path = setup
    assert read(path)[0]["kinds"] == ["units"] * 4


def test_cnn_forward_draws_each_map_as_the_next_layer_sees_it(cnn_setup):
    model, tr, x, _, path = cnn_setup
    rec = tr.begin(0)
    rec.forward("F", x, row=4)
    rec.save()
    st = read(path)[1][0]["stages"][0]
    (*_, out), (x0, a1, a2, a3) = by_hand(model, x[4:5])
    assert close(st["acts"][0], x0[0]) and close(st["acts"][1], a1[0])     # after ReLU and pooling
    assert close(st["acts"][2], a2[0])          # reached the Linear flattened, drawn as 4 maps of 2 x 2
    assert close(st["acts"][3], a3[0]) and close(st["acts"][4], out[0])


def test_cnn_forward_accepts_a_single_image(cnn_setup):
    model, tr, x, _, path = cnn_setup
    rec = tr.begin(0)
    rec.forward("F", x[2])
    assert close(rec.stages[0]["acts"][1], by_hand(model, x[2:3])[1][1][0])


def test_flow_is_each_input_maps_share_of_the_output(cnn_setup):
    """Summed over the input maps, plus the bias, the flow into a conv map is that map's mean
    (into a unit, the unit's value); between units it's weight times activation."""
    model, tr, x, _, path = cnn_setup
    rec = tr.begin(0)
    rec.forward("F", x, row=1)
    flow = rec.stages[0]["flow"]
    (z1, z2, z3, _), (x0, a1, a2, a3) = by_hand(model, x[1:2])
    c1, c2, l1, l2 = model[0], model[3], model[7], model[9]
    assert close([sum(r) for r in flow[0]], z1[0].mean((1, 2)) - c1.bias)
    assert close([sum(r) for r in flow[1]], z2[0].mean((1, 2)) - c2.bias)
    assert close([sum(r) for r in flow[2]], z3[0] - l1.bias)
    assert close(flow[1][2][0], F.conv2d(a1[:, :1], c2.weight[2:3, :1], padding=1).mean())
    assert close(flow[3], l2.weight * a3[0])


def test_cnn_backward_matches_a_plain_backward(cnn_setup):
    model, tr, x, y, path = cnn_setup
    i = 3
    rec = tr.begin(0)
    rec.backward("B", lambda: F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]))
    rec.save()
    assert all(p.grad is None for p in model.parameters())
    st = read(path)[1][0]["stages"][0]

    ref = cnn()
    zs, _ = by_hand(ref, x[i:i + 1])
    for z in zs:
        z.retain_grad()
    F.cross_entropy(zs[-1], y[i:i + 1]).backward()
    for k, z in enumerate(zs):                  # gradient at each layer's output, before ReLU and pooling
        assert close(st["g_unit"][k + 1], z.grad[0])
    c1, c2, l1, l2 = ref[0], ref[3], ref[7], ref[9]
    assert close(st["g_w"][0], c1.weight.grad.flatten(2).norm(dim=-1))   # one number per kernel
    assert close(st["g_w"][1], c2.weight.grad.flatten(2).norm(dim=-1))
    assert close(st["g_w"][2], l1.weight.grad.reshape(5, 4, 4).norm(dim=-1))   # per input map's block
    assert close(st["g_w"][3], l2.weight.grad)


def test_cnn_update_draws_each_kernels_net_change(cnn_setup):
    model, tr, x, y, path = cnn_setup
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    before = [model[j].weight.detach().clone() for j in (0, 3, 7, 9)]
    out_before = model(x[2:3])[0].detach()
    rec = tr.begin(0)
    F.cross_entropy(model(x), y).backward()
    opt.step()
    rec.update("U", x[2])
    rec.save()
    st = read(path)[1][0]["stages"][0]
    d = [model[j].weight.detach() - b for j, b in zip((0, 3, 7, 9), before)]
    assert close(st["dw"][0], d[0].sum((2, 3))) and close(st["dw"][1], d[1].sum((2, 3)))
    assert close(st["dw"][2], d[2].reshape(5, 4, 4).sum(-1)) and close(st["dw"][3], d[3])
    assert close(st["out_before"], out_before) and close(st["out_after"], model(x[2:3])[0].detach())


def test_tracing_a_cnn_changes_nothing(tmp_path):
    def train(trace):
        model = cnn()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        tr = Tracer(model, tmp_path / "t.jsonl", every=2) if trace else None
        torch.manual_seed(5)
        for step in range(6):
            x, y = torch.randn(8, 1, 8, 8), torch.randint(0, 2, (8,))
            rec = tr.begin(step) if tr else None
            if rec:
                rec.forward("F", x, row=1)
                rec.backward("B", lambda: F.cross_entropy(model(x[1:2]), y[1:2]))
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
            if rec:
                rec.update("U", x[1])
                rec.save()
        return model

    a, b = train(False), train(True)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_maps_shape_without_an_nn_flatten(tmp_path):
    """Functional pooling and flattening: the maps' shape comes from the conv output when the sizes
    match, and is taken as square otherwise."""
    class Plain(nn.Module):
        def __init__(self, pool):
            super().__init__()
            self.pool, self.conv, self.fc = pool, nn.Conv2d(1, 2, 3, padding=1), nn.Linear(2 * (16 if pool else 64), 3)

        def forward(self, x):
            h = torch.relu(self.conv(x))
            return self.fc((F.max_pool2d(h, 2) if self.pool else h).flatten(1))

    x = torch.randn(1, 1, 8, 8)
    for pool, side in ((False, 8), (True, 4)):
        model = Plain(pool)
        rec = Tracer(model, tmp_path / "t.jsonl").begin(0)
        rec.forward("F", x)
        maps = rec.stages[0]["acts"][1]
        assert len(maps) == 2 and len(maps[0]) == side and len(maps[0][0]) == side


def test_only_the_first_maps_are_drawn(tmp_path):
    tr = Tracer(cnn(), tmp_path / "t.jsonl", units=2)
    assert tr.shown == [[0], [0, 1], [0, 1], [0, 1], [0, 1]]
    rec = tr.begin(0)
    rec.forward("F", torch.randn(1, 8, 8))
    st = rec.stages[0]
    assert [len(a) for a in st["acts"]] == [1, 2, 2, 2, 2]
    assert [len(f) for f in st["flow"]] == [2, 2, 2, 2] and len(st["flow"][0][0]) == 1


def test_input_channels_are_capped_too(tmp_path):
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 4 * 4, 2))
    assert Tracer(model, tmp_path / "t.jsonl", units=2).shown[0] == [0, 1]


def test_rectangular_maps_take_their_shape_from_the_flatten(tmp_path):
    model = cnn()
    model[7] = nn.Linear(4 * 2 * 3, 5)          # 8 x 12 images pool down to 2 x 3 maps
    rec = Tracer(model, tmp_path / "t.jsonl").begin(0)
    x = torch.randn(1, 1, 8, 12)
    rec.forward("F", x)
    _, (_, _, a2, _) = by_hand(model, x)
    assert close(rec.stages[0]["acts"][2], a2[0])


def test_cnn_forward_can_draw_another_network_of_the_same_shape(cnn_setup):
    model, tr, x, _, path = cnn_setup
    other = cnn(seed=1)
    rec = tr.begin(0)
    rec.forward("Other", x, row=0, model=other)
    st = rec.stages[0]
    _, (_, a1, a2, _) = by_hand(other, x[0:1])
    assert close(st["acts"][1], a1[0]) and close(st["acts"][2], a2[0])
    assert all(not m._forward_hooks for m in other.modules())
    with pytest.raises(ValueError, match="layer sizes"):
        rec.forward("Other", x, model=nn.Sequential(nn.Conv2d(1, 3, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                                                     nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                                     nn.Flatten(), nn.Linear(16, 5), nn.ReLU(), nn.Linear(5, 2)))


@pytest.mark.parametrize("model, match", [
    (nn.Sequential(nn.Conv2d(2, 4, 3, groups=2), nn.Flatten(), nn.Linear(4, 2)), "groups"),
    (nn.Sequential(nn.Linear(4, 16), nn.Unflatten(1, (1, 4, 4)), nn.Conv2d(1, 2, 3)), "last layer"),
    (nn.Sequential(nn.Linear(4, 16), nn.Unflatten(1, (1, 4, 4)), nn.Conv2d(1, 2, 3), nn.Flatten(), nn.Linear(8, 2)),
     "before"),
    (nn.Sequential(nn.Conv2d(1, 3, 3), nn.Conv2d(4, 2, 3), nn.Flatten(), nn.Linear(2, 2)), "in order"),
])
def test_layouts_it_cannot_draw_are_refused(tmp_path, model, match):
    with pytest.raises(ValueError, match=match):
        Tracer(model, tmp_path / "t.jsonl")


# ---- heads: several nn.Linear layers reading the same features, drawn as one output column ------

class TwoHeaded(nn.Module):
    """A body of two layers under a 2-output head and a 1-output head, like a policy and a value."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.body = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
        self.first = nn.Linear(16, 2)
        self.second = nn.Linear(16, 1)

    def forward(self, x):
        h = self.body(x)
        return self.first(h), self.second(h)


def heads_of(model):
    return {"First": model.first, "Second": model.second}


@pytest.fixture
def heads_setup(tmp_path):
    model = TwoHeaded()
    tr = Tracer(model, tmp_path / "t.jsonl", every=10, units=16, heads=heads_of(model))
    return model, tr, torch.randn(8, 4), tmp_path / "t.jsonl"


def test_heads_are_one_output_column_in_the_order_given(heads_setup, tmp_path):
    model, tr, x, path = heads_setup
    header, _ = read(path)
    assert header["sizes"] == [4, 16, 16, 3] and header["kinds"] == ["units"] * 4
    assert header["heads"] == [{"name": "First", "size": 2}, {"name": "Second", "size": 1}]
    assert "heads" not in read(Tracer(mlp(), tmp_path / "m.jsonl").path)[0]
    swapped = Tracer(model, tmp_path / "s.jsonl", heads={"Second": model.second, "First": model.first})
    assert read(swapped.path)[0]["heads"] == [{"name": "Second", "size": 1}, {"name": "First", "size": 2}]


def test_heads_forward_draws_the_body_and_both_outputs(heads_setup):
    model, tr, x, path = heads_setup
    rec = tr.begin(0)
    out = rec.forward("F", x, row=6)
    rec.save()
    st = read(path)[1][0]["stages"][0]
    h1 = torch.relu(model.body[0](x[6]))
    h2 = torch.relu(model.body[2](h1))
    assert close(st["acts"][1], h1) and close(st["acts"][2], h2)
    assert close(st["acts"][3], torch.cat([model.first(h2), model.second(h2)]))
    assert close(st["w"][2], torch.cat([model.first.weight, model.second.weight]))
    assert close(st["w"][1], model.body[2].weight)
    assert isinstance(out, tuple) and torch.allclose(out[1], model(x)[1])    # what the model returns


def test_heads_order_decides_the_column(tmp_path):
    model = TwoHeaded()
    rec = Tracer(model, tmp_path / "t.jsonl", heads={"Second": model.second, "First": model.first}).begin(0)
    x = torch.randn(4)
    rec.forward("F", x)
    first, second = model(x.unsqueeze(0))
    assert close(rec.stages[0]["acts"][3], torch.cat([second[0], first[0]]))


def test_heads_backward_gives_an_unused_head_no_gradient(heads_setup):
    """A loss on the first head alone: the second head's output and weights get 0, and the body's
    gradient is the first head's alone. A loss on both: the body gets the sum."""
    model, tr, x, path = heads_setup
    y = torch.tensor([1])
    first_only = lambda: F.cross_entropy(model(x[2:3])[0], y)
    second_only = lambda: (model(x[2:3])[1][0, 0] - 3.0) ** 2
    rec = tr.begin(0)
    rec.backward("First", first_only)
    rec.backward("Second", second_only)
    def both():                                                      # one pass through the body for both heads
        a, b = model(x[2:3])
        return F.cross_entropy(a, y) + (b[0, 0] - 3.0) ** 2

    rec.backward("Both", both)
    rec.save()
    assert all(p.grad is None for p in model.parameters())
    a, b, both = read(path)[1][0]["stages"]

    ref = TwoHeaded()
    z1 = ref.body[0](x[2:3]); z1.retain_grad()
    z2 = ref.body[2](torch.relu(z1)); z2.retain_grad()
    o1, o2 = ref.first(torch.relu(z2)), ref.second(torch.relu(z2))
    o1.retain_grad(); o2.retain_grad()
    F.cross_entropy(o1, y).backward()
    assert close(a["g_unit"][3], torch.cat([o1.grad[0], torch.zeros(1)])) and a["g_unit"][3][2] == 0.0
    assert close(a["g_unit"][1], z1.grad[0]) and close(a["g_unit"][2], z2.grad[0])
    assert close(a["g_w"][2], torch.cat([ref.first.weight.grad, torch.zeros(1, 16)]))
    assert close(a["g_w"][0], ref.body[0].weight.grad)
    assert b["g_unit"][3][:2] == [0.0, 0.0] and b["g_unit"][3][2] != 0.0
    assert all(v == 0.0 for row in b["g_w"][2][:2] for v in row)
    for k in (1, 2, 3):                                              # the body hears both, added up
        assert close(both["g_unit"][k], [u + v for u, v in zip(a["g_unit"][k], b["g_unit"][k])])


def test_heads_pass_must_run_every_head(heads_setup):
    model, tr, x, _ = heads_setup
    rec = tr.begin(0)
    with pytest.raises(RuntimeError, match="every head"):
        rec.backward("B", lambda: model.first(model.body(x[:1])).sum())


def test_heads_update_draws_both_heads_changes_and_outputs(heads_setup):
    model, tr, x, path = heads_setup
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    before = [model.first.weight.detach().clone(), model.second.weight.detach().clone()]
    out_before = torch.cat(model(x[3:4]), dim=1)[0].detach()
    rec = tr.begin(0)
    (model(x)[1] ** 2).mean().backward()                             # the second head's loss alone
    opt.step()
    rec.update("U", x[3])
    rec.save()
    st = read(path)[1][0]["stages"][0]
    assert close(st["dw"][2], torch.cat([model.first.weight.detach() - before[0],
                                         model.second.weight.detach() - before[1]]))
    assert all(v == 0.0 for row in st["dw"][2][:2] for v in row)    # the first head didn't move...
    assert close(st["out_before"], out_before)
    assert close(st["out_after"], torch.cat(model(x[3:4]), dim=1)[0].detach())
    assert st["out_after"][:2] != st["out_before"][:2]               # ...but its outputs did: the body moved


def test_a_second_update_stage_shows_the_change_since_the_first(setup):
    model, tr, x, y, path = setup
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    step = lambda: (opt.zero_grad(), (0.5 * ((model(x) - y) ** 2).mean()).backward(), opt.step())
    w0 = model[2].weight.detach().clone()
    rec = tr.begin(0)
    step()
    rec.update("First", x[1])
    w1, out1 = model[2].weight.detach().clone(), model(x[1]).detach()
    step(); step()
    rec.update("Second", x[1])
    rec.save()
    first, second = read(path)[1][0]["stages"]
    assert close(first["dw"][1], w1 - w0)
    assert close(second["dw"][1], model[2].weight.detach() - w1)
    assert close(second["out_before"], out1) and close(second["out_after"], model(x[1]).detach())


def test_heads_forward_can_draw_a_copy(heads_setup):
    model, tr, x, _ = heads_setup
    other = TwoHeaded(seed=1)
    rec = tr.begin(0)
    rec.forward("Other", x, row=1, model=other)
    h = other.body(x[1:2])
    assert close(rec.stages[0]["acts"][3], torch.cat([other.first(h), other.second(h)], dim=1)[0])
    assert close(rec.stages[0]["w"][2], torch.cat([other.first.weight, other.second.weight]))
    assert all(not m._forward_hooks for m in other.modules())


def test_tracing_heads_changes_nothing(tmp_path):
    def train(trace):
        model = TwoHeaded()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        tr = Tracer(model, tmp_path / "t.jsonl", every=2, heads=heads_of(model)) if trace else None
        torch.manual_seed(5)
        for step in range(6):
            x, y = torch.randn(8, 4), torch.randint(0, 2, (8,))
            loss_fn = lambda rows: F.cross_entropy(model(x[rows])[0], y[rows]) + (model(x[rows])[1] ** 2).mean()
            rec = tr.begin(step) if tr else None
            if rec:
                rec.forward("F", x, row=1)
                rec.backward("B", lambda: F.cross_entropy(model(x[1:2])[0], y[1:2]))
            opt.zero_grad()
            loss_fn(slice(None)).backward()
            opt.step()
            if rec:
                rec.update("U", x[1])
                rec.save()
        return model

    a, b = train(False), train(True)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


@pytest.mark.parametrize("heads, match", [
    (lambda m: {"Body": m.body[1]}, "nn.Linear"),
    (lambda m: {"Stray": nn.Linear(16, 2)}, "isn't a layer"),
    (lambda m: {"A": m.first, "B": m.first}, "only once"),
    (lambda m: {"A": m.first, "Inner": m.body[0]}, "same features"),
])
def test_heads_it_cannot_draw_are_refused(tmp_path, heads, match):
    model = TwoHeaded()
    with pytest.raises(ValueError, match=match):
        Tracer(model, tmp_path / "t.jsonl", heads=heads(model))


def test_a_two_headed_model_without_heads_is_refused(tmp_path):
    with pytest.raises(ValueError, match="in order"):
        Tracer(TwoHeaded(), tmp_path / "t.jsonl")


# ---- frozen layers: weights with requires_grad False ----------------------------------------------

def test_a_frozen_layer_gets_no_gradient_and_the_rest_the_usual_one(tmp_path):
    """Body frozen, one head frozen: autograd never reaches them, so the backward stage draws zeros
    there (and, say, for the input layer feeding only frozen ones) and plain autograd's numbers for
    the head that still learns."""
    model = TwoHeaded()
    model.body.requires_grad_(False)
    model.first.requires_grad_(False)
    tr = Tracer(model, tmp_path / "t.jsonl", units=16, heads=heads_of(model))
    x = torch.randn(4, 4)
    rec = tr.begin(0)
    rec.backward("B", lambda: (model(x[:1])[1][0, 0] - 2.0) ** 2)
    st = rec.stages[0]
    assert all(v == 0.0 for k in (1, 2) for v in st["g_unit"][k])         # no gradient in the body
    assert st["g_unit"][3][:2] == [0.0, 0.0] and st["g_unit"][3][2] != 0.0
    assert all(v == 0.0 for row in st["g_w"][0] + st["g_w"][1] + st["g_w"][2][:2] for v in row)
    ref = TwoHeaded()
    out = ref.second(ref.body(x[:1]))
    out.retain_grad()
    ((out[0, 0] - 2.0) ** 2).backward()
    assert close(st["g_unit"][3][2], out.grad[0, 0]) and close(st["g_w"][2][2], ref.second.weight.grad[0])
    assert all(p.grad is None for p in model.parameters())


def test_every_stage_says_which_layers_are_frozen(tmp_path):
    model = TwoHeaded()
    tr = Tracer(model, tmp_path / "t.jsonl", heads=heads_of(model))
    x = torch.randn(4, 4)
    rec = tr.begin(0)
    rec.forward("Nothing frozen", x)
    model.body[0].requires_grad_(False)
    model.first.requires_grad_(False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    rec.forward("F", x)
    rec.backward("B", lambda: model(x[:1])[1].sum())
    (model(x)[1] ** 2).mean().backward()
    opt.step()
    rec.update("U", x[0])
    rec.info("I")
    assert "frozen" not in rec.stages[0]                                   # old traces stay as they were
    for st in rec.stages[1:]:
        assert st["frozen"] == [True, False, True, False]                  # one per hooked layer, heads last
    assert all(v == 0.0 for row in rec.stages[3]["dw"][0] for v in row)


def test_a_loss_that_reaches_no_trainable_weight_draws_zeros(tmp_path):
    model = mlp()
    model.requires_grad_(False)
    rec = Tracer(model, tmp_path / "t.jsonl").begin(0)
    rec.backward("B", lambda: model(torch.randn(1, 4)).sum())
    st = rec.stages[0]
    assert all(v == 0.0 for col in st["g_unit"][1:] for v in col) and all(n == 0.0 for n in st["norm_g"])


def test_a_loss_cut_off_from_the_network_draws_zeros(tmp_path):
    model = mlp()
    rec = Tracer(model, tmp_path / "t.jsonl").begin(0)
    rec.backward("B", lambda: model(torch.randn(1, 4)).detach().sum())   # the pass ran, the loss doesn't depend on it
    assert all(v == 0.0 for col in rec.stages[0]["g_unit"][1:] for v in col)
