"""Tests for nnviz's tracer, each checked against plain PyTorch doing the same thing by hand.

    uv run pytest nnviz
"""

import json

import pytest
import torch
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
