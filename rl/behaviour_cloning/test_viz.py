"""Tests for the nnviz hookup (viz.py): tracing must not change training, and each recorded update
must hold the four stages with the right numbers, for a row of the batch the update really trained on.

Covers rl/behaviour_cloning/viz.py, clone()'s trace arguments in run.py, the panel labels from
run_dagger.py (dagger_who) and run_mixed.py (who_drove), and tracing the fork's heads (heads.train's
trace arguments, and run_fork.py's run_view passing them to seed 0's head).

    uv run pytest rl/behaviour_cloning/test_viz.py
"""

import json
import math

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

import rl.behaviour_cloning.bc as bc
import rl.behaviour_cloning.dagger as dg
import rl.behaviour_cloning.fork as fk
import rl.behaviour_cloning.heads as hd
import rl.behaviour_cloning.mixed as mx
import rl.q_regression.data as qd
from rl.behaviour_cloning.run import LR, clone
from rl.behaviour_cloning.run_dagger import dagger_who
from rl.behaviour_cloning.run_fork import run_view
from rl.behaviour_cloning.run_mixed import filtered, who_drove
from rl.behaviour_cloning.viz import find_rows
from rl.dqn.q_net import QNet

BATCH = 16
ACTIONS = ["Left", "Right"]
STAGES = ["Batch", "Loss", "Backprop", "Update"]


def recording(act, n_episodes, seed):
    env = gym.make("CartPole-v1")
    d = bc.rollout(env, act, n_episodes, seed=seed)
    env.close()
    return d


@pytest.fixture(scope="module")
def data():
    """6 episodes of the lean driver, then 1 of the swing driver: 7 episodes of different lengths."""
    d = dg.aggregate(recording(mx.lean_driver, 6, seed=0), recording(mx.swing_driver, 1, seed=100))
    assert len(d.actions) % BATCH  # a short last batch, so the epoch count has to round up
    return d


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()][1:]


def stages(rec):
    return {s["name"]: s for s in rec["stages"]}


def panel(stage, title):
    return dict(next(g["rows"] for g in stage["groups"] if g["title"] == title))


def num(text):
    return float(text.replace("\u2212", "-"))


def traced(data, path, seed=0, epochs=2, every=1, who=None):
    return clone(data, data, seed, epochs, batch_size=BATCH, trace=path, trace_every=every, who=who)


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# ------------------------------------------------------------------------------ tracing itself


def test_tracing_changes_nothing(data, tmp_path):
    plain, plain_losses = clone(data, data, 0, 2, batch_size=BATCH)
    watched, watched_losses = traced(data, tmp_path / "t.jsonl", every=1)
    assert records(tmp_path / "t.jsonl")
    assert watched_losses == plain_losses
    assert same_weights(watched, plain)


def test_tracing_and_on_epoch_together_change_nothing(data, tmp_path):
    plain, plain_losses = clone(data, data, 1, 2, batch_size=BATCH)
    calls = []
    both, both_losses = clone(data, data, 1, 2, batch_size=BATCH, on_epoch=lambda *a: calls.append(a),
                              trace=tmp_path / "t.jsonl", trace_every=3)
    assert [c[0] for c in calls] == [1, 2]
    assert both_losses == plain_losses and same_weights(both, plain)


def test_one_record_per_epoch_by_default(data, tmp_path):
    path = tmp_path / "t.jsonl"
    traced(data, path, epochs=3, every=None)
    n_batches = math.ceil(len(data.actions) / BATCH)
    recs = records(path)
    assert [r["step"] for r in recs] == [0, n_batches, 2 * n_batches]
    assert [r["meta"] for r in recs] == [{"epoch": str(e), "batch": f"1 of {n_batches}"} for e in (1, 2, 3)]
    assert all([s["name"] for s in r["stages"]] == STAGES for r in recs)


def test_trace_every_counts_updates(data, tmp_path):
    path = tmp_path / "t.jsonl"
    traced(data, path, epochs=2, every=5)
    n_batches = math.ceil(len(data.actions) / BATCH)
    recs = records(path)
    assert [r["step"] for r in recs] == list(range(0, 2 * n_batches, 5))
    for r in recs:
        epoch, batch = divmod(r["step"], n_batches)
        assert r["meta"] == {"epoch": str(epoch + 1), "batch": f"{batch + 1} of {n_batches}"}


def test_the_header_names_logits(data, tmp_path):
    path = tmp_path / "t.jsonl"
    traced(data, path, epochs=1, every=100)
    header = json.loads(path.read_text().splitlines()[0])
    assert header["output_names"] == ["Left logit", "Right logit"]
    assert header["layer_names"][-1] == "Logits"
    assert header["sizes"] == [4, 64, 64, 2]


# --------------------------------------------------------------------- the numbers on screen


def test_each_record_follows_row_0_of_the_batch_its_update_trained_on(data, tmp_path):
    """Retrain the same copy by hand, batch by batch, and compare every record with the real batch,
    before and after its update."""
    path = tmp_path / "t.jsonl"
    traced(data, path, seed=3, epochs=2, every=1)
    recs = records(path)

    torch.manual_seed(3)
    net = QNet(4, 2)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    loader = qd.make_loader(TensorDataset(data.obs, data.actions), BATCH, shuffle=True, seed=3)
    k = 0
    for _ in range(2):
        for x, y in loader:
            st = stages(recs[k])
            with torch.no_grad():
                before = net(x)
            assert np.allclose(st["Batch"]["acts"][0], x[0], rtol=1e-4, atol=1e-6)
            assert np.allclose(st["Batch"]["acts"][-1], before[0], rtol=1e-4, atol=1e-6)
            assert panel(st["Batch"], f"Row 1 of {len(x)}")["Label"] == ACTIONS[int(y[0])]
            assert panel(st["Loss"], "This row")["Label"] == ACTIONS[int(y[0])]
            loss = panel(st["Loss"], f"Batch of {len(x)}")["Mean cross-entropy, minimised"]
            assert num(loss) == pytest.approx(F.cross_entropy(before, y).item(), rel=1e-4)

            opt.zero_grad()
            F.cross_entropy(net(x), y).backward()
            opt.step()
            with torch.no_grad():
                after = net(x)
            moved = panel(st["Update"], f"Mean cross-entropy, batch of {len(x)}")
            assert num(moved["Before the step"]) == pytest.approx(F.cross_entropy(before, y).item(), rel=1e-4)
            assert num(moved["After the step"]) == pytest.approx(F.cross_entropy(after, y).item(), rel=1e-4)
            assert np.allclose(st["Update"]["out_after"], after[0], rtol=1e-4, atol=1e-6)
            k += 1
    assert k == len(recs)


def test_output_gradient_is_softmax_minus_the_label(data, tmp_path):
    path = tmp_path / "t.jsonl"
    traced(data, path, epochs=2, every=1)
    for rec in records(path):
        st = stages(rec)
        row = panel(st["Loss"], "This row")
        label = ACTIONS.index(row["Label"])
        p = [num(row["p(left)"]), num(row["p(right)"])]
        assert sum(p) == pytest.approx(1, abs=1e-4)
        want = [p[0] - (label == 0), p[1] - (label == 1)]
        g_out = st["Backprop"]["g_unit"][-1]
        assert np.allclose(g_out, want, atol=2e-5)
        assert g_out[0] == pytest.approx(-g_out[1], abs=1e-5) and g_out[label] < 0 < g_out[1 - label]
        shown = [num(v) for v in panel(st["Backprop"], "Gradient at the output").values()]
        assert np.allclose(shown, want, atol=2e-5)
        assert st["Backprop"]["loss"] == pytest.approx(-math.log(p[label]), rel=1e-3)


def test_update_shows_the_followed_row_before_and_after(data, tmp_path):
    path = tmp_path / "t.jsonl"
    traced(data, path, epochs=2, every=1)
    for rec in records(path):
        st = stages(rec)
        assert st["Update"]["acts"][0] == st["Batch"]["acts"][0]
        assert np.allclose(st["Update"]["out_before"], st["Batch"]["acts"][-1], rtol=1e-4, atol=1e-6)
        name = next(g["title"] for g in st["Update"]["groups"] if g["title"].startswith("p("))
        label = 0 if name == "p(left) on this row" else 1
        p = panel(st["Update"], name)
        for when, logits in (("Before the step", "out_before"), ("After the step", "out_after")):
            want = torch.tensor(st["Update"][logits]).softmax(dim=0)[label].item()
            assert num(p[when]) == pytest.approx(want, rel=1e-3)


def test_panel_names_the_episode_the_step_and_who_played_and_labelled(data, tmp_path):
    path = tmp_path / "t.jsonl"
    who = [(f"Driver {e}", f"Labeller {e}") for e in range(len(data.returns))]
    traced(data, path, epochs=2, every=1, who=who)
    for rec in records(path):
        st = stages(rec)
        x0 = torch.tensor(st["Batch"]["acts"][0])
        i = int(torch.cdist(x0.unsqueeze(0), data.obs).argmin())  # the row on screen (shown to 5 digits)
        e = int(data.episode[i])
        in_episode = (data.episode == e).nonzero().flatten()
        row = panel(st["Batch"], next(g["title"] for g in st["Batch"]["groups"]))
        assert (row["Played by"], row["Labelled by"]) == who[e]
        assert row["Episode"] == f"{e + 1} of {len(data.returns)} (return {data.returns[e]:g})"
        assert row["Step"] == f"{i - int(in_episode[0]) + 1} of {len(in_episode)}"
        assert row["Label"] == ACTIONS[int(data.actions[i])]


def test_who_defaults_to_the_expert(data, tmp_path):
    path = tmp_path / "t.jsonl"
    traced(data, path, epochs=1, every=7)
    for rec in records(path):
        st = stages(rec)
        row = panel(st["Batch"], next(g["title"] for g in st["Batch"]["groups"]))
        assert (row["Played by"], row["Labelled by"]) == ("Expert", "Expert")


def test_who_needs_one_pair_per_episode(data, tmp_path):
    with pytest.raises(ValueError):
        traced(data, tmp_path / "t.jsonl", who=[("Expert", "Expert")])


def test_find_rows():
    obs = torch.tensor([[0.0, 1.0], [2.0, 3.0], [0.0, 1.0], [4.0, 5.0]])
    assert find_rows(obs, torch.tensor([[4.0, 5.0], [0.0, 1.0], [2.0, 3.0]])).tolist() == [3, 0, 1]
    with pytest.raises(RuntimeError):
        find_rows(obs, torch.tensor([[2.0, 3.0], [2.0, 3.5]]))


# ------------------------------------------------------------------ labels for DAgger and mixes


def test_dagger_who_follows_the_rounds():
    assert dagger_who(2, 2, 3) == ([("Expert", "Expert")] * 2 + [("Copy, round 1", "Expert")] * 3
                                   + [("Copy, round 2", "Expert")] * 3)
    assert dagger_who(5, 0, 2) == [("Expert", "Expert")] * 5


def test_dagger_who_fits_the_last_rounds_data():
    expert = torch.nn.Linear(4, 2)
    demos = recording(mx.swing_driver, 2, seed=0)
    env = gym.make("CartPole-v1")
    rounds = dg.dagger(env, expert, demos, lambda d: torch.nn.Linear(4, 2), rounds=2, episodes=3, seed=50)
    env.close()
    assert len(dagger_who(2, 2, 3)) == len(rounds[-1].data.returns)


@pytest.mark.parametrize("keep", [1.0, 0.5, 0.2])
def test_who_drove_matches_the_filtered_data(keep):
    good = recording(mx.swing_driver, 2, seed=0)  # ~200-step episodes, the "expert" here
    weak = recording(mx.lean_driver, 6, seed=7)   # ~40-step episodes
    data, expert_rows = filtered(good, weak, keep)
    labels = who_drove(good, weak, keep, "lean")
    assert len(labels) == len(data.returns)
    assert set(labels) <= {"Expert", "Lean driver"}
    lengths = torch.bincount(data.episode, minlength=len(data.returns)).tolist()
    assert sum(n for n, who in zip(lengths, labels) if who == "Expert") == expert_rows
    if keep == 1.0:
        assert labels == ["Expert"] * 2 + ["Lean driver"] * 6


# ------------------------------------------------------------------------------ the fork's heads

FORK_BATCH = 50


@pytest.fixture(scope="module")
def fork_data():
    """6 episodes of each fork driver: 384 rows, which the rounded view folds into far fewer distinct rows."""
    left = bc.rollout(fk.Fork(), fk.left_driver, 6, seed=0)
    right = bc.rollout(fk.Fork(), fk.right_driver, 6, seed=50)
    d = dg.aggregate(left, right)
    assert len(d.actions) % FORK_BATCH  # a short last batch, so the epoch count has to round up
    return d


def fork_traced(data, head, path, view=fk.coarse, seed=0, epochs=2, every=1):
    return hd.train(head, data, view, seed, epochs, batch_size=FORK_BATCH, trace=path, trace_every=every)


@pytest.mark.parametrize("head", ["mean", "choice"])
def test_tracing_a_head_changes_nothing(fork_data, tmp_path, head):
    plain, plain_losses = hd.train(head, fork_data, fk.coarse, 0, 2, batch_size=FORK_BATCH)
    watched, watched_losses = fork_traced(fork_data, head, tmp_path / "t.jsonl")
    assert records(tmp_path / "t.jsonl")
    assert watched_losses == plain_losses and same_weights(watched, plain)
    assert not watched.training  # train() still hands back the network in eval mode


@pytest.mark.parametrize("head, outputs", [("mean", ["Steering"]),
                                           ("choice", ["Left logit", "Straight logit", "Right logit"])])
def test_a_head_records_the_first_update_of_every_epoch_with_its_outputs_named(fork_data, tmp_path, head, outputs):
    path = tmp_path / "t.jsonl"
    hd.train(head, fork_data, fk.coarse, 0, 3, batch_size=FORK_BATCH, trace=path)
    n_batches = math.ceil(len(fork_data.actions) / FORK_BATCH)
    header = json.loads(path.read_text().splitlines()[0])
    assert header["output_names"] == outputs and header["sizes"] == [2, 64, 64, len(outputs)]
    assert header["input_names"] == ["Position, as seen", "Step / 32"]
    recs = records(path)
    assert [r["step"] for r in recs] == [0, n_batches, 2 * n_batches]
    assert all([s["name"] for s in r["stages"]] == STAGES for r in recs)


def test_the_plan_head_cant_be_traced(fork_data, tmp_path):
    with pytest.raises(ValueError):
        fork_traced(fork_data, "plan", tmp_path / "t.jsonl", epochs=1)


@pytest.mark.parametrize("head", ["mean", "choice"])
def test_each_head_record_follows_row_0_of_its_batch_with_that_rows_own_label(fork_data, tmp_path, head):
    """Retrain the head by hand, batch by batch. In the rounded view many rows look exactly alike with
    different labels, so the label on screen has to be the batch's own, not a look-alike's."""
    path = tmp_path / "t.jsonl"
    fork_traced(fork_data, head, path, seed=2)
    recs = records(path)

    seen = fk.coarse(fork_data.obs)
    targets = fork_data.actions.float().unsqueeze(1) if head == "mean" else fork_data.actions + 1
    loss_fn = F.mse_loss if head == "mean" else F.cross_entropy
    torch.manual_seed(2)
    net = QNet(2, 1 if head == "mean" else 3)
    opt = torch.optim.Adam(net.parameters(), lr=hd.LR)
    loader = qd.make_loader(TensorDataset(seen, targets), FORK_BATCH, shuffle=True, seed=2)
    names = {-1: "Left", 0: "Straight", 1: "Right"}
    k = 0
    for _ in range(2):
        for x, y in loader:
            st = stages(recs[k])
            label = int(y[0, 0]) if head == "mean" else int(y[0]) - 1
            with torch.no_grad():
                before = loss_fn(net(x), y).item()
            row = panel(st["Batch"], f"Row 1 of {len(x)}")
            assert row["Label: the driver\u2019s steering"] == names[label]
            assert num(row["Position, as seen"]) == pytest.approx(float(x[0, 0]), abs=1e-6)
            assert int(row["Step"]) == round(float(x[0, 1]) * fk.STEPS)
            title = "Mean squared error" if head == "mean" else "Mean cross-entropy"
            assert num(panel(st["Loss"], f"Batch of {len(x)}")[f"{title}, minimised"]) == pytest.approx(before, rel=1e-4)
            opt.zero_grad()
            loss_fn(net(x), y).backward()
            opt.step()
            with torch.no_grad():
                after = loss_fn(net(x), y).item()
            moved = panel(st["Update"], f"{title}, batch of {len(x)}")
            assert num(moved["Before the step"]) == pytest.approx(before, rel=1e-4)
            assert num(moved["After the step"]) == pytest.approx(after, rel=1e-4)
            k += 1
    assert k == len(recs)


@pytest.mark.parametrize("head", ["mean", "choice"])
def test_head_panel_counts_the_rows_that_look_the_same(fork_data, tmp_path, head):
    path = tmp_path / "t.jsonl"
    fork_traced(fork_data, head, path)
    seen = fk.coarse(fork_data.obs)
    split = 0
    for rec in records(path):
        st = stages(rec)
        x0 = torch.tensor(st["Batch"]["acts"][0])
        same = (seen - x0).abs().max(dim=1).values < 1e-4   # shown to 5 digits; rounded positions are exact
        steers = fork_data.actions[same]
        alike = panel(st["Batch"], "Rows that look the same")
        assert int(alike["In the recording"].replace(",", "")) == int(same.sum())
        for s, name in ((-1, "left"), (0, "straight"), (1, "right")):
            assert alike[f"Steering {name}"].startswith(f"{int((steers == s).sum()):,} (")
        if head == "mean":
            assert num(alike["Their average steering"]) == pytest.approx(steers.float().mean().item(), abs=1e-4)
        split += bool((steers == -1).any() and (steers == 1).any())
    assert split  # some recorded rows have look-alikes from both drivers


def test_mean_head_gradient_is_twice_the_error(fork_data, tmp_path):
    path = tmp_path / "t.jsonl"
    fork_traced(fork_data, "mean", path)
    for rec in records(path):
        st = stages(rec)
        row = panel(st["Loss"], "This row")
        steering, label = num(row["Steering now"]), num(row["Label"])
        assert num(row["Squared error (steering \u2212 label)\u00b2"]) == pytest.approx((steering - label) ** 2, rel=1e-3, abs=1e-9)
        assert st["Backprop"]["g_unit"][-1][0] == pytest.approx(2 * (steering - label), rel=1e-3, abs=1e-6)
        shown = num(panel(st["Backprop"], "Gradient at the output")["\u2202L/\u2202 steering = 2 \u00d7 (steering \u2212 label)"])
        assert shown == pytest.approx(2 * (steering - label), rel=1e-3, abs=1e-6)
        assert st["Update"]["acts"][0] == st["Batch"]["acts"][0]
        assert st["Update"]["out_before"][0] == pytest.approx(steering, rel=1e-4, abs=1e-6)
        moved = panel(st["Update"], "Steering on this row")
        assert num(moved["After the step"]) == pytest.approx(st["Update"]["out_after"][0], rel=1e-4, abs=1e-6)


def test_choice_head_gradient_is_softmax_minus_the_label(fork_data, tmp_path):
    path = tmp_path / "t.jsonl"
    fork_traced(fork_data, "choice", path)
    for rec in records(path):
        st = stages(rec)
        row = panel(st["Loss"], "This row")
        p = [num(row[f"p({n})"]) for n in ("left", "straight", "right")]
        label = ["Left", "Straight", "Right"].index(row["Label"])
        want = [p[k] - (k == label) for k in range(3)]
        assert np.allclose(st["Backprop"]["g_unit"][-1], want, atol=2e-5)
        assert sum(st["Backprop"]["g_unit"][-1]) == pytest.approx(0, abs=5e-5)  # three values shown to 5 digits
        assert np.allclose([num(v) for v in panel(st["Backprop"], "Gradient at the output").values()], want, atol=2e-5)
        assert st["Backprop"]["loss"] == pytest.approx(-math.log(p[label]), rel=1e-3)
        assert st["Update"]["acts"][0] == st["Batch"]["acts"][0]
        assert np.allclose(st["Update"]["out_before"], st["Batch"]["acts"][-1], rtol=1e-4, atol=1e-6)
        moved = panel(st["Update"], f"p({row['Label'].lower()}) on this row")
        for when, logits in (("Before the step", "out_before"), ("After the step", "out_after")):
            want_p = torch.tensor(st["Update"][logits]).softmax(dim=0)[label].item()
            assert num(moved[when]) == pytest.approx(want_p, rel=1e-3)


def test_run_view_traces_only_seed_0s_chosen_head(fork_data, tmp_path):
    path = tmp_path / "t.jsonl"
    trace = {"head": "choice", "trace": path, "trace_every": 5, "title": "Fork, choice head"}
    traced_out = run_view(fork_data, fk.coarse, seeds=2, epochs=1, n_eval=3, trace=trace)
    plain_out = run_view(fork_data, fk.coarse, seeds=2, epochs=1, n_eval=3)
    assert traced_out == plain_out
    header = json.loads(path.read_text().splitlines()[0])
    assert header["title"] == "Fork, choice head" and header["sizes"][-1] == 3
    n_updates = math.ceil(len(fork_data.actions) / hd.BATCH_SIZE)  # one epoch of seed 0's choice head only
    assert [r["step"] for r in records(path)] == list(range(0, n_updates, 5))
    alone = tmp_path / "alone.jsonl"  # seed 0's choice head traced on its own records the same steps
    hd.train("choice", fork_data, fk.coarse, 0, 1, trace=alone, trace_every=5)
    assert records(path) == records(alone)
