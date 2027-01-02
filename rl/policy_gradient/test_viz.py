"""Tests for the nnviz hookups in viz.py, for actor-critic with one network and for freezing part of
that network: tracing must not change training, and each record must hold the right stages with the
right numbers, for a push the update or the fit really trained on.

Covers rl/policy_gradient/viz.py, run_shared.run()'s and run_freeze.run()'s trace arguments, and
both scripts' --trace.

    uv run pytest rl/policy_gradient/test_viz.py
"""

import copy
import json

import gymnasium as gym
import pytest
import torch
import torch.nn.functional as F

import rl.policy_gradient.run_shared as rs
import rl.policy_gradient.viz as viz
from rl.policy_gradient.actor_critic import Transitions, td_errors, td_targets
from rl.policy_gradient.run_shared import SETTINGS, TRACE, run
from rl.policy_gradient.shared import TwoHeads, train_shared

GAMMA, LAM, C = 0.99, 0.95, 0.5
BEFORE = ["Batch", "Grade", "Actor\u2019s term", "Critic\u2019s term", "Both terms"]


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()][1:]


def stages(rec):
    return {s["name"]: s for s in rec["stages"]}


def panel(stage, title):
    """A panel group's rows as {label: text}."""
    return dict(next(g["rows"] for g in stage["groups"] if g["title"] == title or g["title"].startswith(title)))


def num(text):
    return float(text.replace("\u2212", "-").replace(",", ""))


def close(a, b, tol=1e-3):
    a, b = torch.tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    return torch.allclose(a, b, rtol=tol, atol=1e-5)


def traced(tmp_path, steps, critic_steps, iterations=2, batch=2, every=1, seed=0):
    """train_shared on CartPole with the watcher attached. Returns the records, and per iteration the
    network before its first step, the network after its combined steps, the episodes, the grades and
    the two KLs train_shared reported."""
    torch.manual_seed(seed)
    net = TwoHeads(4, 2)
    env = gym.make("CartPole-v1")
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    path = tmp_path / "t.jsonl"
    tracer = viz.make_tracer(net, path, every)
    handle = viz.watch(net, optimizer, tracer, iterations, seed, GAMMA, LAM, C, steps, critic_steps)
    seen = []

    def on_batch(i, episodes, grades):
        seen.append({"start": copy.deepcopy(net)})
        handle.on_batch(i, episodes, grades)

    count = {"k": 0}

    def after_step(opt, args, kwargs):  # registered after the watcher's, so it runs after it
        count["k"] += 1
        if (count["k"] - 1) % (steps + critic_steps) + 1 == steps:
            seen[-1]["combined"] = copy.deepcopy(net)

    optimizer.register_step_post_hook(after_step)

    def on_iteration(i, episodes, grades, kl_combined, kl_critic):
        seen[-1].update(episodes=episodes, grades=grades.clone(), kl_combined=kl_combined, kl_critic=kl_critic)

    train_shared(env, net, optimizer, iterations, batch, seed=seed, gamma=GAMMA, lam=LAM, value_coef=C,
                 steps=steps, critic_steps=critic_steps, on_iteration=on_iteration, on_batch=on_batch)
    handle.remove()
    tracer.close()
    env.close()
    return records(path), seen


def followed(rec):
    """The index of the push a record follows, from the Batch stage's panel ("Push r of N")."""
    title = next(g["title"] for g in stages(rec)["Batch"]["groups"] if g["title"].startswith("Push "))
    return int(title.split()[1]) - 1


# ---------------------------------------------------------------- tracing changes nothing


@pytest.mark.parametrize("name", list(SETTINGS))
def test_tracing_changes_nothing(tmp_path, name):
    plain = run(seed=1, iterations=3, batch=2, lr=1e-2, **SETTINGS[name])
    watched = run(seed=1, iterations=3, batch=2, lr=1e-2, **SETTINGS[name], trace=tmp_path / "t.jsonl", trace_every=1)
    assert plain == watched
    assert len(records(tmp_path / "t.jsonl")) == 3


def test_tracing_repeats_exactly(tmp_path):
    a = run(seed=2, iterations=2, batch=2, lr=1e-2, steps=1, critic_steps=2, trace=tmp_path / "a.jsonl", trace_every=1)
    b = run(seed=2, iterations=2, batch=2, lr=1e-2, steps=1, critic_steps=2, trace=tmp_path / "b.jsonl", trace_every=1)
    assert a == b and records(tmp_path / "a.jsonl") == records(tmp_path / "b.jsonl")


def test_tracing_leaves_torch_global_random_state_alone(tmp_path):
    """The watcher draws the followed push from its own generator, never from torch's global one."""
    def after(**trace):
        run(seed=1, iterations=2, batch=2, lr=1e-2, steps=1, critic_steps=1, **trace)
        return torch.rand(3)

    assert torch.equal(after(), after(trace=tmp_path / "t.jsonl", trace_every=1))


# ---------------------------------------------------------------- what gets recorded


def test_the_tracer_draws_the_body_and_both_heads(tmp_path):
    net = TwoHeads(4, 2)
    tracer = viz.make_tracer(net, tmp_path / "t.jsonl", 1)
    header = json.loads((tmp_path / "t.jsonl").read_text().splitlines()[0])
    assert header["sizes"] == [4, 64, 64, 3] and header["output_names"] == ["Left logit", "Right logit", "V(s)"]
    assert header["heads"] == [{"name": "Policy head", "size": 2}, {"name": "Value head", "size": 1}]
    tracer.close()


@pytest.mark.parametrize("steps, critic_steps, after", [
    (1, 0, ["Update"]),
    (1, 3, ["Update", "Critic-only step", "After 3 critic-only steps"]),
    (4, 0, ["After 4 combined steps"]),
    (0, 2, ["Critic-only step", "After 2 critic-only steps"]),
])
def test_each_setting_records_its_stages(tmp_path, steps, critic_steps, after):
    recs, _ = traced(tmp_path, steps, critic_steps)
    before = BEFORE if steps else BEFORE[:2]
    assert [[s["name"] for s in r["stages"]] for r in recs] == [before + after] * 2


def test_one_update_in_every_trace_every_is_recorded(tmp_path):
    recs, _ = traced(tmp_path, 1, 0, iterations=5, every=2)
    assert [r["step"] for r in recs] == [0, 2, 4]
    assert [r["meta"]["update"] for r in recs] == ["1 of 5", "3 of 5", "5 of 5"]
    run(seed=0, iterations=3, batch=1, lr=1e-2, steps=1, critic_steps=0, trace=tmp_path / "r.jsonl", trace_every=2)
    assert [r["step"] for r in records(tmp_path / "r.jsonl")] == [0, 2]


@pytest.mark.parametrize("r, expected", [(0, (0, 1)), (2, (0, 3)), (3, (1, 1)), (4, (2, 1)), (8, (2, 5))])
def test_where_finds_the_episode_and_step_of_a_row(r, expected):
    assert viz.where([3, 1, 5], r) == expected


def test_where_refuses_a_row_past_the_end():
    with pytest.raises(IndexError):
        viz.where([3, 1, 5], 9)


def test_batch_and_grade_follow_a_push_the_update_trained_on(tmp_path):
    recs, seen = traced(tmp_path, 1, 2)
    for rec, it in zip(recs, seen):
        rows = Transitions(*[torch.cat(f) for f in zip(*it["episodes"])])
        r, st, net = followed(rec), stages(rec), it["start"]
        lengths = [len(e.actions) for e in it["episodes"]]
        with torch.no_grad():
            logits, values = net(rows.obs)
            delta = td_errors(net.values, rows, GAMMA)
        assert close(st["Batch"]["acts"][0], rows.obs[r])
        assert close(st["Batch"]["acts"][3], torch.cat([logits[r], values[r]]))
        row = panel(st["Batch"], "Push ")
        ep, step = int(row["Episode"].split()[0]) - 1, int(row["Step"].split()[0])
        assert sum(lengths[:ep]) + step - 1 == r
        assert row["Pushed"] == viz.ACTIONS[int(rows.actions[r])]
        grade = panel(st["Grade"], "This push")
        assert num(grade["Grade, GAE with \u03bb = 0.95"]) == pytest.approx(float(it["grades"][r]), rel=1e-4, abs=1e-6)
        assert num(grade["TD error \u03b4 = y \u2212 V(s)"]) == pytest.approx(float(delta[r]), rel=1e-4, abs=1e-6)


def test_each_term_reaches_only_its_own_head_and_the_body_gets_both(tmp_path):
    recs, seen = traced(tmp_path, 1, 0)
    for rec, it in zip(recs, seen):
        rows = Transitions(*[torch.cat(f) for f in zip(*it["episodes"])])
        r, st, net = followed(rec), stages(rec), it["start"]
        a, g = int(rows.actions[r]), float(it["grades"][r])
        with torch.no_grad():
            p = net.logits(rows.obs[r:r + 1])[0].softmax(0)
            v, y = float(net.values(rows.obs[r:r + 1])[0, 0]), float(td_targets(net.values, rows, GAMMA)[r])
        actor, critic, both = st["Actor\u2019s term"], st["Critic\u2019s term"], st["Both terms"]
        assert close(actor["g_unit"][3], [g * (float(p[0]) - (a == 0)), g * (float(p[1]) - (a == 1)), 0.0])
        assert close(critic["g_unit"][3], [0.0, 0.0, 2 * C * (v - y)])
        assert actor["g_unit"][3][2] == 0.0 and critic["g_unit"][3][:2] == [0.0, 0.0]
        for stage in (actor, critic):                       # the panel's numbers are the drawn ones
            shown = [num(v) for v in panel(stage, "Gradient at the outputs").values()]
            assert close(shown, stage["g_unit"][3])
        for k in (1, 2, 3):
            assert close(both["g_unit"][k], [u + w for u, w in zip(actor["g_unit"][k], critic["g_unit"][k])])


def test_the_body_pull_panel_matches_the_batch_losses(tmp_path):
    recs, seen = traced(tmp_path, 1, 0, iterations=1)
    rec, it = recs[0], seen[0]
    net = it["start"]
    rows = Transitions(*[torch.cat(f) for f in zip(*it["episodes"])])
    targets = td_targets(net.values, rows, GAMMA)
    logits, values = net(rows.obs)
    body = list(net.body.parameters())
    flat = lambda loss: torch.cat([g.flatten() for g in torch.autograd.grad(loss, body, retain_graph=True)])
    ga = flat((it["grades"] * F.cross_entropy(logits, rows.actions, reduction="none")).mean())
    gc = flat(C * ((values[:, 0] - targets) ** 2).mean())
    pull = panel(stages(rec)["Both terms"], "The body\u2019s weights, all")
    assert num(pull["Actor\u2019s term, size of its gradient"]) == pytest.approx(float(ga.norm()), rel=1e-4)
    assert num(pull["Critic\u2019s term, size of its gradient"]) == pytest.approx(float(gc.norm()), rel=1e-4)
    assert num(pull["Both terms"]) == pytest.approx(float((ga + gc).norm()), rel=1e-4)
    cos = float(ga @ gc / (ga.norm() * gc.norm()))
    assert num(pull["Same direction? cos(actor\u2019s, critic\u2019s)"]) == pytest.approx(cos, rel=1e-3, abs=1e-5)


def test_the_updates_report_the_kls_train_shared_reports(tmp_path):
    recs, seen = traced(tmp_path, 1, 3)
    key = "How far the policy moved: mean KL(before \u2016 after)"
    for rec, it in zip(recs, seen):
        st = stages(rec)
        assert num(panel(st["Update"], "All ")[key]) == pytest.approx(it["kl_combined"], rel=1e-4, abs=1e-8)
        assert num(panel(st["After 3 critic-only steps"], "All ")[key]) == pytest.approx(it["kl_critic"], rel=1e-4, abs=1e-8)


def test_several_combined_steps_report_the_kl_along_the_way(tmp_path):
    recs, seen = traced(tmp_path, 5, 0)
    for rec, it in zip(recs, seen):
        along = panel(stages(rec)["After 5 combined steps"], "How far the policy has moved")
        assert list(along) == ["Mean KL after step 1", "Mean KL after step 2", "Mean KL after step 5"]
        assert num(along["Mean KL after step 5"]) == pytest.approx(it["kl_combined"], rel=1e-4, abs=1e-8)
    # the first update's first two steps are those of a run that takes one or two steps per batch
    for k in (1, 2):
        _, short = traced(tmp_path / str(k), k, 0, iterations=1)
        assert num(panel(stages(recs[0])["After 5 combined steps"], "How far")[f"Mean KL after step {k}"]) \
            == pytest.approx(short[0]["kl_combined"], rel=1e-4, abs=1e-8)


def test_the_update_stages_draw_each_phases_own_change(tmp_path):
    """Update: from the network before the step to the one after the combined step. After the
    critic-only steps: from there to the end, with every policy-head weight unchanged."""
    recs, seen = traced(tmp_path, 1, 3)
    for rec, it in zip(recs, seen):
        st, start, mid = stages(rec), it["start"], it["combined"]
        r = followed(rec)
        rows = Transitions(*[torch.cat(f) for f in zip(*it["episodes"])])
        heads = lambda n: torch.cat([n.policy_head.weight, n.value_head.weight]).detach()[:, :8]   # 8 units drawn
        assert close(st["Update"]["dw"][2], heads(mid) - heads(start))
        assert close(st["Update"]["dw"][1], (mid.body[2].weight - start.body[2].weight).detach()[:8, :8])
        with torch.no_grad():
            out = lambda n: torch.cat(n(rows.obs[r:r + 1]), dim=1)[0]
            assert close(st["Update"]["out_before"], out(start)) and close(st["Update"]["out_after"], out(mid))
            assert close(st["After 3 critic-only steps"]["out_before"], out(mid))
        critic_only = st["After 3 critic-only steps"]
        assert all(v == 0.0 for row in critic_only["dw"][2][:2] for v in row)   # the policy head's rows
        assert any(v != 0.0 for row in critic_only["dw"][2][2:] for v in row)   # the value head's
        assert any(v != 0.0 for row in critic_only["dw"][0] for v in row)       # the body's
        assert critic_only["out_after"][:2] != critic_only["out_before"][:2]    # and the logits moved
        change = panel(critic_only, "Largest change")
        assert num(change["Policy head"]) == 0 and num(change["Body layer 1"]) > 0


# ---------------------------------------------------------------- the run script


def test_trace_names_the_three_settings():
    assert TRACE == {"one-step": "one combined step", "critic-only": "combined + 19 critic-only",
                     "twenty-steps": "20 combined steps"}


def test_trace_runs_one_setting_and_keeps_its_results_out_of_results(tmp_path, monkeypatch):
    import nnviz.server
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rs, "RESULTS", tmp_path / "results")           # where a full run would write
    monkeypatch.setattr(nnviz.server, "serve", lambda trace, *a, **k: "http://127.0.0.1:0/")
    monkeypatch.setattr("builtins.input", lambda *a: "")
    rs.main(["--seeds", "1", "--iterations", "2", "--batch", "1", "--trace", "critic-only", "--trace-every", "1"])
    trace = tmp_path / "runs" / "shared_critic-only_seed0.jsonl"
    assert [r["step"] for r in records(trace)] == [0, 1]
    assert json.loads(trace.read_text().splitlines()[0])["title"].endswith("combined + 19 critic-only")
    out = json.loads((tmp_path / "runs" / "shared_run.json").read_text())
    assert list(out["runs"]) == ["combined + 19 critic-only"]
    assert not (tmp_path / "results").exists()


# ================================================================ freezing part of the network

import rl.policy_gradient.run_freeze as rf
from rl.policy_gradient.freeze import fit_value_head
from rl.policy_gradient.shared import mean_kl

FIT = ["Batch", "Critic\u2019s term", "The optimizer"]


def trained_policy():
    """A small trained TwoHeads and the optimizer it trained with, last gradients kept (as run_freeze has them)."""
    return rf.train_policy(seed=0, iterations=2, batch=2, lr=1e-2)


def traced_fit(tmp_path, setting, iterations=2, batch=2, steps=3, every=1, seed=0, trained=None):
    """fit_value_head on CartPole with the fitting watcher attached, the network set up the way run_freeze
    sets `setting` up. Returns the records, and per iteration: the network before its first step, after
    its first step and after its last, and the episodes."""
    net0, opt0, _ = trained or trained_policy()
    net, opt = rf.carry_on(net0, opt0, 1e-2, rf.SETTINGS[setting], head_seed=123)
    path = tmp_path / "f.jsonl"
    tracer = viz.make_tracer(net, path, every)
    handle = viz.watch_fit(net, opt, tracer, iterations, seed, GAMMA, steps)
    seen, count = [], {"k": 0}

    def on_batch(i, episodes):
        seen.append({"start": copy.deepcopy(net), "episodes": episodes})
        handle.on_batch(i, episodes)

    def after_step(o, args, kwargs):  # registered after the watcher's, so it runs after it
        count["k"] += 1
        if count["k"] % steps == 1 or steps == 1:
            seen[-1]["first"] = copy.deepcopy(net)
        if count["k"] % steps == 0:
            seen[-1]["end"] = copy.deepcopy(net)

    opt.register_step_post_hook(after_step)
    env = gym.make("CartPole-v1")
    fit_value_head(net, env, opt, iterations, batch, seed=seed, gamma=GAMMA, steps=steps,
                   set_to_none=rf.SETTINGS[setting]["set_to_none"], on_batch=on_batch)
    handle.remove()
    tracer.close()
    env.close()
    return records(path), seen


ZEROED, NONE = "same optimizer, gradients zeroed", "same optimizer, gradients set to None"
NEW, FRESH = "new optimizer on the value head", "fresh value head, new optimizer"


@pytest.mark.parametrize("name", list(rf.SETTINGS))
def test_tracing_the_fit_changes_nothing(tmp_path, name):
    one = {name: rf.SETTINGS[name]}
    plain = rf.run(seed=1, iterations=2, batch=2, lr=1e-2, fit_iterations=2, settings=one)
    watched = rf.run(seed=1, iterations=2, batch=2, lr=1e-2, fit_iterations=2, settings=one,
                     trace=tmp_path / "f.jsonl", trace_every=1)
    assert plain == watched
    assert len(records(tmp_path / "f.jsonl")) == 2


def test_a_trace_records_one_setting_only(tmp_path):
    with pytest.raises(ValueError, match="one setting"):
        rf.run(seed=0, iterations=1, batch=1, lr=1e-2, fit_iterations=1, trace=tmp_path / "t.jsonl")
    assert not (tmp_path / "t.jsonl").exists()


@pytest.mark.parametrize("steps", [1, 3])
def test_each_fitting_batch_records_its_stages(tmp_path, steps):
    recs, _ = traced_fit(tmp_path, ZEROED, steps=steps)
    assert [[s["name"] for s in r["stages"]] for r in recs] == [FIT + [f"After {steps} steps"]] * 2


def test_a_fit_with_no_steps_records_the_batch_and_the_critics_term(tmp_path):
    net0, opt0, _ = trained_policy()
    net, opt = rf.carry_on(net0, opt0, 1e-2, rf.SETTINGS[ZEROED])
    tracer = viz.make_tracer(net, tmp_path / "f.jsonl", 1)
    handle = viz.watch_fit(net, opt, tracer, 2, 0, GAMMA, 0)
    env = gym.make("CartPole-v1")
    fit_value_head(net, env, opt, 2, 2, seed=0, gamma=GAMMA, steps=0, on_batch=handle.on_batch)
    env.close()
    assert [[s["name"] for s in r["stages"]] for r in records(tmp_path / "f.jsonl")] == [FIT[:2]] * 2


def test_tracing_the_fit_leaves_torch_global_random_state_alone(tmp_path):
    """The fitting watcher draws the followed push from its own generator, never from torch's global one."""
    def after(**trace):
        rf.run(seed=1, iterations=2, batch=2, lr=1e-2, fit_iterations=2, settings={ZEROED: rf.SETTINGS[ZEROED]}, **trace)
        return torch.rand(3)

    assert torch.equal(after(), after(trace=tmp_path / "f.jsonl", trace_every=1))


def test_one_fitting_batch_in_every_trace_every_is_recorded(tmp_path):
    recs, _ = traced_fit(tmp_path, NEW, iterations=5, every=2, steps=1)
    assert [r["step"] for r in recs] == [0, 2, 4]
    assert [r["meta"]["batch"] for r in recs] == ["1 of 5", "3 of 5", "5 of 5"]
    rf.run(seed=0, iterations=1, batch=1, lr=1e-2, fit_iterations=3, settings={NEW: rf.SETTINGS[NEW]},
           trace=tmp_path / "r.jsonl", trace_every=2)
    assert [r["step"] for r in records(tmp_path / "r.jsonl")] == [0, 2]


def test_the_batch_follows_a_push_the_fit_trained_on(tmp_path):
    recs, seen = traced_fit(tmp_path, ZEROED)
    for rec, it in zip(recs, seen):
        rows = Transitions(*[torch.cat(f) for f in zip(*it["episodes"])])
        r = followed(rec)
        with torch.no_grad():
            logits, values = it["start"](rows.obs)
        assert close(stages(rec)["Batch"]["acts"][0], rows.obs[r])
        assert close(stages(rec)["Batch"]["acts"][3], torch.cat([logits[r], values[r]]))


@pytest.mark.parametrize("name", list(rf.SETTINGS))
def test_the_critics_term_reaches_only_the_value_head(tmp_path, name):
    recs, seen = traced_fit(tmp_path, name)
    for rec, it in zip(recs, seen):
        st = stages(rec)["Critic\u2019s term"]
        rows = Transitions(*[torch.cat(f) for f in zip(*it["episodes"])])
        r, net = followed(rec), it["start"]
        with torch.no_grad():
            v, y = float(net.values(rows.obs[r:r + 1])[0, 0]), float(td_targets(net.values, rows, GAMMA)[r])
        assert all(u == 0.0 for k in (1, 2) for u in st["g_unit"][k])      # the frozen body gets nothing
        assert close(st["g_unit"][3], [0.0, 0.0, 2 * (v - y)])
        assert st["frozen"] == [True, True, True, False]


def test_the_optimizer_stage_says_what_each_setting_does_to_the_frozen_parts(tmp_path):
    trained = trained_policy()
    rows, notes = {}, {}
    for name in rf.SETTINGS:
        recs, _ = traced_fit(tmp_path / str(len(rows)), name, trained=trained)
        rows[name] = panel(stages(recs[0])["The optimizer"], "What the first step will do")
        notes[name] = stages(recs[0])["The optimizer"]["note"]
    assert "Adam steps them anyway" in notes[ZEROED]
    assert "Adam skips a weight with no .grad" in notes[NONE]
    assert all("trainable(net)" in notes[n] for n in (NEW, FRESH))
    frozen = ("Body layer 1", "Body layer 2", "Policy head")
    assert all(rows[NONE][k] == "in the optimizer; .grad is None, so Adam skips it" for k in frozen)
    assert all(rows[ZEROED][k].startswith("in the optimizer; .grad is zeros, so Adam steps it by up to ") for k in frozen)
    assert all(rows[n][k] == "not in the optimizer" for n in (NEW, FRESH) for k in frozen)
    assert all(rows[n]["Value head"].startswith("in the optimizer; .grad is a real gradient") for n in rows)


def test_the_optimizer_stage_predicts_the_first_steps_largest_changes(tmp_path):
    recs, seen = traced_fit(tmp_path, ZEROED)
    for rec, it in zip(recs, seen):
        said = panel(stages(rec)["The optimizer"], "What the first step will do")
        for part, prefix in viz.PARTS.items():
            before, after = it["start"].state_dict(), it["first"].state_dict()
            moved = max(float((after[k] - before[k]).abs().max()) for k in before if k.startswith(prefix))
            assert float(said[part].rsplit(" ", 1)[1]) == pytest.approx(moved, rel=6e-3)   # shown to 3 figures


def test_adam_step_is_the_change_adam_makes():
    torch.manual_seed(0)
    w, b, spare = (torch.nn.Parameter(torch.randn(3, 2)), torch.nn.Parameter(torch.randn(3)),
                   torch.nn.Parameter(torch.randn(2)))
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=0.01)
    for _ in range(4):
        opt.zero_grad()
        ((w.sum(1) + b) ** 2).sum().backward()
        opt.step()
    opt.zero_grad(set_to_none=False)
    w.grad.zero_()                                                  # zeros: Adam still steps w
    b.grad = torch.randn(3)                                         # a real gradient
    predicted = [viz.adam_step(opt, w), viz.adam_step(opt, b)]
    before = [w.detach().clone(), b.detach().clone()]
    opt.step()
    assert torch.allclose(w.detach() - before[0], predicted[0], atol=1e-7)
    assert torch.allclose(b.detach() - before[1], predicted[1], atol=1e-7)
    assert predicted[0].abs().max() > 0
    assert viz.adam_step(opt, spare) is None                        # not in the optimizer
    w.grad = None
    assert viz.adam_step(opt, w) is None                            # no .grad: Adam skips it
    fresh = torch.optim.Adam([spare], lr=0.1)
    spare.grad = torch.ones(2)
    assert torch.allclose(viz.adam_step(fresh, spare), torch.full((2,), -0.1), atol=1e-6)   # first step: -lr * sign
    with pytest.raises(ValueError):
        viz.adam_step(torch.optim.SGD([spare], lr=0.1), spare)
    with pytest.raises(ValueError):
        viz.adam_step(torch.optim.Adam([spare], amsgrad=True), spare)


@pytest.mark.parametrize("name", list(rf.SETTINGS))
def test_after_the_steps_draws_what_moved(tmp_path, name):
    recs, seen = traced_fit(tmp_path, name)
    for rec, it in zip(recs, seen):
        st, start, end = stages(rec)["After 3 steps"], it["start"], it["end"]
        rows = Transitions(*[torch.cat(f) for f in zip(*it["episodes"])])
        r = followed(rec)
        heads = lambda n: torch.cat([n.policy_head.weight, n.value_head.weight]).detach()[:, :8]
        assert close(st["dw"][2], heads(end) - heads(start))
        assert close(st["dw"][0], (end.body[0].weight - start.body[0].weight).detach()[:8, :])
        with torch.no_grad():
            out = lambda n: torch.cat(n(rows.obs[r:r + 1]), dim=1)[0]
            assert close(st["out_before"], out(start)) and close(st["out_after"], out(end))
            kl = float(mean_kl(start.logits(rows.obs), end.logits(rows.obs)))
        change = panel(st, "Largest change")
        key = "How far the policy moved: mean KL(before \u2016 after)"
        assert num(panel(st, "All ")[key]) == pytest.approx(kl, rel=1e-3, abs=1e-8)
        for part, prefix in viz.PARTS.items():                          # the panel's changes are this batch's own
            b, e = start.state_dict(), end.state_dict()
            assert num(change[part]) == pytest.approx(
                max(float((e[k] - b[k]).abs().max()) for k in b if k.startswith(prefix)), rel=1e-4, abs=1e-9)
        assert ("moved anyway" in st["note"]) == (name == ZEROED)
        body_moved = any(v != 0.0 for row in st["dw"][0] for v in row)
        assert body_moved == (name == ZEROED)                           # only the reused optimizer with zeros
        assert (num(change["Body layer 1"]) > 0) == (name == ZEROED)
        assert all(v == 0.0 for row in st["dw"][2][:2] for v in row) == (name != ZEROED)
        assert num(change["Value head"]) > 0


def test_freeze_trace_names_the_four_settings():
    assert rf.TRACE == {"set-to-none": NONE, "zeroed": ZEROED, "new-optimizer": NEW, "fresh-head": FRESH}


def test_freeze_trace_runs_one_setting_and_keeps_its_results_out_of_results(tmp_path, monkeypatch):
    import nnviz.server
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rf, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(nnviz.server, "serve", lambda trace, *a, **k: "http://127.0.0.1:0/")
    monkeypatch.setattr("builtins.input", lambda *a: "")
    rf.main(["--seeds", "1", "--iterations", "2", "--batch", "1", "--fit-iterations", "2", "--trace", "zeroed"])
    trace = tmp_path / "runs" / "freeze_zeroed_seed0.jsonl"
    assert [r["step"] for r in records(trace)] == [0, 1]
    assert [s["name"] for s in records(trace)[0]["stages"]][-1] == "After 20 steps"   # the fit's own step count
    assert json.loads(trace.read_text().splitlines()[0])["title"].endswith(ZEROED)
    out = json.loads((tmp_path / "runs" / "freeze_run.json").read_text())
    assert list(out["runs"][0]["settings"]) == [ZEROED]
    assert not (tmp_path / "results").exists()
