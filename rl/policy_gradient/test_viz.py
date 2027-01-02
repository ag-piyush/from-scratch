"""Tests for the nnviz hookup of actor-critic with one network (viz.py): tracing must not change
training, and each recorded update must hold the right stages with the right numbers, for a push the
update really trained on.

Covers rl/policy_gradient/viz.py, run_shared.run()'s trace arguments and run_shared's --trace.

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
