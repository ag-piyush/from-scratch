"""What nnviz shows for one update of actor-critic with one network (a shared body under a policy head
and a value head), and, further down, for the fitting in freezing part of that network (watch_fit).
run_shared's run() calls watch() when given a trace path, run_freeze's run() calls watch_fit(); --trace
sets either up and opens the viewer.

    uv run python -m rl.policy_gradient.run_shared --seeds 1 --trace one-step       # one combined step per batch
    uv run python -m rl.policy_gradient.run_shared --seeds 1 --trace critic-only    # then 19 on the critic's term alone
    uv run python -m rl.policy_gradient.run_shared --seeds 1 --trace twenty-steps   # 20 combined steps per batch
    uv run python -m nnviz runs/shared_critic-only_seed0.jsonl                      # reopen a finished trace later

nnviz draws the two heads as one output column, the policy head's two logits above the value head's
V(s), so one screen shows where each term of the loss sends its gradient. Each recorded update
follows one push of its batch, picked at random, through these stages:

    Batch                 the network on that push's observation: both logits and V(s) from one pass
    Grade                 its TD error and GAE grade, from the value head before any step
    Actor's term          the push's share of the actor's term alone: only the policy head's outputs
                          get a gradient, and the body hears it
    Critic's term         its share of c times the critic's term alone: only V(s) gets one
    Both terms            the sum, which is what the step trains on; the panel says how hard each
                          term pulls on the body's weights, for this push and for the whole batch
    Update                Adam's step on the combined loss (after all of them, with 20 combined steps)
    Critic-only step      with critic-only steps: the critic's term again, its target recomputed
    After the critic-only steps   what they changed: not one policy-head weight, yet the policy moved

train_shared hands each graded batch to on_batch before its first step, and the steps themselves are
listened to with an optimizer step post-hook, so the training loop is otherwise unchanged. Watching
changes nothing: every pass it runs is under torch.no_grad() or through torch.autograd.grad, and the
followed push is drawn with the watcher's own random generator, so .grad, the weights, the optimizer
and the training's draws are left alone.

The panel text is here: change what each stage shows in the `groups` below.
"""

import torch
import torch.nn.functional as F

from nnviz import Tracer
from rl.policy_gradient.actor_critic import Transitions, td_targets
from rl.policy_gradient.reinforce import pg_loss
from rl.policy_gradient.shared import mean_kl

ACTIONS = ["Left", "Right"]
TITLE = "One network for actor and critic · CartPole-v1"
KL_AFTER = (1, 2, 5, 10, 20)   # with several combined steps, the panel shows the KL after these ones


def make_tracer(net, path, every, title=TITLE):
    """A tracer for a TwoHeads: the body's two layers, then both heads in one output column."""
    return Tracer(net, path, every=every, title=title,
                  input_names=["Cart position", "Cart velocity", "Pole angle", "Pole velocity"],
                  output_names=["Left logit", "Right logit", "V(s)"],
                  layer_names=["Input", "Body 1", "Body 2", "Heads"],
                  heads={"Policy head": net.policy_head, "Value head": net.value_head})


def watch(net, optimizer, tracer, iterations, seed, gamma, lam, value_coef, steps, critic_steps):
    """Record one update in every tracer.every while train_shared trains the TwoHeads `net` with
    `optimizer`, with the same gamma, lam, value_coef, steps and critic_steps. Returns a handle: pass
    handle.on_batch as train_shared's on_batch, and call handle.remove() when training is done."""
    return _Watch(net, optimizer, tracer, iterations, seed, gamma, lam, value_coef, steps, critic_steps)


def where(lengths, r):
    """Row r of episodes laid end to end, with these lengths: (episode, step), the episode counted
    from 0 and the step from 1."""
    start = 0
    for ep, n in enumerate(lengths):
        if r < start + n:
            return ep, r - start + 1
        start += n
    raise IndexError(f"row {r} is past the last episode ({start} rows)")


def _body_grad(net, loss):
    """The gradient of loss on every weight and bias of the body, as one flat vector."""
    params = list(net.body.parameters())
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grads)])


def _pull(g_actor, g_critic):
    """Panel rows: how hard each term pulls on the body's weights, and whether they agree."""
    a, c = g_actor.norm(), g_critic.norm()
    rows = {"Actor\u2019s term, size of its gradient": a, "Critic\u2019s term, size of its gradient": c,
            "Both terms": (g_actor + g_critic).norm()}
    rows["Same direction? cos(actor\u2019s, critic\u2019s)"] = (
        float(g_actor @ g_critic / (a * c)) if a > 0 and c > 0 else "One term has no gradient")
    return rows


def _terms(net, rows, grades, gamma, c):
    """The two terms of combined_loss on the batch: the actor's, and c times the critic's (its target
    worked out from the network as it is)."""
    with torch.no_grad():
        targets = td_targets(net.values, rows, gamma)
        logits, values = net(rows.obs)
        return float(pg_loss(logits, rows.actions, grades)), float(c * torch.mean((values[:, 0] - targets) ** 2))


def _largest_change(before, net):
    """Panel rows: the largest change in any weight or bias of each part since `before` (a state_dict)."""
    now = net.state_dict()
    return {name: max(float((now[k] - before[k]).abs().max()) for k in now if k.startswith(prefix))
            for name, prefix in PARTS.items()}


class _Watch:
    def __init__(self, net, optimizer, tracer, iterations, seed, gamma, lam, value_coef, steps, critic_steps):
        self.net, self.tracer, self.iterations = net, tracer, iterations
        self.gamma, self.lam, self.c = gamma, lam, value_coef
        self.steps, self.critic_steps = steps, critic_steps
        self.generator = torch.Generator().manual_seed(seed)  # picks the followed push; the training's own are untouched
        self.rec, self.ctx, self.k = None, None, 0
        self.handles = [optimizer.register_step_post_hook(self._after_step)]

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    # ------------------------------------------------------------------ before the first step

    def on_batch(self, iteration, episodes, grades):
        """train_shared's on_batch: the batch is played and graded, and no step has been taken yet."""
        self.k = 0
        self.rec = None
        mean_return = sum(float(e.rewards.sum()) for e in episodes) / len(episodes)
        rec = self.tracer.begin(iteration, update=f"{iteration + 1} of {self.iterations}",
                                **{"mean return": round(mean_return, 1)})
        if rec is None:
            return
        net, gamma, c = self.net, self.gamma, self.c
        rows = Transitions(*[torch.cat(field) for field in zip(*episodes)])
        n = len(rows.actions)
        r = int(torch.randint(n, (1,), generator=self.generator))           # the push followed through the update
        lengths = [len(e.actions) for e in episodes]
        ep, step = where(lengths, r)
        length = lengths[ep]
        a, name = int(rows.actions[r]), ACTIONS[int(rows.actions[r])].lower()
        x0, a0 = rows.obs[r:r + 1], rows.actions[r:r + 1]
        grade = float(grades[r])

        with torch.no_grad():
            logits, values = net(rows.obs)                      # the policy that played the batch, and V(s)
            targets = td_targets(net.values, rows, gamma)       # y = r + gamma * V(s'), as the grades used
            next_value = 0.0 if bool(rows.terminated[r]) else float(net.values(rows.next_obs[r:r + 1])[0, 0])
            terms_before = _terms(net, rows, grades, gamma, c)
        p = logits[r].softmax(dim=0)
        v, y = float(values[r, 0]), float(targets[r])
        if step < length:
            ended = "No"
        elif bool(rows.terminated[r]):
            ended = "Yes: the pole fell or the cart left the track"
        else:
            ended = "Yes: cut off by the 500-step limit"

        rec.forward("Batch", rows.obs, row=r,
                    note=f"The network played {len(episodes)} episodes with its policy head, drawing every push from "
                         f"its probabilities, and trains on all {n} pushes. This one, picked at random, is followed "
                         f"through the rest of the update. One pass through the body feeds both heads: two logits "
                         f"for the policy and V(s) for the critic.",
                    groups={f"Push {r + 1} of {n}": {
                        "Episode": f"{ep + 1} of {len(episodes)} ({length} steps)",
                        "Step": f"{step} of {length}",
                        "Pushed": ACTIONS[a],
                        "p(left), p(right)": p,
                        "Episode ended here": ended}})

        rec.info("Grade",
                 note=f"The value head grades every push before the update takes a step. The TD error is one real "
                      f"reward plus the value of where the push led, minus the value of where it started. GAE adds "
                      f"up the TD errors from here to the end of the episode, each shrunk by \u03b3\u03bb per step. "
                      f"The grades stay fixed for every step of this update.",
                 groups={"This push": {
                             "V(s)": v,
                             "V(s\u2032)": next_value if not bool(rows.terminated[r]) else "0, the episode ended",
                             "Target y = r + \u03b3 V(s\u2032)": y,
                             "TD error \u03b4 = y \u2212 V(s)": y - v,
                             f"Grade, GAE with \u03bb = {self.lam:g}": grade},
                         f"All {n} pushes": {"Mean grade": grades.mean(),
                                             "Graded above 0": f"{float((grades > 0).float().mean()):.0%}"}})

        # the push's share of each term: the training averages them over all n pushes
        def actor_term():
            return grade * F.cross_entropy(net(x0)[0], a0)          # grade * -log pi(a | s)

        def critic_term():
            return c * (net(x0)[1][0, 0] - y) ** 2                  # y is a number: held constant

        def both_terms():
            lg, val = net(x0)
            return grade * F.cross_entropy(lg, a0) + c * (val[0, 0] - y) ** 2

        sign = "above" if grade > 0 else "below"
        more = "more" if grade > 0 else "less"
        d_logit = [grade * (float(p[k]) - (k == a)) for k in range(2)]
        if self.steps > 0:
            rec.backward("Actor\u2019s term", actor_term,
                         note=f"This push\u2019s share of the actor\u2019s term, grade \u00d7 \u2212log \u03c0({name} | s). "
                              f"The gradient reaches the policy head\u2019s outputs only; V(s) gets none. The grade is "
                              f"{sign} 0, so gradient descent makes {name} {more} likely here. The body hears the push.",
                         groups={"Gradient at the outputs": {
                             f"\u2202L/\u2202 {n.lower()} logit = " + (f"grade \u00d7 (p({n.lower()}) \u2212 1)" if k == a
                                                                   else f"grade \u00d7 p({n.lower()})"): d_logit[k]
                             for k, n in enumerate(ACTIONS)} | {"\u2202L/\u2202 V(s)": 0.0}})
            rec.backward("Critic\u2019s term", critic_term,
                         note=f"This push\u2019s share of the critic\u2019s term, c \u00d7 (V(s) \u2212 y)\u00b2 with c = {c:g} "
                              f"and the target y held constant. Only V(s) gets a gradient, and the body hears this one "
                              f"too.",
                         groups={"Gradient at the outputs": {
                             "\u2202L/\u2202 left logit": 0.0, "\u2202L/\u2202 right logit": 0.0,
                             "\u2202L/\u2202 V(s) = 2c (V(s) \u2212 y)": 2 * c * (v - y)}})

            one = net(x0)
            g_actor = _body_grad(net, grade * F.cross_entropy(one[0], a0))
            g_critic = _body_grad(net, c * (one[1][0, 0] - y) ** 2)
            every = net(rows.obs)
            b_actor = _body_grad(net, pg_loss(every[0], rows.actions, grades))
            b_critic = _body_grad(net, c * torch.mean((every[1][:, 0] - targets) ** 2))
            rec.backward("Both terms", both_terms,
                         note=f"The step trains on this sum, averaged over all {n} pushes. backward() adds up the two "
                              f"terms\u2019 gradients wherever they meet: each head gets only its own term\u2019s, and "
                              f"the body gets both. The panel says how hard each term pulls on the body\u2019s weights, "
                              f"and whether the two pull the same way (cos 1) or against each other (cos \u22121).",
                         groups={"The body\u2019s weights, this push": _pull(g_actor, g_critic),
                                 f"The body\u2019s weights, all {n} pushes": _pull(b_actor, b_critic)})

        self.ctx = dict(rows=rows, grades=grades, r=r, a=a, name=name, x0=x0, played=logits, grade=grade,
                        p=float(p[a]), v=v, terms_before=terms_before, kl=[], after_combined=logits,
                        before={k: t.detach().clone() for k, t in net.state_dict().items()})
        self.rec = rec
        if self.steps == 0:
            self._critic_backprop()
            if self.critic_steps == 0:
                self._finish()

    # ------------------------------------------------------------------ after each step

    def _after_step(self, optimizer, args, kwargs):
        if self.rec is None:
            return
        self.k += 1
        s, cs = self.steps, self.critic_steps
        if s > 1 and self.k <= s:
            with torch.no_grad():
                self.ctx["kl"].append(float(mean_kl(self.ctx["played"], self.net.logits(self.ctx["rows"].obs))))
        if self.k == s:
            self._combined_update()
            if cs:
                self._critic_backprop()
        if self.k == s + cs:
            if cs:
                self._critic_update()
            self._finish()

    def _finish(self):
        self.rec.save()
        self.rec, self.ctx = None, None

    def _combined_update(self):
        net, ctx, s = self.net, self.ctx, self.steps
        rows, r, a, name = ctx["rows"], ctx["r"], ctx["a"], ctx["name"]
        with torch.no_grad():
            logits, values = net(rows.obs)
            terms_after = _terms(net, rows, ctx["grades"], self.gamma, self.c)
        kl = float(mean_kl(ctx["played"], logits))
        groups = {"This push": {f"p({name}) before": ctx["p"], f"p({name}) after": logits[r].softmax(dim=0)[a],
                                "V(s) before": ctx["v"], "V(s) after": values[r, 0]},
                  f"All {len(rows.actions)} pushes": {
                      "Actor\u2019s term before": ctx["terms_before"][0], "Actor\u2019s term after": terms_after[0],
                      "c \u00d7 critic\u2019s term before": ctx["terms_before"][1],
                      "c \u00d7 critic\u2019s term after, targets recomputed": terms_after[1],
                      "How far the policy moved: mean KL(before \u2016 after)": kl}}
        if s == 1:
            name_ = "Update"
            note = (f"Adam moves every weight: the body and both heads. This push\u2019s grade is "
                    f"{'above' if ctx['grade'] > 0 else 'below'} 0: did the step make {name} "
                    f"{'more' if ctx['grade'] > 0 else 'less'} likely here? The KL says how far the step moved the "
                    f"policy over the whole batch.")
        else:
            name_ = f"After {s} combined steps"
            note = (f"{s} Adam steps on the same batch with the same grades. The grades say which way to move the "
                    f"policy, not how far, and each step keeps going from where the last one left it.")
            groups["How far the policy has moved from the one that played the batch"] = {
                f"Mean KL after step {k}": ctx["kl"][k - 1] for k in KL_AFTER if k <= s}
        self.rec.update(name_, ctx["x0"], note=note, groups=groups)
        ctx["after_combined"], ctx["p_mid"], ctx["v_mid"] = logits, float(logits[r].softmax(dim=0)[a]), float(values[r, 0])
        ctx["before"] = {k: t.detach().clone() for k, t in net.state_dict().items()}

    def _critic_backprop(self):
        net, ctx, c, cs = self.net, self.ctx, self.c, self.critic_steps
        rows, r, x0 = ctx["rows"], ctx["r"], ctx["x0"]
        with torch.no_grad():
            y = float(td_targets(net.values, rows, self.gamma)[r])   # recomputed from the network as it is now
            v = float(net.values(x0)[0, 0])
        if "v_mid" not in ctx:                                        # no combined step came first
            ctx["p_mid"], ctx["v_mid"] = ctx["p"], ctx["v"]
        rec = self.rec
        rec.backward("Critic-only step", lambda: c * (net(x0)[1][0, 0] - y) ** 2,
                     note=f"Now {cs} steps on c \u00d7 the critic\u2019s term alone: the split two separate networks "
                          f"used. The policy head gets no gradient, but the body it reads does.",
                     groups={"This push": {"V(s)": v, "Target y, recomputed": y},
                             "Gradient at the outputs": {
                                 "\u2202L/\u2202 left logit": 0.0, "\u2202L/\u2202 right logit": 0.0,
                                 "\u2202L/\u2202 V(s) = 2c (V(s) \u2212 y)": 2 * c * (v - y)}})

    def _critic_update(self):
        net, ctx, cs = self.net, self.ctx, self.critic_steps
        rows, r, a, name = ctx["rows"], ctx["r"], ctx["a"], ctx["name"]
        with torch.no_grad():
            logits, values = net(rows.obs)
        kl = float(mean_kl(ctx["after_combined"], logits))
        change = _largest_change(ctx["before"], net)
        if change["Policy head"] == 0:
            note = (f"Not one policy-head weight moved, yet the policy did: the policy head reads the body, and the "
                    f"body moved. On a shared body every critic-only step is also a policy update that no grade "
                    f"asked for.")
        else:
            note = (f"The policy head moved too, though no critic-only step gave it a gradient (the optimizer kept "
                    f"stepping it), and the body it reads moved as well.")
        self.rec.update(f"After {cs} critic-only steps", ctx["x0"], note=note,
                        groups={"Largest change in a weight or bias": change,
                                "This push": {f"p({name}) before": ctx["p_mid"],
                                              f"p({name}) after": logits[r].softmax(dim=0)[a],
                                              "V(s) before": ctx["v_mid"], "V(s) after": values[r, 0]},
                                f"All {len(rows.actions)} pushes": {
                                    "How far the policy moved: mean KL(before \u2016 after)": kl}})


# ---------------------------------------------------------------- freezing part of the network
#
# What nnviz shows while fit_value_head fits the value head of a TwoHeads whose body and policy head
# are frozen (run_freeze.py --trace; see freezing.md's Watching it). Each recorded batch follows one
# push, picked at random, through:
#
#     Batch                 the frozen network on that push's observation, as it plays the batch
#     Critic's term         the push's share of the critic's loss: autograd stops at the value head,
#                           so the frozen body and policy head get no gradient
#     The optimizer         before the first step, what the optimizer will do to each part: whether
#                           it holds it, whether its .grad is None or zeros, and the step Adam will
#                           take from what it remembers
#     After N steps         what the batch's steps changed: the value head, and, if the optimizer
#                           could reach them, the "frozen" body and policy head
#
# fit_value_head hands each played batch to on_batch before its first step; an optimizer step
# pre-hook and post-hook do the rest, so the fitting loop is otherwise unchanged.

FIT_TITLE = "Freezing part of a network · CartPole-v1"
PARTS = {"Body layer 1": "body.0.", "Body layer 2": "body.2.", "Policy head": "policy_head.",
         "Value head": "value_head."}


def watch_fit(net, optimizer, tracer, iterations, seed, gamma, steps):
    """Record one batch in every tracer.every while fit_value_head fits the TwoHeads `net`'s value head
    with `optimizer`, with the same gamma and steps. Returns a handle: pass handle.on_batch as
    fit_value_head's on_batch, and call handle.remove() when it's done."""
    return _FitWatch(net, optimizer, tracer, iterations, seed, gamma, steps)


def adam_step(optimizer, p):
    """The change the next optimizer.step() will make to parameter p, worked out from p.grad and
    Adam's memory of p: -lr * m_hat / (sqrt(v_hat) + eps) after Adam folds this .grad into m and v.
    None if the optimizer doesn't hold p or p.grad is None (Adam skips it then). Plain torch.optim.Adam
    only: raises ValueError for any other optimizer, or for amsgrad or maximize."""
    if type(optimizer) is not torch.optim.Adam:
        raise ValueError(f"adam_step works out torch.optim.Adam's steps only, not {type(optimizer).__name__}'s")
    group = next((g for g in optimizer.param_groups if any(q is p for q in g["params"])), None)
    if group is None or p.grad is None:
        return None
    if group["amsgrad"] or group["maximize"]:
        raise ValueError("adam_step doesn't cover amsgrad or maximize")
    (b1, b2), lr, eps, decay = group["betas"], float(group["lr"]), group["eps"], group["weight_decay"]
    with torch.no_grad():
        g = p.grad + decay * p if decay else p.grad
        state = optimizer.state.get(p, {})
        m = b1 * state.get("exp_avg", torch.zeros_like(p)) + (1 - b1) * g
        v = b2 * state.get("exp_avg_sq", torch.zeros_like(p)) + (1 - b2) * g * g
        t = float(state.get("step", 0)) + 1
        return -lr * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps)


def _what_the_optimizer_does(net, optimizer):
    """Panel rows, one per part: does the optimizer hold it, what's in its .grad, and how far Adam will
    step it. Also says whether any frozen part will move, and whether any frozen part is held."""
    rows, frozen_moves, frozen_held = {}, False, False
    for name, prefix in PARTS.items():
        params = [p for k, p in net.named_parameters() if k.startswith(prefix)]
        frozen = not any(p.requires_grad for p in params)
        held = [p for p in params if any(p is q for g in optimizer.param_groups for q in g["params"])]
        if not held:
            rows[name] = "not in the optimizer"
            continue
        frozen_held |= frozen
        if all(p.grad is None for p in held):
            rows[name] = "in the optimizer; .grad is None, so Adam skips it"
            continue
        grads = "zeros" if all(p.grad is None or not p.grad.any() for p in held) else "a real gradient"
        try:
            steps = [adam_step(optimizer, p) for p in held]
            size = max(float(s.abs().max()) for s in steps if s is not None)
            rows[name] = f"in the optimizer; .grad is {grads}, so Adam steps it by up to {size:.3g}"
            frozen_moves |= frozen and size > 0
        except ValueError:
            rows[name] = f"in the optimizer; .grad is {grads}"
            frozen_moves |= frozen and grads == "zeros"
    return rows, frozen_moves, frozen_held


class _FitWatch:
    def __init__(self, net, optimizer, tracer, iterations, seed, gamma, steps):
        self.net, self.optimizer, self.tracer = net, optimizer, tracer
        self.iterations, self.gamma, self.steps = iterations, gamma, steps
        self.generator = torch.Generator().manual_seed(seed)  # picks the followed push; the fit's own draws are untouched
        self.rec, self.ctx, self.k = None, None, 0
        self.handles = [optimizer.register_step_pre_hook(self._before_step),
                        optimizer.register_step_post_hook(self._after_step)]

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def on_batch(self, iteration, episodes):
        """fit_value_head's on_batch: the batch is played, and no step has been taken on it yet."""
        self.k, self.rec = 0, None
        mean_return = sum(float(e.rewards.sum()) for e in episodes) / len(episodes)
        rec = self.tracer.begin(iteration, batch=f"{iteration + 1} of {self.iterations}",
                                **{"mean return": round(mean_return, 1)})
        if rec is None:
            return
        net = self.net
        rows = Transitions(*[torch.cat(field) for field in zip(*episodes)])
        n = len(rows.actions)
        r = int(torch.randint(n, (1,), generator=self.generator))
        lengths = [len(e.actions) for e in episodes]
        ep, step = where(lengths, r)
        a, x0 = int(rows.actions[r]), rows.obs[r:r + 1]
        with torch.no_grad():
            logits, values = net(rows.obs)
            y = float(td_targets(net.values, rows, self.gamma)[r])
        p, v = logits[r].softmax(dim=0), float(values[r, 0])

        rec.forward("Batch", rows.obs, row=r,
                    note=f"The policy head played {len(episodes)} episodes with the body frozen, drawing every push "
                         f"from its probabilities, and the value head is fitted on all {n} pushes, {self.steps} steps "
                         f"on the batch. This push, picked at random, is followed through them. The player is the "
                         f"network as the last batch left it: if the frozen weights drifted, so did the player.",
                    groups={f"Push {r + 1} of {n}": {
                        "Episode": f"{ep + 1} of {len(episodes)} ({lengths[ep]} steps)",
                        "Step": f"{step} of {lengths[ep]}",
                        "Pushed": ACTIONS[a],
                        "p(left), p(right)": p}})
        rec.backward("Critic\u2019s term", lambda: (net(x0)[1][0, 0] - y) ** 2,
                     note="This push\u2019s share of the critic\u2019s loss, (V(s) \u2212 y)\u00b2 with the target y held "
                          "constant. Only the value head still needs a gradient, so autograd stops there: the "
                          "frozen body and policy head get none, not even a zero one. Their .grad is whatever "
                          "zero_grad left.",
                     groups={"This push": {"V(s)": v, "Target y = r + \u03b3 V(s\u2032)": y},
                             "Gradient at the outputs": {
                                 "\u2202L/\u2202 left logit": 0.0, "\u2202L/\u2202 right logit": 0.0,
                                 "\u2202L/\u2202 V(s) = 2 (V(s) \u2212 y)": 2 * (v - y)}})
        self.ctx = dict(rows=rows, r=r, a=a, x0=x0, played=logits, p=float(p[a]), v=v,
                        before={k: t.detach().clone() for k, t in net.state_dict().items()})
        self.rec = rec
        if self.steps == 0:
            self._finish()

    def _before_step(self, optimizer, args, kwargs):
        if self.rec is None or self.k > 0:
            return
        rows, frozen_moves, frozen_held = _what_the_optimizer_does(self.net, optimizer)
        if frozen_moves:
            note = ("requires_grad_(False) told autograd to leave the body and the policy head alone, and told the "
                    "optimizer nothing. It still holds them, and their .grad is a tensor of zeros rather than None, "
                    "so Adam steps them anyway on what it remembers: lr \u00d7 m\u0302 / (\u221av\u0302 + \u03b5), with m "
                    "and v only fading by \u03b2\u2081 and \u03b2\u2082 each step.")
        elif frozen_held:
            note = ("The optimizer still holds the frozen body and policy head, with its memory of them, but their "
                    ".grad is None, and Adam skips a weight with no .grad. That's all that keeps them still.")
        else:
            note = ("This optimizer holds only the value head, built from trainable(net): the frozen weights aren't "
                    "its business at all, whatever their .grad says.")
        self.rec.info("The optimizer", note=note, groups={"What the first step will do to each part": rows})

    def _after_step(self, optimizer, args, kwargs):
        if self.rec is None:
            return
        self.k += 1
        if self.k == self.steps:
            self._update()
            self._finish()

    def _finish(self):
        self.rec.save()
        self.rec, self.ctx = None, None

    def _update(self):
        net, ctx = self.net, self.ctx
        rows, r, a = ctx["rows"], ctx["r"], ctx["a"]
        name = ACTIONS[a].lower()
        with torch.no_grad():
            logits, values = net(rows.obs)
        kl = float(mean_kl(ctx["played"], logits))
        change = _largest_change(ctx["before"], net)
        moved = change["Body layer 1"] > 0 or change["Body layer 2"] > 0 or change["Policy head"] > 0
        if moved:
            body = max(change["Body layer 1"], change["Body layer 2"])
            note = (f"Frozen, and moved anyway: the largest change in a body weight is {body:.3g}. The policy head "
                    f"reads the body, so the policy moved too, by a KL of {kl:.3g} on this batch, with not one "
                    f"gradient behind it.")
        else:
            note = ("Only the value head moved. The body and the policy head are exactly where training left them, "
                    "so the policy plays as it did.")
        self.rec.update(f"After {self.steps} steps", ctx["x0"], note=note,
                        groups={"Largest change in a weight or bias": change,
                                "This push": {f"p({name}) before": ctx["p"], f"p({name}) after": logits[r].softmax(dim=0)[a],
                                              "V(s) before": ctx["v"], "V(s) after": values[r, 0]},
                                f"All {len(rows.actions)} pushes": {
                                    "How far the policy moved: mean KL(before \u2016 after)": kl}})
