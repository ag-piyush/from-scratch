"""What nnviz shows for one DQN training step. train_online, train_replay and train_target call
these when given a tracer; the run scripts' --trace sets that up and opens the viewer.

    uv run python -m rl.dqn.run_online --seeds 1 --trace     # online: Act, Env step, Target, Loss, Backprop, Update
    uv run python -m rl.dqn.run_replay --seeds 1 --trace     # replay: the same, plus Sample (the replayed transition)
    uv run python -m rl.dqn.run_target --seeds 1 --trace     # target network: as replay, with Target drawn through the copy
    uv run python -m nnviz runs/dqn_replay_seed0.jsonl       # reopen a finished trace later

The panel text is here: change what each stage shows in the `groups` below.
"""

import numpy as np
import torch

from nnviz import Tracer
from rl.dqn.dqn import dqn_loss, q_taken, td_target

ACTIONS = ["Left", "Right"]


def make_tracer(q_net, path, every=500, title="Online DQN · CartPole-v1"):
    return Tracer(q_net, path, every=every, title=title,
                  input_names=["Cart position", "Cart velocity", "Pole angle", "Pole velocity"],
                  output_names=["Q(s, left)", "Q(s, right)"],
                  layer_names=["Input", "Hidden 1", "Hidden 2", "Q-values"])


# ---------------------------------------------------------------------------------- shared stages


def _act(rec, q_net, obs, action, epsilon):
    s = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    q = rec.forward("Act", s, note="The network scores both actions for the current state; \u03b5-greedy picks one.")[0]
    greedy = int(q.argmax())
    rec.panel({"Choice": {"\u03b5": epsilon, "Greedy action": ACTIONS[greedy],
                          "Action taken": ACTIONS[action] + ("" if action == greedy else " (random)")}})


def _drift(q_net, target_net):
    """||theta - theta_target|| / ||theta|| over all weights and biases: how far the online network
    has moved since the copy was taken."""
    with torch.no_grad():
        gap = sum(((p - q) ** 2).sum() for p, q in zip(q_net.parameters(), target_net.parameters()))
        size = sum((p ** 2).sum() for p in q_net.parameters())
    return float(gap.sqrt() / (size.sqrt() + 1e-12))


def _learn(rec, q_net, s, a, r, s2, term, gamma, backprop_note, batch_loss=None, target=None):
    """Target, Loss and Backprop for one transition, given as 1-row tensors. target: the
    TargetNetwork the label comes from, or None to take it from q_net. Returns what after_update
    needs."""
    name = ACTIONS[int(a[0])].lower()
    target_net = target.net if target is not None else None
    y = td_target(q_net if target_net is None else target_net, r, s2, term, gamma)[0]
    boots = "No (terminated)" if bool(term[0]) else "Yes"
    if target is None:
        q_next = rec.forward("Target", s2, note="The network scores the next state. Its best value, discounted, "
                                                "plus the reward is the label y for Q(s, a).",
                             output_names=["Q(s\u2032, left)", "Q(s\u2032, right)"])[0]
        rec.panel({"TD target": {"max Q(s\u2032, \u00b7)": q_next.max(), "Discount \u03b3": gamma,
                                 "Bootstraps from s\u2032": boots, "Label y = r + \u03b3 \u00b7 max": y}})
    else:
        q_next = rec.forward("Target", s2, model=target_net,
                             note="The target network, a frozen copy of the Q-network, scores the next state. "
                                  "Its best value, discounted, plus the reward is the label y for Q(s, a).",
                             output_names=["Q\u207b(s\u2032, left)", "Q\u207b(s\u2032, right)"])[0]
        with torch.no_grad():
            q_online = q_net(s2)[0]
        rec.panel({"TD target": {"max Q\u207b(s\u2032, \u00b7)": q_next.max(), "Discount \u03b3": gamma,
                                 "Bootstraps from s\u2032": boots, "Label y = r + \u03b3 \u00b7 max": y},
                   "Target network": {"Updates since refresh": f"{target.updates % target.every:,} of {target.every:,}",
                                      "Online net\u2019s max Q(s\u2032, \u00b7)": q_online.max(),
                                      "Weight gap \u2016\u03b8 \u2212 \u03b8\u207b\u2016 / \u2016\u03b8\u2016": _drift(q_net, target_net)}})

    with torch.no_grad():
        q_sa = q_taken(q_net, s, a)[0]
    delta = y - q_sa
    groups = {"This transition": {f"Q(s, {name})": q_sa, "Label y": y, "\u03b4 = y \u2212 Q": delta, "\u00bd \u03b4\u00b2": 0.5 * delta ** 2}}
    if batch_loss is not None:
        groups[f"Batch of {batch_loss[1]}"] = {"Mean \u00bd \u03b4\u00b2, minimised": batch_loss[0]}
    rec.info("Loss", note=f"How far Q(s, {name}) is from its label.", groups=groups)

    rec.backward("Backprop", lambda: dqn_loss(q_net, s, a, r, s2, term, gamma, target_net=target_net),
                 note=backprop_note,
                 groups={"Gradient at the output": {f"\u2202L/\u2202Q(s, {name}) = Q \u2212 y": -delta}})
    return dict(s=s, s2=s2, a=a, r=r, term=term, y=y, q_sa=q_sa, gamma=gamma, name=name, target=target)


# ---------------------------------------------------------------------------- online, batch of one


def before_update(rec, q_net, obs, action, reward, next_obs, terminated, gamma, epsilon):
    """Online, batch of one: Act, Env step, Target, Loss, Backprop, before optimizer.step()."""
    _act(rec, q_net, obs, action, epsilon)
    s = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    s2 = torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0)
    rec.info("Env step", note="CartPole applies the push and returns a reward and the next state.",
             groups={"Transition": {"Reward": reward, "Terminated": bool(terminated), "Next state s\u2032": s2[0]}})
    return _learn(rec, q_net, s, torch.tensor([action]), torch.tensor([reward], dtype=torch.float32), s2,
                  torch.tensor([terminated]), gamma,
                  "A batch of one, so this is exactly the gradient the optimizer gets.")


# -------------------------------------------------------------------------------- replay buffer


def _age(buffer, s, a, s2):
    """How many env steps ago the buffer stored this transition (0 = the one just added), found by
    matching its row, so buffer.sample() and its rng are left alone. None if not found."""
    n = len(buffer)
    hit = (np.all(buffer.obs[:n] == s, axis=1) & (buffer.actions[:n] == a)
           & np.all(buffer.next_obs[:n] == s2, axis=1))
    idx = np.flatnonzero(hit)
    if idx.size == 0:
        return None
    return int(min((buffer.ptr - 1 - i) % buffer.capacity for i in idx))


def before_update_replay(rec, q_net, obs, action, reward, next_obs, terminated, gamma, epsilon,
                         batch, buffer, row=0, target=None):
    """Replay: Act and Env step for the transition just seen, then Sample, Target, Loss and
    Backprop for one row of the minibatch the update actually trains on. Rows are drawn at random,
    so following row 0 is following a random replayed transition. With target (a TargetNetwork),
    the label comes from its frozen copy, as in train_target."""
    _act(rec, q_net, obs, action, epsilon)
    rec.info("Env step", note="CartPole applies the push. The transition goes into the replay buffer; "
                              "this step's update won't train on it directly.",
             groups={"Transition": {"Reward": reward, "Terminated": bool(terminated),
                                    "Next state s\u2032": torch.as_tensor(next_obs)},
                     "Replay buffer": {"Stored": f"{len(buffer):,} of {buffer.capacity:,}"}})

    bs, ba, br, bs2, bterm = batch
    i = row
    s, a, r, s2, term = bs[i:i + 1], ba[i:i + 1], br[i:i + 1], bs2[i:i + 1], bterm[i:i + 1]
    age = _age(buffer, bs[i].numpy(), int(ba[i]), bs2[i].numpy())
    rec.forward("Sample", s, note=f"The update trains on {len(bs)} transitions drawn at random from the buffer. "
                                  "This one is followed through the rest of the step.")
    rec.panel({f"Transition {i + 1} of {len(bs)}": {
        "Stored": "just now" if age == 0 else ("unknown" if age is None else f"{age:,} steps ago"),
        "Action": ACTIONS[int(ba[i])], "Reward": float(br[i]), "Terminated": bool(bterm[i])}})

    with torch.no_grad():
        batch_loss = float(dqn_loss(q_net, bs, ba, br, bs2, bterm, gamma,
                                    target_net=target.net if target is not None else None))
    return _learn(rec, q_net, s, a, r, s2, term, gamma,
                  f"This transition's gradient. The optimizer gets the mean over all {len(bs)}, "
                  "so this is one share of the push.", batch_loss=(batch_loss, len(bs)), target=target)


# ------------------------------------------------------------------------------------- both


def after_update(rec, q_net, ctx):
    """Update, after optimizer.step() (and, with a target network, after target.step()); then
    writes the record."""
    target = ctx["target"]
    label_net = q_net if target is None else target.net
    y2 = td_target(label_net, ctx["r"], ctx["s2"], ctx["term"], ctx["gamma"])[0]
    with torch.no_grad():
        q2 = q_taken(q_net, ctx["s"], ctx["a"])[0]
    n = ctx["name"]
    groups = {"Label y": {"Before the step": ctx["y"], "After the step": y2},
              f"Gap y \u2212 Q(s, {n})": {"Before the step": ctx["y"] - ctx["q_sa"], "After the step": y2 - q2}}
    if target is None:
        note = f"Adam moves every weight. Compare Q(s, {n}) and y before and after."
    else:
        refreshed = target.updates % target.every == 0
        note = ("Adam moves every weight of the online network, then the target network is refreshed "
                "with a copy of it, so this time the label y moves too." if refreshed else
                f"Adam moves every weight of the online network. The target network isn't touched, "
                f"so the label y stays where it was; compare Q(s, {n}) with it before and after.")
        groups["Target network"] = {"Refreshed after this step": refreshed,
                                    "Weight gap \u2016\u03b8 \u2212 \u03b8\u207b\u2016 / \u2016\u03b8\u2016": _drift(q_net, target.net)}
    rec.update("Update", ctx["s"], note=note, groups=groups)
    rec.save()
