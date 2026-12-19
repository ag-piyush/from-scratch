"""What nnviz shows for one DQN training step. train_online (M1) and train_replay (M2) call these
when given a tracer; the run scripts' --trace sets that up and opens the viewer.

    uv run python -m rl.dqn.run_online --seeds 1 --trace     # M1: Act, Env step, Target, Loss, Backprop, Update
    uv run python -m rl.dqn.run_replay --seeds 1 --trace     # M2: the same, plus Sample (the replayed transition)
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


def _learn(rec, q_net, s, a, r, s2, term, gamma, backprop_note, batch_loss=None):
    """Target, Loss and Backprop for one transition, given as 1-row tensors. Returns what
    after_update needs."""
    name = ACTIONS[int(a[0])].lower()
    y = td_target(q_net, r, s2, term, gamma)[0]
    q_next = rec.forward("Target", s2, note="The network scores the next state. Its best value, discounted, "
                                            "plus the reward is the label y for Q(s, a).",
                         output_names=["Q(s\u2032, left)", "Q(s\u2032, right)"])[0]
    rec.panel({"TD target": {"max Q(s\u2032, \u00b7)": q_next.max(), "Discount \u03b3": gamma,
                             "Bootstraps from s\u2032": "No (terminated)" if bool(term[0]) else "Yes",
                             "Label y = r + \u03b3 \u00b7 max": y}})

    with torch.no_grad():
        q_sa = q_taken(q_net, s, a)[0]
    delta = y - q_sa
    groups = {"This transition": {f"Q(s, {name})": q_sa, "Label y": y, "\u03b4 = y \u2212 Q": delta, "\u00bd \u03b4\u00b2": 0.5 * delta ** 2}}
    if batch_loss is not None:
        groups[f"Batch of {batch_loss[1]}"] = {"Mean \u00bd \u03b4\u00b2, minimised": batch_loss[0]}
    rec.info("Loss", note=f"How far Q(s, {name}) is from its label.", groups=groups)

    rec.backward("Backprop", lambda: dqn_loss(q_net, s, a, r, s2, term, gamma), note=backprop_note,
                 groups={"Gradient at the output": {f"\u2202L/\u2202Q(s, {name}) = Q \u2212 y": -delta}})
    return dict(s=s, s2=s2, a=a, r=r, term=term, y=y, q_sa=q_sa, gamma=gamma, name=name)


# ----------------------------------------------------------------------------------------- M1


def before_update(rec, q_net, obs, action, reward, next_obs, terminated, gamma, epsilon):
    """M1 (online, batch of one): Act, Env step, Target, Loss, Backprop, before optimizer.step()."""
    _act(rec, q_net, obs, action, epsilon)
    s = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    s2 = torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0)
    rec.info("Env step", note="CartPole applies the push and returns a reward and the next state.",
             groups={"Transition": {"Reward": reward, "Terminated": bool(terminated), "Next state s\u2032": s2[0]}})
    return _learn(rec, q_net, s, torch.tensor([action]), torch.tensor([reward], dtype=torch.float32), s2,
                  torch.tensor([terminated]), gamma,
                  "A batch of one, so this is exactly the gradient the optimizer gets.")


# ----------------------------------------------------------------------------------------- M2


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
                         batch, buffer, row=0):
    """M2 (replay): Act and Env step for the transition just seen, then Sample, Target, Loss and
    Backprop for one row of the minibatch the update actually trains on. Rows are drawn at random,
    so following row 0 is following a random replayed transition."""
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
        batch_loss = float(dqn_loss(q_net, bs, ba, br, bs2, bterm, gamma))
    return _learn(rec, q_net, s, a, r, s2, term, gamma,
                  f"This transition's gradient. The optimizer gets the mean over all {len(bs)}, "
                  "so this is one share of the push.", batch_loss=(batch_loss, len(bs)))


# ------------------------------------------------------------------------------------- both


def after_update(rec, q_net, ctx):
    """Update, after optimizer.step(); then writes the record."""
    y2 = td_target(q_net, ctx["r"], ctx["s2"], ctx["term"], ctx["gamma"])[0]
    with torch.no_grad():
        q2 = q_taken(q_net, ctx["s"], ctx["a"])[0]
    n = ctx["name"]
    rec.update("Update", ctx["s"], note=f"Adam moves every weight. Compare Q(s, {n}) and y before and after.",
               groups={"Label y": {"Before the step": ctx["y"], "After the step": y2},
                       f"Gap y \u2212 Q(s, {n})": {"Before the step": ctx["y"] - ctx["q_sa"], "After the step": y2 - q2}})
    rec.save()
