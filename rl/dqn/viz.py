"""What nnviz shows for one step of naive online DQN (M1). train_online calls these when it's given
a tracer; run_online.py --trace sets that up and opens the viewer.

    uv run python -m rl.dqn.run_online --seeds 1 --episodes 100 --trace
    uv run python -m nnviz runs/dqn_online_seed0.jsonl      # reopen a finished trace later

Each recorded step has six stages: Act, Env step, Target, Loss, Backprop, Update. The panel text is
here: change what each stage shows in the `groups` below.
"""

import torch

from nnviz import Tracer
from rl.dqn.dqn import dqn_loss, q_taken, td_target

ACTIONS = ["Left", "Right"]


def make_tracer(q_net, path, every=500):
    return Tracer(q_net, path, every=every, title="Online DQN · CartPole-v1",
                  input_names=["Cart position", "Cart velocity", "Pole angle", "Pole velocity"],
                  output_names=["Q(s, left)", "Q(s, right)"],
                  layer_names=["Input", "Hidden 1", "Hidden 2", "Q-values"])


def before_update(rec, q_net, obs, action, reward, next_obs, terminated, gamma, epsilon):
    """Act, Env step, Target, Loss and Backprop, before optimizer.step(). Takes the raw values from
    train_online's loop and builds the same batch-of-one tensors it does. Returns what
    after_update needs."""
    s = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    s2 = torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0)
    a = torch.tensor([action])
    r = torch.tensor([reward], dtype=torch.float32)
    term = torch.tensor([terminated])
    name = ACTIONS[action]

    q = rec.forward("Act", s, note="The network scores both actions for the current state; \u03b5-greedy picks one.")[0]
    greedy = int(q.argmax())
    rec.panel({"Choice": {"\u03b5": epsilon, "Greedy action": ACTIONS[greedy],
                          "Action taken": name + ("" if action == greedy else " (random)")}})

    rec.info("Env step", note="CartPole applies the push and returns a reward and the next state.",
             groups={"Transition": {"Reward": reward, "Terminated": bool(terminated), "Next state s\u2032": s2[0]}})

    y = td_target(q_net, r, s2, term, gamma)[0]
    q_next = rec.forward("Target", s2, note="The network scores the next state. Its best value, discounted, "
                                            "plus the reward is the label y for Q(s, a).",
                         output_names=["Q(s\u2032, left)", "Q(s\u2032, right)"])[0]
    rec.panel({"TD target": {"max Q(s\u2032, \u00b7)": q_next.max(), "Discount \u03b3": gamma,
                             "Bootstraps from s\u2032": "No (terminated)" if terminated else "Yes",
                             "Label y = r + \u03b3 \u00b7 max": y}})

    with torch.no_grad():
        q_sa = q_taken(q_net, s, a)[0]
    delta = y - q_sa
    rec.info("Loss", note=f"How far Q(s, {name.lower()}) is from its label.",
             groups={"Loss": {f"Q(s, {name.lower()})": q_sa, "Label y": y, "\u03b4 = y \u2212 Q": delta, "\u00bd \u03b4\u00b2": 0.5 * delta ** 2}})

    rec.backward("Backprop", lambda: dqn_loss(q_net, s, a, r, s2, term, gamma),
                 note="A batch of one, so this is exactly the gradient the optimizer gets.",
                 groups={"Gradient at the output": {f"\u2202L/\u2202Q(s, {name.lower()}) = Q \u2212 y": -delta}})

    return dict(s=s, s2=s2, a=a, r=r, term=term, y=y, q_sa=q_sa, gamma=gamma, name=name)


def after_update(rec, q_net, ctx):
    """Update, after optimizer.step(); then writes the record."""
    y2 = td_target(q_net, ctx["r"], ctx["s2"], ctx["term"], ctx["gamma"])[0]
    with torch.no_grad():
        q2 = q_taken(q_net, ctx["s"], ctx["a"])[0]
    n = ctx["name"].lower()
    rec.update("Update", ctx["s"], note=f"Adam moves every weight. Compare Q(s, {n}) and y before and after.",
               groups={"Label y": {"Before the step": ctx["y"], "After the step": y2},
                       f"Gap y \u2212 Q(s, {n})": {"Before the step": ctx["y"] - ctx["q_sa"], "After the step": y2 - q2}})
    rec.save()
