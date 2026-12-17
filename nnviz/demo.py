"""A trace to try the viewer on before the DQN run exists: a small MLP learning a made-up function.
Nothing DQN-specific happens here.

    uv run python -m nnviz.demo                      # writes runs/nnviz_demo.jsonl
    uv run python -m nnviz runs/nnviz_demo.jsonl     # opens the viewer
"""

import torch
from torch import nn

from nnviz import Tracer


def target(x):
    return (torch.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] - 0.5 * x[:, 3] ** 2).unsqueeze(1)


def main(steps=3000, every=300, path="runs/nnviz_demo.jsonl"):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    tr = Tracer(model, path, every=every, title="Demo: MLP regression",
                input_names=["x\u2081", "x\u2082", "x\u2083", "x\u2084"], output_names=["\u0177"],
                layer_names=["Input", "Hidden 1", "Hidden 2", "Output"])

    for step in range(steps + 1):
        x = torch.randn(64, 4)
        y = target(x)
        rec = tr.begin(step, step=step)        # None except every `every` steps

        pred = model(x)
        loss = 0.5 * ((pred - y) ** 2).mean()

        if rec:
            i = 0                                  # the sample to follow through the step
            rec.forward("Forward", x, row=i, note="One input goes through the network.",
                        groups={"Sample": {"x": x[i], "Target y": y[i]}})
            rec.info("Loss", note="How far this prediction is from its target.",
                     groups={"This sample": {"\u0177": pred[i], "y": y[i], "\u00bd(\u0177 \u2212 y)\u00b2": 0.5 * (pred[i] - y[i]) ** 2},
                             "Batch of 64": {"Mean loss": loss}})
            rec.backward("Backprop", lambda: 0.5 * ((model(x[i:i + 1]) - y[i:i + 1]) ** 2).sum(),
                         note="This sample's loss flows back to every weight.",
                         groups={"Gradient at the output": {"\u2202L/\u2202\u0177 = \u0177 \u2212 y": pred[i] - y[i]}})

        opt.zero_grad()
        loss.backward()
        opt.step()

        if rec:
            rec.update("Update", x[i], note="Adam moves every weight a little, using the whole batch's gradient.",
                       groups={"Optimizer": {"Adam, learning rate": 1e-2, "Batch size": 64}})
            rec.save()
    tr.close()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
