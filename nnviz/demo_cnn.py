"""A trace of a small CNN, to see feature maps in the viewer: it learns whether a noisy 16 x 16
image holds a vertical bar or a horizontal one.

    uv run python -m nnviz.demo_cnn                      # writes runs/nnviz_demo_cnn.jsonl
    uv run python -m nnviz runs/nnviz_demo_cnn.jsonl     # opens the viewer
"""

import torch
import torch.nn.functional as F
from torch import nn

from nnviz import Tracer

SIDE, BAR = 16, 6


def bars(n, gen):
    """n noisy images with one bar each, and their labels: 0 for a vertical bar, 1 for a horizontal one."""
    y = torch.randint(0, 2, (n,), generator=gen)
    x = 0.2 * torch.randn(n, 1, SIDE, SIDE, generator=gen)
    for i in range(n):
        line, start = torch.randint(0, SIDE, (1,), generator=gen).item(), \
                      torch.randint(0, SIDE - BAR + 1, (1,), generator=gen).item()
        if y[i] == 0:
            x[i, 0, start:start + BAR, line] += 1.0
        else:
            x[i, 0, line, start:start + BAR] += 1.0
    return x, y


def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 16 x 16 -> 4 maps of 8 x 8
        nn.Conv2d(4, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # -> 8 maps of 4 x 4
        nn.Flatten(), nn.Linear(8 * 4 * 4, 16), nn.ReLU(), nn.Linear(16, 2))


def main(steps=600, every=60, batch=64, path="runs/nnviz_demo_cnn.jsonl"):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    tr = Tracer(model, path, every=every, title="Demo: CNN, vertical or horizontal bar",
                input_names=["Image"], output_names=["Vertical", "Horizontal"],
                layer_names=["Input", "Conv 1", "Conv 2", "Dense", "Logits"])

    for step in range(steps + 1):
        x, y = bars(batch, gen)
        rec = tr.begin(step)                   # None except every `every` steps

        logits = model(x)
        loss = F.cross_entropy(logits, y)

        if rec:
            i = 0                                  # the image to follow through the step
            p = logits[i].softmax(-1)
            label = ["Vertical", "Horizontal"][y[i]]
            rec.forward("Forward", x, row=i,
                        note="One image goes through two conv layers, each followed by ReLU and 2 \u00d7 2 max pooling.",
                        groups={"This image": {"Bar": label}})
            rec.info("Loss", note="Cross-entropy: how little probability the network gave the right answer.",
                     groups={"This image": {"Bar": label, "p(vertical)": p[0], "p(horizontal)": p[1],
                                            "\u2212log p(right answer)": -p[y[i]].log()},
                             f"Batch of {batch}": {"Mean loss": loss,
                                                   "Right": f"{(logits.argmax(-1) == y).sum().item()} of {batch}"}})
            rec.backward("Backprop", lambda: F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]),
                         note="This image's loss flows back through the dense layers, then through the pooling "
                              "to the conv maps and kernels.",
                         groups={"Gradient at the logits": {"p \u2212 one-hot": p - F.one_hot(y[i], 2)}})

        opt.zero_grad()
        loss.backward()
        opt.step()

        if rec:
            rec.update("Update", x[i], note="Adam moves every weight a little, using the whole batch's gradient.",
                       groups={"Optimizer": {"Adam, learning rate": 3e-3, "Batch size": batch}})
            rec.save()
    tr.close()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
