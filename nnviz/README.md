# nnviz

**What it is:** a viewer for one training step of a small network. Every N steps it records the stages you name (a forward pass, one sample's backward pass, the weight update, plus any numbers you want beside them) and draws them on one screen you can step through. A tool for the drills, not a drill: it wasn't written from a blank file here, so it stays out of the component index. Works with MLPs (any model built from `nn.Linear` layers in a row, such as `rl/dqn/q_net.py`).

![nnviz stepping through one training step of online DQN on CartPole: Act, Env step, Target, Loss, Backprop, Update](docs/viewer.gif)

*One recorded step of online DQN on CartPole (seed 0, env step 20,000), stage by stage. Blue: activations. Orange: gradients. Dashed: ReLU units that are off.*

**Checked against:** plain PyTorch doing the same thing by hand. Activations against a manual forward pass, per-sample gradients (at every unit and on every weight) against a separate `loss.backward()` with `retain_grad()`, ΔW against the weights before and after `optimizer.step()`. Also checked: forward passes under `torch.no_grad()` inside the loss (such as a TD target) are ignored, and `.grad` is never touched.

```bash
uv run pytest nnviz
```

**Try it:**

```bash
uv run python -m nnviz.demo                     # a small MLP regression, writes runs/nnviz_demo.jsonl
uv run python -m nnviz runs/nnviz_demo.jsonl    # opens the viewer at http://127.0.0.1:8766 (next free port if busy)
```

## Using it in a training loop

```python
from nnviz import Tracer

tracer = Tracer(model, "runs/my_run.jsonl", every=500,
                input_names=[...], output_names=[...], layer_names=[...])

for step in range(n_steps):
    rec = tracer.begin(episode=ep)                        # a Record every 500 calls, otherwise None
    if rec:
        rec.forward("Forward", x, row=i, note="...", groups={"Panel title": {"Row": value}})
        rec.info("Loss", note="...", groups={...})        # numbers only, no network work
        rec.backward("Backprop", lambda: loss_for_one_sample(i), groups={...})
    ...                                                   # your normal loss.backward() and optimizer.step()
    if rec:
        rec.update("Update", x[i], groups={...})          # after optimizer.step()
        rec.save()
```

- `begin()` counts its calls as the step number; pass `begin(step)` to use your own counter. Keyword arguments show up in the toolbar after the step.
- Stages appear in the toolbar in the order you add them. Name them however you like.
- `rec.panel({...})` adds panel rows to the stage just recorded, for numbers you only have after it ran (`forward` returns the model's output). `forward(..., output_names=[...])` relabels the outputs for one stage, such as Q(s′, ·) for a next state.
- To watch a run live from inside your script: `from nnviz.server import serve; serve("runs/my_run.jsonl")` starts the viewer in a background thread (DQN's `--trace` does this).
- `groups` fills the panel on the right: `{"Group title": {"Row label": value}}`. Values can be numbers, tensors, bools or text.
- `backward` takes a function that computes the loss for **one** sample and runs the model inside it. The tracer gets that sample's gradients with `torch.autograd.grad`, so your training step isn't affected.
- `update` must come after `optimizer.step()`. With an input, it also shows the output on that input before and after the step.
- The viewer re-reads the file every 3 seconds, so you can leave it open while training runs.

**Limits:** MLPs only for now. Hidden layers show their first 8 units (change it with `units=`). The trace stores only the drawn units, plus per-layer norms computed on the full matrices.

**Gotcha:** the gradient training uses is the batch mean, but the screen follows one sample. Reading `.grad` after `loss.backward()` would show the batch's gradient on that sample's activations, a mix of two things. So `backward()` runs its own pass for the one sample.
