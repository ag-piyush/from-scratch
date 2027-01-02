# nnviz

When a network trains, one step is a lot happening at once: numbers flow forward through the layers, a gradient flows back, and every weight moves a little. Printing tensors doesn't show how those fit together. nnviz is a viewer for exactly one training step of a small network, drawn on one screen you can step through stage by stage.

Every N steps it records the stages you name (a forward pass, one sample's backward pass, the weight update, plus any numbers you want beside them). It was built for this repo rather than rebuilt from a blank file. DQN on CartPole uses it to show a single update from the action taken to the weight change, and [behaviour cloning](../rl/behaviour_cloning/README.md#watching-it) uses it to show a classification update, where both outputs get a gradient, and how two drivers' labels pull a [policy head](../rl/behaviour_cloning/multimodality.md#watching-it) in opposite directions. [One network for actor and critic](../rl/policy_gradient/shared-body.md#watching-it) uses it to show where each term of a two-term loss sends its gradient, through a shared body into a policy head and a value head, and [freezing part of a network](../rl/policy_gradient/freezing.md#watching-it) to show an optimizer moving weights that autograd froze. It also draws small CNNs, with each conv layer's output as [feature maps](#feature-maps), and networks that end in several [heads](#heads).

![nnviz stepping through one training step of online DQN on CartPole: Act, Env step, Target, Loss, Backprop, Update](docs/viewer.gif)

*One recorded step of online DQN on CartPole (seed 0, env step 20,000), stage by stage. Blue: activations. Orange: gradients. Dashed: ReLU units that are off.*

## The idea

A viewer for one training step of a small network. Works with MLPs (any model built from `nn.Linear` layers in a row, such as `rl/dqn/q_net.py`) and small CNNs (`nn.Conv2d` layers in a row, then `nn.Linear` ones), and with either of those ending in several heads that read the same features. You call the tracer inside your own training loop; it records the stages to a JSONL file, and the viewer draws them.

## Try it

```bash
uv run python -m nnviz.demo                     # a small MLP regression, writes runs/nnviz_demo.jsonl
uv run python -m nnviz runs/nnviz_demo.jsonl    # opens the viewer at http://127.0.0.1:8766 (next free port if busy)

uv run python -m nnviz.demo_cnn                 # a small CNN telling vertical bars from horizontal ones
uv run python -m nnviz runs/nnviz_demo_cnn.jsonl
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
- `forward(..., model=other)` runs a different network with the same layer sizes in place of the watched one, such as a target network or an EMA copy, and draws its activations and weights. DQN's target network uses it for the Target stage.
- To watch a run live from inside your script: `from nnviz.server import serve; serve("runs/my_run.jsonl")` starts the viewer in a background thread (DQN's `--trace` does this).
- `groups` fills the panel on the right: `{"Group title": {"Row label": value}}`. Values can be numbers, tensors, bools or text.
- `backward` takes a function that computes the loss for **one** sample and runs the model inside it. The tracer gets that sample's gradients with `torch.autograd.grad`, so your training step isn't affected.
- `update` must come after `optimizer.step()`. With an input, it also shows the output on that input before and after the step. A record can hold more than one update stage, one per phase of a step that takes several optimizer steps; each shows the change since the one before it (the first, since `begin()`).
- `heads={...}` draws a network that ends in several `nn.Linear` heads reading the same features, such as a policy head and a value head on one body. See [Heads](#heads).
- The viewer re-reads the file every 3 seconds, so you can leave it open while training runs.
- To leave a training loop untouched, drive the tracer from hooks: `begin()` and the stages before the step from an optimizer step pre-hook, `update()` and `save()` from a post-hook, and a forward pre-hook on the model to keep the batch. Behaviour cloning's `viz.py` does this, so its training loop doesn't know it's being watched. If the batch's labels can't be found from its rows, wrap the loss function too, as the fork's heads do.

## Feature maps

A conv layer's output is a stack of 2D maps, one per channel, so nnviz draws each as a small image instead of a circle. The CNN demo learns whether a noisy 16 × 16 image holds a vertical bar or a horizontal one: two conv layers, each followed by ReLU and 2 × 2 max pooling, then two linear layers.

![nnviz Forward stage of the CNN demo: the input image with a vertical bar, 4 feature maps after the first conv layer, 8 after the second, then the dense units and the two logits](docs/cnn-forward.png)

*Forward pass at step 60, still learning: the image has a vertical bar, and several maps light up along it. A tile shows each value's size, not its sign, scaled to the largest in its column, like units.*

![nnviz Backprop stage of the CNN demo: the same network with each map showing its gradient in orange, mostly empty](docs/cnn-backprop.png)

*Backprop for the same image. Max pooling passes each 2 × 2 window's gradient to the one pixel that won it, and ReLU stops it wherever the conv output was negative, so only 23 of the 256 pixels in the first conv layer's first map get any gradient.*

What a map column shows:

- **Activations** are the maps as the next layer receives them, after ReLU and pooling. Into a linear layer they arrive flattened; nnviz takes their shape from the model's `nn.Flatten`.
- **Gradients** (Backprop) are at the conv layer's output, before ReLU and pooling, like the gradient at a unit. So a gradient tile can be finer than its activation tile: 16 × 16 against 8 × 8 in the first conv layer above.
- **Lines** from a map stand for a whole block of weights: one kernel, or all the weights one map feeds a unit. In a forward pass a line carries that map's contribution, averaged over the output map's positions (summed over its own positions when it feeds a unit), so the lines into a conv map, plus its bias, add up to that map's mean before ReLU. In Backprop a line is the size (L2 norm) of the block's gradient, and in an update its weights' net change.

## Heads

A network can end in more than one head: `nn.Linear` layers that all read the same features, like a policy head and a value head on a shared body. Name them with `heads=`, in the order to draw them:

```python
Tracer(net, "runs/my_run.jsonl", heads={"Policy head": net.policy_head, "Value head": net.value_head},
       output_names=["Left logit", "Right logit", "V(s)"])
```

The heads share the output column, one after another, each under its name. Stacked, their weight matrices make one linear layer with the same outputs, so everything else is drawn as for any last layer. A loss that doesn't use a head gives that head's outputs a gradient of 0, so a backward pass shows which head a loss reaches, and that the body hears all of them.

![nnviz Both terms stage of one network for actor and critic: the policy head's two logits and the value head's V(s) in one column, each with an orange gradient ring, and the body lit in orange by both](docs/heads-both-terms.png)

*[One network for actor and critic](../rl/policy_gradient/shared-body.md#watching-it), first update of seed 0: one push's share of a loss with two terms, one per head. Each head's outputs get their own term's gradient, and the body gets both, added up. The panel compares how hard each term pulls on the body's weights.*

A forward pass is drawn only if it ran every head, so a loss function for `backward()` should call the network itself, not a method that runs one head.

## Frozen layers

A layer whose weights have `requires_grad` off is frozen: autograd computes nothing for it, or for the layers before it that only feed frozen ones. The backward stage draws those with a gradient of 0, and every stage captions a frozen layer's column "· frozen" (for heads, the caption under the heads column names the frozen ones). The update stage still draws whatever the optimizer did to them, which is the point: a frozen layer with coloured lines after a step was moved by the optimizer, not by a gradient. [Freezing part of a network](../rl/policy_gradient/freezing.md#watching-it) shows it happening.

## Limits

MLPs and small CNNs: `nn.Conv2d` layers (with `groups=1`) in a row, then `nn.Linear` layers, ending in a linear layer or in several linear heads that read the same features, with activations, pooling and a flatten between them. A model with skip connections, attention or recurrence isn't a single chain of layers, so nnviz can't draw it. Hidden layers show their first 8 units, and conv columns their first 8 feature maps (change both with `units=`). The trace stores only what's drawn, plus per-layer norms computed on the full matrices.

Colours and line widths are scaled to the largest value in each layer of the stage on screen, so a gradient of 10⁻⁶ looks as bright as one of 1. Read sizes from the numbers on the outputs and in the panel.

### Gotcha

The gradient training uses is the batch mean, but the screen follows one sample. Reading `.grad` after `loss.backward()` would show the batch's gradient on that sample's activations, a mix of two things. So `backward()` runs its own pass for the one sample.

## How it's checked

Every number on the screen is checked against plain PyTorch on the same model (activations, one sample's gradients, weight changes, for a CNN each map and each kernel's summary, for a network with heads each head's outputs and gradients, with 0 for a head the loss doesn't use, and 0 for a frozen layer), and tracing never changes training: `uv run pytest nnviz`.
