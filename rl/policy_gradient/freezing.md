# Freezing part of a network

[One network for actor and critic](shared-body.md) showed that every step on a shared body also moves the policy. The usual way to stop that is to freeze the body: turn its gradients off and train only what sits on top. Here a trained one-network actor-critic gets its body and policy head frozen, and its value head is fitted on its own. Then comes the check that matters: did the frozen weights really stay where they were, and does the policy still play the same?

## The idea

**Freezing is two separate things.** `requires_grad_(False)` tells autograd to stop computing gradients for a weight, so `backward()` never writes into its `.grad`. It says nothing to the optimizer, which is a separate object holding its own list of weights and its own memory of each. Adam keeps two running averages per weight: m, the average of recent gradients, and v, the average of squared gradients. After training, m is not zero for most weights.

**What Adam does with a frozen weight depends on what `.grad` holds.**

- **`None`:** Adam skips the weight. `zero_grad()` sets gradients to `None` by default, and `backward()` never fills them in again for a frozen weight, so it stays put.
- **A tensor of zeros:** Adam still takes a step. It folds the zero into its averages (m ← 0.9·m, v ← 0.999·v) and moves the weight by about lr × m / √v, which isn't zero. The weight keeps gliding the way it was heading, fading over a few dozen steps. Zeros are what `zero_grad(set_to_none=False)` leaves, and what older PyTorch or any code that clears gradients with `p.grad.zero_()` leaves. AdamW's weight decay follows the same rule.

So a network "frozen" with `requires_grad_(False)` and handed back to the optimizer it trained with can still move, and on a shared body a moving body means a moving policy. The fix doesn't depend on how gradients are cleared: give the optimizer only the weights that should learn.

```python
freeze(net.body)
freeze(net.policy_head)
optimizer = torch.optim.Adam(trainable(net), lr=1e-2)  # the value head and nothing else
```

**Fitting a fresh head on a frozen body** is also a test of the body. If a value head starting from new weights can learn V(s) again on top of features the policy shaped, those features already carry what the critic needs. It's the same move as putting a reward or value head on a frozen language model.

## Run it

```bash
uv run pytest rl/policy_gradient/test_freeze.py rl/policy_gradient/test_run_freeze.py
uv run python -m rl.policy_gradient.run_freeze                  # 5 seeds
uv run python -m rl.policy_gradient.run_freeze --seeds 1        # quick look
uv run python -m rl.policy_gradient.run_freeze --seeds 1 --trace zeroed   # step through the fitting (see Watching it)
```

`run_freeze` first trains `TwoHeads(4, 2)` from each seed exactly as [one network](shared-body.md)'s one-combined-step setting does: same code, same seed, same numbers. It keeps the network, the Adam optimizer it trained with, and the gradients its last step left behind. Then, from that same point each time, it freezes the body and the policy head and fits the value head for 20 batches of 10 episodes, 20 steps per batch, four ways:

| Setting | Optimizer | Gradients cleared to | Value head |
|---|---|---|---|
| same optimizer, gradients set to None | the one it trained with, memory and all | `None` | kept |
| same optimizer, gradients zeroed | the one it trained with, memory and all | zeros | kept |
| new optimizer on the value head | a fresh Adam over `trainable(net)` | zeros | kept |
| fresh value head, new optimizer | a fresh Adam over `trainable(net)` | zeros | new weights |

For each, it prints how far the frozen parts moved (the largest change in any body weight and any policy-head weight, and the share of body weights that changed at all), how far the policy moved (the mean KL from before to after on the first fitting batch's observations), the greedy score over 20 evaluation episodes before and after, and the value head's value of those episodes' first states before and after, against the 99.3 a 500-step episode is worth there. Writes `results/freeze_run.json`.

## What happened

Freezing held whenever the optimizer couldn't reach the frozen weights, and then the critic got the extra steps a shared body couldn't give it safely. Carrying on with the optimizer the network trained with, with gradients zeroed, the "frozen" body moved anyway and took the policy with it: four of five greedy scores changed, three for the worse (334 to 77, 487 to 339, 500 to 258).

![Top: for each of five seeds, the mean return of the 20 batches the policy played while its value head was fitted, frozen for real (the three settings whose optimizer can't reach the frozen weights play identical batches) against the same optimizer with gradients zeroed, which drops after the first batch on three seeds. Bottom left: each seed's greedy score before and after fitting with gradients zeroed. Bottom right: the value head's value of the evaluation episodes' first states, trained and after each setting, against the 99.3 a 500-step episode is worth there](img/freezing.png)

Each seed first trained the one-combined-step policy of [one network for actor and critic](shared-body.md): greedy 461.2 ± 32.0, with its value head putting the starting states at 85.9 ± 8.2. Then, from that same point each time, the body and the policy head were frozen and the value head fitted for 20 batches of 10 episodes, 20 steps each (`results/freeze_run.json`).

| Setting | Largest body-weight change | Body weights that changed | Largest policy-head change | How far the policy moved (KL) | Greedy score | Seeds whose greedy score changed | Value of the starts |
|---|---|---|---|---|---|---|---|
| same optimizer, gradients set to None | 0 | 0% | 0 | 0 | 461.2 ± 32.0 | 0 of 5 | 98.0 ± 0.7 |
| same optimizer, gradients zeroed | 0.16 ± 0.03 | 72% | 0.022 ± 0.006 | 0.21 ± 0.12 | 334.5 ± 79.3 | 4 of 5 | 81.8 ± 10.3 |
| new optimizer on the value head | 0 | 0% | 0 | 0 | 461.2 ± 32.0 | 0 of 5 | 98.3 ± 0.5 |
| fresh value head, new optimizer | 0 | 0% | 0 | 0 | 461.2 ± 32.0 | 0 of 5 | 97.8 ± 1.2 |

Mean ± 1 standard error over the 5 seeds. The KL is from the trained policy to the policy after fitting, on the first fitting batch's observations. With gradients zeroed, seed by seed:

| Seed | Greedy, trained | Greedy after | How far the policy moved (KL) | Largest body-weight change | Value of the starts: trained / frozen for real / gradients zeroed |
|---|---|---|---|---|---|
| 0 | 333.9 | 77.4 | 0.184 | 0.181 | 72.6 / 99.1 / 50.0 |
| 1 | 500.0 | 500.0 | 0.106 | 0.051 | 97.5 / 99.4 / 104.0 |
| 2 | 485.7 | 497.5 | 0.006 | 0.148 | 100.0 / 98.4 / 99.1 |
| 3 | 486.6 | 339.0 | 0.664 | 0.177 | 99.2 / 98.0 / 89.4 |
| 4 | 500.0 | 258.4 | 0.095 | 0.237 | 60.1 / 95.2 / 66.3 |

- **Frozen for real means the optimizer can't reach it.** With gradients set to `None`, or with a new optimizer over `trainable(net)`, not one body or policy-head weight changed on any seed, and the greedy scores matched to the digit. In all three of those settings each seed played exactly the same 20 fitting batches (the grey lines). Setting gradients to `None` works only because Adam skips a weight whose `.grad` is `None`. The new optimizer works whatever `zero_grad` leaves behind.
- **With the old optimizer and zeroed gradients, the body glided on.** 72% of the body's weights moved (the largest change 0.05 to 0.24, seed by seed) and the policy head moved too (0.007 to 0.041), though neither got a single gradient. Adam kept stepping them on what it remembered from training. The first fitting batch is the same as in the frozen runs, because nothing has drifted yet. From the second batch on, seeds 0, 3 and 4 played worse and stayed there: their last 10 fitting batches averaged 85, 292 and 250 steps, against 310, 473 and 497 frozen for real.
- **How far the policy moved doesn't say what it cost.** Seed 4 moved by a KL of only 0.095 and lost 242 greedy steps; seed 1 moved by 0.106 and lost none; seed 2 moved by 0.006 and gained 12; seed 3 moved the most, 0.66, and lost 148. A change in a state where either push works costs nothing, and the same change where one push drops the pole costs the episode. It's the same lesson as [a disagreement isn't a mistake](../behaviour_cloning/distribution-shift.md#gotcha) in behaviour cloning.
- **With the policy held still, the critic got its extra steps.** Twenty batches of critic-only fitting took the value of the starts from 85.9 to 98.0 and 98.3, next to the 99.3 a 500-step episode is worth, and closed the gap seed by seed (seed 4 from 60.1 to 95.2, seed 0 from 72.6 to 99.1). That's the split [one network](shared-body.md) tried with combined + 19 critic-only, which lost four seeds; here the critic's steps can't reach the policy. With the body drifting, the critic chased a moving policy and ended at 81.8 ± 10.3, anywhere from 50 to 104.
- **A new value head learns V(s) again on the frozen body.** From fresh weights, the value head reached 97.8 ± 1.2, against 98.3 ± 0.5 for the trained head fitted the same way. The caveat: this body was trained on the combined loss, the critic's term included, so its features were already shaped partly for the critic. This run doesn't say whether a body trained by the actor alone would serve as well.
- **A second machine saw the same pattern.** There the same code trained different policies (greedy 395.4 ± 66.2). The three frozen-for-real settings again moved nothing, and zeroed gradients again moved 71% of the body, moved the policy by a KL of 0.44, and changed three of five greedy scores (352.2 ± 67.8).

### Gotcha

`requires_grad_(False)` freezes autograd, not the optimizer. An optimizer keeps every weight it was handed, and its memory of each, until you build a new one. Whenever such a weight's `.grad` is a tensor of zeros rather than `None`, Adam steps it anyway, by about lr × m / √v, and keeps doing so until that memory fades. Here that moved 72% of a "frozen" body and cut three greedy scores by 148 to 257 steps, with no error and no warning. [Watching it](#watching-it) shows one batch of it: no gradient reaches the body, and it moves anyway. PyTorch's default `zero_grad()` sets gradients to `None`, which is why the default is safe; `zero_grad(set_to_none=False)`, older code, or a hand-written `p.grad.zero_()` all bring the trap back. The fix that doesn't depend on any of that: freeze, then build the optimizer from `trainable(net)`.

## Watching it

`--trace` fits one setting and records seed 0's value-head fitting into `runs/freeze_SETTING_seed0.jsonl`, one batch in every `--trace-every` (every batch by default), then opens the [nnviz](../../nnviz/README.md) viewer at http://127.0.0.1:8766/, which fills in as the value head is fitted:

```bash
uv run python -m rl.policy_gradient.run_freeze --seeds 1 --trace zeroed          # same optimizer, gradients zeroed
uv run python -m rl.policy_gradient.run_freeze --seeds 1 --trace set-to-none     # same optimizer, gradients set to None
uv run python -m rl.policy_gradient.run_freeze --seeds 1 --trace new-optimizer   # a new optimizer on the value head
uv run python -m rl.policy_gradient.run_freeze --seeds 1 --trace fresh-head      # a fresh value head, new optimizer
```

The policy trains first, untraced. Then each recorded batch follows one push, picked at random, through four stages, and every frozen layer says so in its caption:

- **Batch:** the frozen network on that push's observation, as it played the batch.
- **Critic's term:** the push's share of the critic's loss. Only the value head still needs a gradient, so autograd stops there: nothing reaches the body or the policy head.
- **The optimizer:** before the batch's first step, what that step will do to each part: whether the optimizer holds it, whether its `.grad` is `None` or zeros, and how far Adam will move it, worked out from what Adam remembers of it.
- **After 20 steps:** what the batch's 20 steps changed, part by part, with the push's probability and V(s) before and after, and how far the policy moved over the whole batch (the KL).

![nnviz on the first fitting batch in the zeroed setting, side by side. Left, the critic's term: an orange gradient ring on V(s) and orange lines into it only, with no ring anywhere in the body, whose columns are captioned frozen. Right, after the batch's 20 steps: coloured lines all through the frozen body, the left logit moved from 1.57 to 4.82 and the right from −0.137 to −3.42](img/trace-frozen-moved.png)

*Seed 0's first fitting batch with the same optimizer and gradients zeroed, on the machine that drew these pictures. The policy it trained there differs from the run above (greedy 96 where that one's seed 0 had 334), so the numbers differ; what happens doesn't. Left: push 494 of 743, where the policy pushed left with probability 0.847. The critic's term sends −1.73 into V(s) and nothing into the logits, and autograd never reaches the frozen body. Right: after the batch's 20 steps, every frozen layer has moved anyway, body weights by up to 0.15 and policy-head weights by up to 0.014. This push's left logit went from 1.57 to 4.82, so p(left) went from 0.847 to 0.9997, and over the whole batch the policy moved by a KL of 1.32. The next batch averaged 13 steps an episode, where this one averaged 74.*

![nnviz's optimizer stage for the same batch: the network dimmed, and a panel listing, for each part, that the optimizer holds it and that its .grad is zeros, with Adam's first step moving body weights by up to 0.0168 and 0.0143 and policy-head weights by up to 0.00152](img/trace-optimizer.png)

*The optimizer stage of the same batch, before its first step. The optimizer still holds every weight, and the frozen ones' `.grad` is a tensor of zeros, so Adam's first step will move body weights by up to 0.017 and policy-head weights by up to 0.0015, with no gradient behind either. Traced with `--trace set-to-none` instead, the same panel says Adam skips them; with `--trace new-optimizer`, that they aren't in the optimizer at all.*

With gradients set to `None`, the same batch plays out identically up to its update, then only the value head moves: every body and policy-head change is 0, the policy moves by a KL of 0, and the next batch averaged 60 steps.

What each stage shows is set in `viz.py`. Tracing doesn't change the fit: `test_viz.py` checks that every setting's results come out identical with and without it. A traced run writes `freeze_run.json` to `runs/` rather than `results/`, so a quick look never overwrites a full run.

## How the code fits together

```
train_policy (run_shared's one combined step) ──▶ trained net + its Adam + last gradients
                                                        │ carry_on, once per setting
                                                        ▼
        freeze(body), freeze(policy_head) ──▶ optimizer: the same one, or Adam(trainable(net))
                                                        │
        fit_value_head: play with net.logits ──▶ steps × [zero_grad(set_to_none) ▸ critic_loss ▸ step]
                                                        │
                        measure: body and policy-head changes, KL, greedy score, V at the starts
```

- `freeze.py`: `freeze`, which turns off every gradient in a module; `trainable`, the parameters that still learn; and `fit_value_head`, which fits the value head with whatever optimizer it's given and freezes nothing itself.
- `run_freeze.py` trains the policy, sets up each way of carrying on (`carry_on`), and measures what moved.
- `viz.py`: what nnviz records for a fitting batch (see [Watching it](#watching-it)), including `adam_step`, the change Adam's next step will make to a weight. `fit_value_head` hands it each played batch through `on_batch`, and optimizer hooks tell it when the steps start and end.

## How it's checked

- **freeze.** It turns off every gradient in a module, nested ones included, and returns the same module. It changes no weight and leaves the other parts alone, and afterwards `backward()` writes no gradient into what it froze.
- **trainable.** It returns a list of the very parameters that still learn, in order: all of them for a fresh network, the value head's two for a network with its body and policy head frozen, and none for a frozen one.
- **fit_value_head.** With its body and policy head frozen and plain SGD, each iteration equals, step for step, gradient steps on the critic's loss with the target recomputed each time, and the frozen parts don't move. With nothing frozen it moves the body too: it neither freezes anything nor swaps the optimizer. It clears gradients before every step exactly as asked. Each iteration plays with the network the previous one left, every draw comes from one generator, only the first reset is seeded, and a CartPole run repeats exactly.
- **The trap, as behaviour.** The optimizer a network trained with, carried on after freezing, moves the frozen body and policy head when gradients are zeroed, and leaves them alone when gradients are set to `None`. A new optimizer over `trainable(net)` never moves them, whatever `zero_grad` leaves behind.
- **The run script.** The policy is trained exactly as the one-combined-step setting trains it. Each setting starts from the same trained network, frozen where it should be, with the optimizer its name says (the old one holding every weight and its memory, or a new one holding only the value head), and the trained network itself is left untouched.
- **Watching it.** Every setting's results come out identical with and without tracing, and the followed push is drawn from the watcher's own random generator. Each record holds its four stages, for a push from the batch the fit trained on. The critic's term reaches only V(s), with no gradient in the frozen body. The optimizer stage says what each setting does to the frozen parts, and its step sizes are the largest changes the first step then makes; `adam_step` matches the change Adam makes, zero gradients and weight decay included. After the steps, the drawn changes and the panel's are the batch's own, the KL matches, and only the reused optimizer with zeroed gradients moves the body or the policy head. `--trace` fits only its setting and keeps its results out of `results/`.

## Builds on

- [One network for actor and critic](shared-body.md): `TwoHeads`, `train_shared`, `mean_kl`, and the one-combined-step policy this starts from.
- [Actor-critic](actor-critic.md): `play_transitions` and `critic_loss`.
- [nnviz](../../nnviz/README.md): the viewer, which draws the two heads in one column and captions frozen layers.

## References

- Kingma & Ba (2015), *Adam: A Method for Stochastic Optimization*: the two running averages and the step they set.
- The PyTorch documentation for `Optimizer.zero_grad`, whose `set_to_none` argument has defaulted to `True` since version 2.0, and for `torch.optim.Adam`, which skips any parameter whose `.grad` is `None`.
