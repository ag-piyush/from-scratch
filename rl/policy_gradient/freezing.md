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
```

`run_freeze` first trains `TwoHeads(4, 2)` from each seed exactly as [one network](shared-body.md)'s one-combined-step setting does: same code, same seed, same numbers. It keeps the network, the Adam optimizer it trained with, and the gradients its last step left behind. Then, from that same point each time, it freezes the body and the policy head and fits the value head for 20 batches of 10 episodes, 20 steps per batch, four ways:

| Setting | Optimizer | Gradients cleared to | Value head |
|---|---|---|---|
| same optimizer, gradients set to None | the one it trained with, memory and all | `None` | kept |
| same optimizer, gradients zeroed | the one it trained with, memory and all | zeros | kept |
| new optimizer on the value head | a fresh Adam over `trainable(net)` | zeros | kept |
| fresh value head, new optimizer | a fresh Adam over `trainable(net)` | zeros | new weights |

For each, it prints how far the frozen parts moved (the largest change in any body weight and any policy-head weight, and the share of body weights that changed at all), how far the policy moved (the mean KL from before to after on the first fitting batch's observations), the greedy score over 20 evaluation episodes before and after, and the value head's value of those episodes' first states before and after, against the 99.3 a 500-step episode is worth there. Writes `results/freeze_run.json`.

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

## How it's checked

- **freeze.** It turns off every gradient in a module, nested ones included, and returns the same module. It changes no weight and leaves the other parts alone, and afterwards `backward()` writes no gradient into what it froze.
- **trainable.** It returns a list of the very parameters that still learn, in order: all of them for a fresh network, the value head's two for a network with its body and policy head frozen, and none for a frozen one.
- **fit_value_head.** With its body and policy head frozen and plain SGD, each iteration equals, step for step, gradient steps on the critic's loss with the target recomputed each time, and the frozen parts don't move. With nothing frozen it moves the body too: it neither freezes anything nor swaps the optimizer. It clears gradients before every step exactly as asked. Each iteration plays with the network the previous one left, every draw comes from one generator, only the first reset is seeded, and a CartPole run repeats exactly.
- **The trap, as behaviour.** The optimizer a network trained with, carried on after freezing, moves the frozen body and policy head when gradients are zeroed, and leaves them alone when gradients are set to `None`. A new optimizer over `trainable(net)` never moves them, whatever `zero_grad` leaves behind.
- **The run script.** The policy is trained exactly as the one-combined-step setting trains it. Each setting starts from the same trained network, frozen where it should be, with the optimizer its name says (the old one holding every weight and its memory, or a new one holding only the value head), and the trained network itself is left untouched.

## Builds on

- [One network for actor and critic](shared-body.md): `TwoHeads`, `train_shared`, `mean_kl`, and the one-combined-step policy this starts from.
- [Actor-critic](actor-critic.md): `play_transitions` and `critic_loss`.

## References

- Kingma & Ba (2015), *Adam: A Method for Stochastic Optimization*: the two running averages and the step they set.
- The PyTorch documentation for `Optimizer.zero_grad`, whose `set_to_none` argument has defaulted to `True` since version 2.0, and for `torch.optim.Adam`, which skips any parameter whose `.grad` is `None`.
