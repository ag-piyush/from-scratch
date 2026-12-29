# Reward-to-go and baselines

[REINFORCE](README.md) learned to balance the pole, but it didn't hold on to what it learned. One seed played five batches in a row where every episode lasted the full 500 steps, and ten updates later its batches averaged about 100. Those five batches had nothing to teach. Every step got the same weight, 500, so each update could only push the policy towards whatever it happened to draw. This page takes that noise out in two ways, neither of which changes where the update points on average. The first weights each step only by the reward still to come. The second subtracts a baseline from every weight: what that step was expected to score.

## The idea

**An equal weight teaches nothing, on average.** In any state the action probabilities add up to 1, so the gradients of their logs, each weighted by how often that action is drawn, add up to zero:

E over a ~ π of ∇ log π(a | s) = Σₐ π(a | s) ∇ log π(a | s) = Σₐ ∇π(a | s) = ∇ Σₐ π(a | s) = ∇1 = 0

So any part of a step's weight that would have come out the same whichever action was drawn adds nothing to the update on average, and adds noise to every update.

**By hand.** One state, logits z = (0, 0), so π = (0.5, 0.5). The gradient of log π(left) with respect to z is (0.5, −0.5), and of log π(right) it's (−0.5, 0.5). The update moves z along the average over rows of weight × that gradient (times the learning rate). Play two one-step episodes that both score 500:

- One pushed left and one pushed right: ½ [500 (0.5, −0.5) + 500 (−0.5, 0.5)] = (0, 0). No move.
- Both pushed left: ½ [500 (0.5, −0.5) + 500 (0.5, −0.5)] = (250, −250). A big move towards left, from the luck of the draw alone.

A batch gets the first case half the time and one of the lopsided ones the other half, so on average the move is zero. Any single update still takes a step whose size is set by the 500.

**Reward-to-go.** The push at step t can't change the rewards that came before it. So weight it only by the reward from t on:

G_t = r_t + r_(t+1) + … + r_(T−1)

In CartPole that's T − t, the number of steps still to come. The rewards before t don't depend on the push at t, so by the identity above they added nothing on average, only noise.

**A baseline.** Subtract a number from every weight: w_t = G_t − b(s_t). If b doesn't depend on the action drawn at s_t, the identity says it changes nothing on average, since b(s_t) × 0 = 0. It does change the noise, which grows with the size of the weights. Steps that went better than b get pushed up, and steps that went worse get pushed down.

- **`batch_mean`**: one number per batch, the mean of the batch's weights. A batch whose episodes all score the same gets weight 0 everywhere, and its update is zero instead of noise. The mean includes the step's own episode, so it depends on the step's action through that one term out of many. With 10 episodes that's a small effect.
- **`ValueBaseline`**: b(s) = V(s), a second network trained with mean squared error to predict the reward-to-go from the state. G_t − V(s_t) then says how much better than expected the rest of the episode went from s_t. That's an estimate of the action's advantage. V gives each batch its values first and is fitted to that batch only afterwards, so the values a batch is weighted with never depend on the actions in it.

**Measuring the noise.** `gradient_spread` takes many batches played by one fixed policy and computes the policy gradient of each, under a given weighting. It returns their mean and their spread: the average squared distance of one batch's gradient from that mean. The spread is the noise in a single update. Every weighting is measured on the same batches, so differences come from the weighting and not from luck in the episodes.

## Run it

```bash
uv run pytest rl/policy_gradient/test_baselines.py rl/policy_gradient/test_run_baselines.py
uv run python -m rl.policy_gradient.run_baselines                             # 5 seeds of each weighting, then the spread
uv run python -m rl.policy_gradient.run_baselines --seeds 1 --iterations 50   # quick look
```

## What happened

Subtracting a learned value of the state is what made REINFORCE hold on to what it learned. With reward-to-go − V(s), every seed averaged 475 steps or more in a batch within 30 updates, and once there, none of them spent more than 16 updates in a row below 400. All five end up playing all 20 of their greedy evaluation episodes to 500, and 92 to 106 of each seed's 150 batches had every episode last the full 500 steps. Reward-to-go on its own, and reward-to-go minus the batch's mean, did as well on some seeds and fell apart on others.

![Four small charts of the mean return of each batch against updates, five seeds each, for the return weights, reward-to-go, reward-to-go minus the batch mean and reward-to-go minus V(s), then two dot strips per weighting: each seed's last-10-batch return and its number of batches where all 10 episodes reached 500](img/baselines.png)

Each weighting trained from the same five seeds as [REINFORCE](README.md), so from the same starting policy and the same first batch, for 150 updates of 10 episodes with Adam at learning rate 0.01 (`results/baselines_run.json`; the return weights are `results/reinforce_run.json`):

| Weights | Last 10 batches (drawing) | Greedy, 20 new episodes | Seeds whose greedy play always reaches 500 | First update averaging 475 or more | Batches with all 10 episodes at 500, of 150 |
|---|---|---|---|---|---|
| Return | 174.2 ± 58.7 | 233.0 ± 92.6 | 1 of 5 | 103 and 120; never for 3 seeds | 0 to 27 |
| Reward-to-go | 328.0 ± 97.6 | 329.7 ± 104.9 | 3 of 5 | 31 to 142 | 0 to 47 |
| Reward-to-go − batch mean | 282.2 ± 94.7 | 300.2 ± 88.8 | 2 of 5 | 22 to 38; never for 1 seed | 0 to 89 |
| Reward-to-go − V(s) | 498.1 ± 1.9 | 500.0 ± 0.0 | 5 of 5 | 19 to 30 | 92 to 106 |

Mean ± 1 standard error over the 5 seeds. The last 10 batches, seed by seed:

| Seed | Return | Reward-to-go | Reward-to-go − batch mean | Reward-to-go − V(s) |
|---|---|---|---|---|
| 0 | 101.4 | 487.4 | 104.8 | 500.0 |
| 1 | 36.5 | 498.3 | 500.0 | 500.0 |
| 2 | 250.1 | 97.9 | 500.0 | 500.0 |
| 3 | 363.7 | 476.1 | 251.8 | 490.3 |
| 4 | 119.5 | 80.3 | 54.3 | 500.0 |

### The noise in one update

![Three panels, one per policy, each showing the spread of the policy gradient under five weightings as a multiple of the return weights' spread, on a log scale](img/spread.png)

Spread of one batch's gradient around the average of 100 batches, as a multiple of the return weights' spread on the same batches:

| Weights | At the start (episodes average 21 steps) | First to average 100 or more (109) | First to play an all-500 batch (496) |
|---|---|---|---|
| Return | 1 | 1 | 1 |
| Reward-to-go | 0.160 | 0.189 | 0.311 |
| Return − batch mean | 0.277 | 0.200 | 0.002 |
| Reward-to-go − batch mean | 0.126 | 0.137 | 0.082 |
| Reward-to-go − V(s) | 0.088 | 0.126 | 0.059 |
| Share of the reward-to-go's variation V accounts for | 22% | 39% | 22% |

- **Only the learned V(s) held on every seed.** Its seeds still dipped, each one at least once, to between 176 and 408, and climbed back. Under the other two weightings a seed could sit below 400 for 40 to 65 updates after reaching 475, or for good: by the end, two reward-to-go seeds were back near 90, and two batch-mean seeds were at 105 and 250.
- **Reward-to-go cut the noise to between a sixth and a third of the return weights', at every policy measured.** Dropping the rewards that came before each push is the single biggest cut at the start and at 100 steps. Every seed but one averaged 475 in a batch by update 44, where the return weights got there on two seeds of five. Every weight is still positive, though, so nothing stops a lucky batch from shoving the policy somewhere it can't come back from.
- **The batch mean on top of reward-to-go took away less than expected,** 0.13× and 0.14× against 0.16× and 0.19× at the first two policies, and in training it ended no better: 282 against 328, a gap well inside the noise of five seeds. One seed never got going at all, and another had 48 perfect batches before sliding to about 105.
- **V(s) spreads only somewhat less than the batch mean at those first two policies** (0.088× against 0.126× at the start, 0.126× against 0.137× at 100 steps), and still the two end 216 apart in training. The spread on its own misses how big the noise is next to the average gradient it's noise on. Adam scales each step to the gradient's usual size, so a step whose average is small next to its noise is a full-sized step in a mostly random direction. At the all-500 policy, the spread divided by the squared length of the average gradient is 150 for reward-to-go − batch mean, the worst of all five: 128 for the return weights, 71 for reward-to-go and 58 for reward-to-go − V(s). That fits the batch-mean seed that slid from 48 perfect batches, but one policy from one seed doesn't settle it.
- **A baseline adds no bias.** On the same batches, every weighting's average gradient points the same way as reward-to-go − V(s)'s: cosine 0.91 to 1.00 at every policy. The one exception is return − batch mean at the all-500 policy (−0.19). There, nearly every batch had all 10 episodes at 500, so nearly every weight was 0 and the average gradient is close to nothing (length 0.17, against 0.48 to 1.79 for the others).

### Gotcha

The time limit looks like failure to reward-to-go. CartPole stops every episode at 500 steps, and in an episode that reaches the limit nothing went wrong. Yet its reward-to-go at step t is 500 − t: the first push weighs 500 and the last weighs 1. Subtract the mean of an all-500 batch, 250.5, and every push in the second half of every perfect episode gets a negative weight and is pushed down, for coming late, not for being bad. V(s) can't undo it either, because nothing in the observation says how many steps are left: at the all-500 policy V accounted for only 22% of the reward-to-go's variation. The plain return has no such problem there. In an all-500 batch every return weight is 500, so the batch mean makes them all 0, and return − batch mean had a spread of 0.002× the return weights'. Reward-to-go − batch mean had 0.082×, nearly 40 times as much, and reward-to-go − V(s) 0.059×. The usual fixes treat the limit as a cut, not an ending: give the policy and V the time left as an input, or, with a discount, end a cut-off episode's reward-to-go with V of the state where it stopped (Pardo et al., 2018).

## How the code fits together

```
episodes ──weight_fn──▶ weights ──minus baseline(obs, weights)──▶ pg_loss ──▶ one update
          return_weights or            batch_mean, or ValueBaseline
          reward_to_go_weights         (predict the batch, then fit to it)
```

- `reinforce.py`: `reward_to_go_weights`, beside `return_weights`. `train_reinforce` takes a `baseline`, called once per iteration on every row of the batch before the update.
- `baselines.py`: `batch_mean`, `ValueBaseline` (`predict`, `fit`, and a call that predicts and then fits), and `gradient_spread`.
- `run_baselines.py` trains three weightings with [REINFORCE](README.md)'s `run`, from the same seeds and so from the same starting policies: reward-to-go, reward-to-go minus the batch mean, and reward-to-go minus V(s). They're printed beside the return weights' results from `results/reinforce_run.json`. Then it replays seed 0's reward-to-go − V(s) training and keeps three policies from it: the one it starts from, the first to play a batch averaging 100 steps or more, and the first to play a batch where every episode lasts 500 steps. For each, it fits a fresh V on 50 episodes and measures the spread on 100 new batches of 10 episodes under five weightings: return, reward-to-go, return − batch mean, reward-to-go − batch mean, and reward-to-go − V(s). Writes `results/baselines_run.json`.

## How it's checked

- **Reward-to-go.** By hand on a scripted episode (rewards 0.5, 1.5, 2.5, 3.5 give weights 8, 7.5, 6, 3.5), with rewards of both signs, CartPole's T − t, and a single step. The first weight is the return and the last is the last reward. The rewards are left alone and the weights are a new tensor.
- **Training with a baseline.** With none it's identical to before. The baseline is called once per iteration, with every row of the batch in order and with `weight_fn`'s weights. With plain SGD the update equals minus the gradient of the loss on the weights minus the baseline's values. With the batch mean, a batch whose episodes all score the same makes no update at all. A value baseline keeps fitting as training goes.
- **`batch_mean`.** Every entry is the targets' mean, as an (N,) float32 tensor. It ignores the observations, leaves the targets alone, and the weights minus it sum to zero.
- **`ValueBaseline`.** `predict` is the network's column, with nothing recorded and nothing changed. One fit step equals a mean-squared-error step made by hand. It takes exactly `fit_steps` steps, with the gradients cleared before each, so gradients left over from elsewhere don't leak in. No gradient reaches the targets. A call returns the values from before it fitted. It learns a simple linear value.
- **`gradient_spread`.** The update-by-hand example from the [REINFORCE page](README.md#one-update-by-hand), split into two one-row batches, gives mean (−2, 2) and spread 18, and with the batch mean, 0. On a real network with a baseline that depends on the state, it matches gradients taken one batch at a time, flattened in parameter order. The baseline is called once per batch. The network and its `.grad` are left as they were. It raises `ValueError` with no batches.
- **The run script.** Every weighting starts from the same policy and plays the same first batch. The kept starting policy is the one training starts from. The spread measurement repeats exactly and covers all five weightings.

## Builds on

- [REINFORCE](README.md): `Episode`, `play_episode`, `return_weights`, `pg_loss`, `train_reinforce` and `run`.
- [DQN](../dqn/README.md): `QNet`, for the policy and for V.

## References

- Williams (1992), *Simple statistical gradient-following algorithms for connectionist reinforcement learning*: REINFORCE, already with a reinforcement baseline.
- Greensmith, Bartlett & Baxter (2004), *Variance reduction techniques for gradient estimates in reinforcement learning*: how much baselines can cut the noise, and which one cuts it most.
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd edition, section 13.4: REINFORCE with a baseline.
- OpenAI Spinning Up, *Part 3: Intro to Policy Optimization*: reward-to-go ("don't let the past distract you") and baselines.
- Pardo, Tavakoli, Levdik & Kormushev (2018), *Time Limits in Reinforcement Learning*: why an episode cut off by a time limit shouldn't be treated as one that ended, and the two fixes.
