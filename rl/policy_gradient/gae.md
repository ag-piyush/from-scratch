# Generalized advantage estimation

[Actor-critic](actor-critic.md) grades each push with one real reward and the critic's guess of everything after it. [Reward-to-go − V(s)](baselines.md) grades it with every real reward to the end of the episode and no guess at all. Generalized advantage estimation (GAE) sits between the two. It adds up the one-step TD errors from that push to the end of its episode, shrinking each one by γλ per step, so one number, λ, slides the grade from one end to the other. The critic learns exactly as before; only the actor's grade changes.

## The idea

**TD errors add up.** Add a push's TD error to the next one's, discounted once:

δ_0 + γ δ_1 = [r_0 + γ V(s_1) − V(s_0)] + γ [r_1 + γ V(s_2) − V(s_1)] = r_0 + γ r_1 + γ² V(s_2) − V(s_0)

The two γ V(s_1) terms cancel. What's left is two real rewards, then the critic's guess: the two-step return minus V(s_0). Each further TD error adds one more real reward and moves the critic's guess one step later. Added all the way to a fall, where V counts as 0, they give G_0 − V(s_0), the discounted return minus the baseline.

**Shrink the later ones.** GAE weights the TD error l steps ahead by (γλ)^l:

Â_t = δ_t + (γλ) δ_(t+1) + (γλ)² δ_(t+2) + …, up to the last push of the episode

- λ = 0 keeps only δ_t: one-step actor-critic.
- λ = 1 keeps them all, discounted by γ alone: the discounted return minus V(s_t). An episode cut off by the clock ends on γ^k times the critic's value of the state it stopped in, instead of 0.
- In between, it's the λ-return of TD(λ) minus V(s_t): every n-step return, mixed with weights (1 − λ) λ^(n−1). Real rewards count for roughly 1 / (1 − γλ) steps before the critic's guess takes over, about 17 steps with γ = 0.99 and λ = 0.95.

It's the trade between Monte Carlo and TD again. A higher λ believes more real rewards and less of the critic: less error from a critic that's wrong, more noise from the rewards.

**One backward pass.** Start at the last push of an episode, where Â = δ, and work back:

Â_t = δ_t + γλ Â_(t+1)

The pass restarts at every episode's last push, whatever ended it. Whether the pole fell or the clock cut the episode off is already in that push's δ, through V(s′) = 0 or the critic's value of the state it stopped in, so the pass only needs to know where each episode ends. `episode_ends` marks those rows from the episodes' lengths. Restarting only where `terminated` is True would let a cut-off episode's last push pick up the next episode's first grades.

![Three episodes laid end to end as bars: each push's own TD error on top, then its grade with the running total emptied at every episode's end, then its grade with the total emptied only when the pole fell, where the cut-off episode's grades pick up the next episode's bad start](img/backward-pass.png)

**By hand.** γ = 0.9, three pushes worth 1 each, and the pole falls after the third. The critic says V = 2, 3 and 4 in the three states, so the TD errors are 1 + 0.9 × 3 − 2 = 1.7, 1 + 0.9 × 4 − 3 = 1.6 and 1 + 0 − 4 = −3:

| | Push 0 | Push 1 | Push 2 |
|---|---|---|---|
| λ = 0 | 1.7 | 1.6 | −3 |
| λ = 0.5, γλ = 0.45 | 1.7 + 0.45 × 0.25 = 1.8125 | 1.6 + 0.45 × (−3) = 0.25 | −3 |
| λ = 1, γλ = 0.9 | 1.7 + 0.9 × (−1.1) = 0.71 | 1.6 + 0.9 × (−3) = −1.1 | −3 |

The λ = 1 row is the discounted return minus V: 1 + 0.9 + 0.81 − 2 = 0.71 for push 0. Push 1 changes sign. One step ahead it looks good, because it led to a state the critic rates at 4. But the pole fell one push later, and with λ = 1 that's what counts.

**Only the actor's grade changes.** The critic still steps towards r + γ V(s′), exactly as in one-step actor-critic, so runs at different λ differ only in the weights of the actor's loss. Training the critic towards Â_t + V(s_t), the λ-return, is the other common choice. It's left out here so that λ moves one thing.

## Run it

```bash
uv run pytest rl/policy_gradient/test_gae.py rl/policy_gradient/test_run_gae.py
uv run python -m rl.policy_gradient.run_gae                               # 5 seeds of each λ
uv run python -m rl.policy_gradient.run_gae --seeds 1 --iterations 50     # quick look
```

`run_gae` trains λ = 0.5, 0.9, 0.95 and 1 from the same five seeds as [actor-critic](actor-critic.md), with everything else as in its actor-critic setting: Adam at learning rate 0.01 for the actor and for the critic, 150 updates of 10 episodes, γ = 0.99, 20 critic steps per batch, and bootstrapping from the critic at the time limit. λ = 0 is that setting itself, so its scores are read from `results/actor_critic_run.json` and printed beside the others, with reward-to-go − V(s)'s. Then it prints the critic's value of the evaluation episodes' first states after training, against the 99.3 a 500-step episode is worth there. Writes `results/gae_run.json`.

## What happened

On CartPole, the more λ, the steadier the run, all the way to λ = 1. At λ = 0.95 and 1, every seed averaged 475 steps or more in a batch by update 30, as fast as reward-to-go − V(s), and ended at 499 or 500. λ = 1 also had the most batches with every episode at 500, 117 on average against reward-to-go − V(s)'s 100. λ = 0.9 dipped further and got back: four of its seeds fell below 200 after first reaching 475, and three were at 500 by the end. λ = 0.5 learned faster than one-step actor-critic but ended no better, 326 against 332: three seeds fell back and ended the run below 365.

![Six small charts of the mean return of each batch against updates, five seeds each, for reward-to-go minus V(s) and λ = 0, 0.5, 0.9, 0.95 and 1, then three dot strips per setting: each seed's last-10-batch return, its number of batches where all 10 episodes reached 500, and its critic's value of the evaluation episodes' first states against the 99.3 a 500-step episode is worth there](img/gae.png)

Each λ trained from the same five seeds as [actor-critic](actor-critic.md) and [reward-to-go − V(s)](baselines.md), so from the same starting policy and the same first batch, for 150 updates of 10 episodes (`results/gae_run.json`; λ = 0 is actor-critic's own run, `results/actor_critic_run.json`, and reward-to-go − V(s) is `results/baselines_run.json`):

| Setting | Last 10 batches (drawing) | Greedy, 20 new episodes | Seeds whose greedy play always reaches 500 | First update averaging 475 or more | Batches with all 10 episodes at 500, of 150 | Critic's value at the start |
|---|---|---|---|---|---|---|
| Reward-to-go − V(s) | 498.1 ± 1.9 | 500.0 ± 0.0 | 5 of 5 | 19 to 30 | 92 to 106 | |
| λ = 0 (one-step actor-critic) | 332.4 ± 102.9 | 338.4 ± 99.4 | 3 of 5 | 42 to 75 | 4 to 104 | 72.6 ± 16.7 |
| λ = 0.5 | 326.2 ± 81.8 | 292.9 ± 84.7 | 2 of 5 | 31 to 53 | 3 to 108 | 88.0 ± 6.2 |
| λ = 0.9 | 493.4 ± 6.6 | 500.0 ± 0.0 | 5 of 5 | 21 to 45 | 31 to 112 | 100.5 ± 0.5 |
| λ = 0.95 | 499.8 ± 0.2 | 500.0 ± 0.0 | 5 of 5 | 22 to 30 | 105 to 123 | 99.5 ± 0.5 |
| λ = 1 | 500.0 ± 0.0 | 500.0 ± 0.0 | 5 of 5 | 19 to 29 | 97 to 124 | 100.0 ± 0.0 |

Mean ± 1 standard error over the 5 seeds. The critic's value is its mean over the 20 evaluation episodes' first states once training is over; a 500-step episode is worth (1 − 0.99^500) / (1 − 0.99) = 99.3 there. The last 10 batches, seed by seed:

| Seed | Reward-to-go − V(s) | λ = 0 | λ = 0.5 | λ = 0.9 | λ = 0.95 | λ = 1 |
|---|---|---|---|---|---|---|
| 0 | 500.0 | 500.0 | 496.6 | 467.2 | 500.0 | 500.0 |
| 1 | 500.0 | 500.0 | 126.5 | 500.0 | 500.0 | 500.0 |
| 2 | 500.0 | 500.0 | 144.0 | 500.0 | 500.0 | 500.0 |
| 3 | 490.3 | 56.8 | 500.0 | 500.0 | 499.2 | 500.0 |
| 4 | 500.0 | 105.3 | 364.0 | 500.0 | 500.0 | 500.0 |

### Falling back and getting back

A seed falls back when one of its batches averages under 200 steps after it has already had one averaging 475 or more.

| Setting | Seeds that fell back | Of those, at 475 or more over the last 10 batches | Lowest batch after first reaching 475 |
|---|---|---|---|
| Reward-to-go − V(s) | 1 | 1 | 176 |
| λ = 0 | 3 | 1 | 52 |
| λ = 0.5 | 3 | 0 (they end at 126.5, 144.0 and 364.0) | 38 |
| λ = 0.9 | 4 | 3 (the fourth ends at 467) | 66 |
| λ = 0.95 | 1 | 1 | 169 |
| λ = 1 | 0 | | 213 |

- **λ = 0.95 and 1 learn as fast as reward-to-go − V(s) and keep it.** Their first batch averaging 475 came at updates 22 to 30 and 19 to 29, against 19 to 30. After that, one λ = 0.95 seed dropped once to 169, eight updates later, and no λ = 1 batch went below 213. They also had more perfect batches than reward-to-go − V(s): 112 and 117 on average, against 100. With the actor and the critic on [one network](shared-body.md) at λ = 0.95, the best way of splitting the steps ended at 423.
- **A lower λ still learns faster than λ = 0, but falls back as often.** λ = 0.5 and 0.9 reached their first 475-step batch at updates 31 to 53 and 21 to 45, against 42 to 75 for the one-step grade. Falls happened at every λ below 1. What λ changed was getting back: none of λ = 0.5's three, and three of λ = 0.9's four.
- **The λ = 0.5 seeds that ended low look like one-step actor-critic's.** Over their last 20 updates, the mean grade of seeds 1, 2 and 4 is +0.12, +0.15 and +0.21, where the two seeds that held are at +0.02 and 0.00. Their critics value the starting states at 73.9 to 80.5, where the other two are at 100 and 106. The two one-step seeds that collapsed showed the same: +0.12 and +0.47, and 29 and 35. Grades that are mostly positive no longer tell pushes apart, which fits the collapse, but nothing in this run shows it causes it.
- **The low end of the dial depends on the machine.** The same code on a second machine scored 475 ± 21 at λ = 0.5, and 499.8 to 500 at λ = 0.9, 0.95 and 1. So λ = 1's steadiness held on both, but five seeds can't rank λ = 0.5 against λ = 0.

### Gotcha

λ = 1 isn't quite reward-to-go − V(s), the REINFORCE baseline it's often described as. The grade differs in two ways, and the critic in a third. The grade is discounted: with γ = 0.99, a push barely feels rewards more than about 100 steps ahead, where reward-to-go counts all 500 − t that are left equally. It bootstraps from the critic where the clock cuts an episode off, so the last pushes of a perfect episode aren't graded as if the pole fell, the time-limit problem that [reward-to-go and baselines](baselines.md#gotcha) runs into. And the critic learns by TD(0) towards discounted values, where reward-to-go − V(s) fits its V to the reward still to come. On CartPole the two learned equally fast, with first 475-step batches at updates 19 to 29 against 19 to 30, and λ = 1 had more perfect batches, 97 to 124 against 92 to 106. This run doesn't separate which of the three differences buys that.

## How the code fits together

```
actor ──play_transitions × 10──▶ rows ──td_errors──▶ δ ──gae(δ, episode_ends, γ, λ)──▶ Â
                                   │                                                   │
                  critic_loss(critic, rows) × critic_steps            pg_loss(actor(obs), actions, Â)
                           critic steps                                      one actor step
                                   └───────────── throw the rows away ─────────────────┘
```

- `gae.py`: `episode_ends`, which marks the last row of each episode however it ended, and `gae`, the backward pass.
- `actor_critic.py`: `train_actor_critic`'s `lam` sends the TD errors through `gae` before the actor's step. With `lam=0`, the default, it's one-step actor-critic.
- `run_gae.py` trains the four values of λ and scores them the way `run_actor_critic.py` does.

## How it's checked

- **The backward pass.** The table above comes out exactly, also when the TD errors are first worked out from the rewards and a critic. λ = 0 gives back the TD errors exactly. λ = 1 gives the discounted return minus V(s) for an episode that fell, and adds γ^k times the critic's value where the clock cut it off. Episodes back to back get the same grades as one at a time, so nothing crosses from one episode into the one before, and every grade matches the sum written out term by term, for several γ and λ and for a 500-push episode. Only γλ matters, not γ and λ apart. The result carries no gradient and leaves its inputs alone. An empty input gives an empty result, and a batch whose last row doesn't end an episode, or whose TD errors and ends differ in length, raises ValueError.
- **Episode ends.** The last row of every episode is marked, a cut-off episode's too, from the lengths alone.
- **Training.** With plain SGD, every actor update equals minus the gradient of `pg_loss` with the λ-weighted sums of the TD errors from the critic as it was when the batch was played. A cut-off episode followed by one that fell gets the hand-worked grades, so the sums restart at the cut-off. The time limit counted as a fall, and λ = 1 on an episode that fell, come out as worked by hand. With the actor frozen, the critic ends up identical whatever λ is, and `lam=0` changes nothing from one-step actor-critic.
- **The run script.** Every λ plays the same first batch as REINFORCE, λ is the only thing that differs from actor-critic's setting, λ = 0 trains exactly what `run_actor_critic` does, and a run repeats exactly.

## Builds on

- [Actor-critic](actor-critic.md): `Transitions`, `play_transitions`, `td_errors`, `critic_loss` and the training loop, and the run script's scoring.
- [Reward-to-go and baselines](baselines.md): the return minus V(s), the λ = 1 end of the dial.
- [TD learning](../tabular/README.md): the TD error, here added up over many steps instead of one.

## References

- Schulman, Moritz, Levine, Jordan & Abbeel (2016), *High-Dimensional Continuous Control Using Generalized Advantage Estimation*: GAE, with λ as a dial between bias and variance in the policy gradient.
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd edition, chapters 7 and 12: n-step returns, the λ-return and TD(λ).
- Schulman, Wolski, Dhariwal, Radford & Klimov (2017), *Proximal Policy Optimization Algorithms*: computes its advantages with GAE.
