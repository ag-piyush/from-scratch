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
