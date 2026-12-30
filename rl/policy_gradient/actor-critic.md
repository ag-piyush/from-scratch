# Actor-critic

[Reward-to-go − V(s)](baselines.md) made REINFORCE hold on to what it learned, but every push was still graded by the reward collected from there to the end of the episode. That has two costs. Nothing can be graded until the episode is over, and the grade adds up hundreds of rewards, each one partly luck. It also turned CartPole's time limit into a failure: a perfect episode's late pushes looked bad just for coming late. Actor-critic grades each push with one real reward and the value network's guess of everything after it. The policy network is the actor, the value network is the critic, and the two are trained side by side.

## The idea

**Grade one step, then ask the critic.** In place of the reward-to-go G_t, each push gets

δ_t = r_t + γ V(s_(t+1)) − V(s_t)

- r_t is the reward the push earned, 1 per step in CartPole.
- γ is the discount, 0.99 here.
- V(s) is the critic's guess of the discounted reward to come from state s.
- s_t is the state the push was made in, and s_(t+1) the state it led to.

It's still a baseline: δ_t is a target minus V(s_t), only the target is r_t + γ V(s_(t+1)) instead of G_t. If the next state is worth more than the critic expected from this one, the push gets a positive grade and is made more likely. If it's worth less, the push is made less likely. This is the one-step TD error from tabular TD(0), now used to grade an action.

**Less noise, but only as good as the critic.** One reward and one guess vary far less than a sum of hundreds of rewards. The price is that the critic's mistakes become the actor's. A fresh critic says about 0 everywhere, so every push in the first batch gets δ ≈ 1, and that includes the last push before the pole falls. Those first updates say nothing about falling. They only make the policy more likely to repeat whatever it happened to draw. Falling only starts to cost something once the critic has learned that the states just before a fall are worth less.

**An ending and a cut-off are different.** When the pole falls, the episode is over, so nothing comes after it: V(s_(t+1)) counts as 0. When CartPole stops a balanced pole at 500 steps, the pole was still fine, and the critic's guess of what would have followed still counts. Say the critic has learned V ≈ 100 for an upright, centred pole, the most possible with γ = 0.99, since 1 / (1 − 0.99) = 100. The last push of a perfect episode then gets:

- counted as a fall: δ = 1 + 0 − 100 = −99, pushed down hard because the clock ran out;
- counted as a cut-off: δ = 1 + 0.99 × 100 − 100 = 0, neutral.

Gymnasium separates the two: `terminated` means the environment says the episode is over, and `truncated` means it was cut off. `play_transitions` keeps the observation a cut-off episode stopped on, because the critic needs it.

**The critic learns from its own guesses.** Its loss is the mean of (V(s_t) − y_t)², with y_t = r_t + γ V(s_(t+1)): tabular TD(0) with a network in place of the table. The target is the critic's own output, but it's treated as a constant. If the gradient also flowed through V(s_(t+1)), each step would drag the target towards the guess as well as the guess towards the target. Each of the critic's steps on a batch recomputes the targets from the critic as it is at that step.

**By hand.** γ = 0.9 and a critic that says V(s) = 2, 3 and 4 in three states:

| | r | V(s) | what came next | y | δ |
|---|---|---|---|---|---|
| The episode goes on | 1 | 2 | V(s′) = 3 | 1 + 0.9 × 3 = 3.7 | 1.7 |
| The pole fell | 1 | 3 | the end | 1 | −2 |
| Cut off by the clock | 1 | 4 | V(s′) = 10 | 1 + 0.9 × 10 = 10 | 6 |

**Two networks, two optimizers.** A gradient can go where it shouldn't in three places:

- δ, used as the actor's weights, must carry no gradient, or the actor's loss would also train the critic. `pg_loss` already detaches its weights.
- The critic's target y must carry no gradient, as above.
- Each optimizer must hold only its own network's parameters.

**One iteration.** Play 10 episodes with the actor as it is, and grade every push with the critic as it is before it learns from them. Make one actor step on `pg_loss` with the δ's as the weights, then `critic_steps` critic steps on the TD loss, and throw the episodes away.

## Run it

```bash
uv run pytest rl/policy_gradient/test_actor_critic.py rl/policy_gradient/test_run_actor_critic.py
uv run python -m rl.policy_gradient.run_actor_critic                             # 5 seeds of each setting
uv run python -m rl.policy_gradient.run_actor_critic --seeds 1 --iterations 50   # quick look
```

`run_actor_critic` trains three settings from the same five seeds as [REINFORCE](README.md) and [reward-to-go − V(s)](baselines.md), so from the same starting policy and the same first batch:

| Setting | Critic steps per batch | A cut-off episode's last push |
|---|---|---|
| actor-critic | 20 | bootstraps from V of the state it stopped in |
| time limit counted as a fall | 20 | graded as if the pole fell there |
| one critic step per batch | 1 | bootstraps from V of the state it stopped in |

Each makes 150 updates of 10 episodes, with Adam at learning rate 0.01 for the actor and for the critic, and γ = 0.99. The scores are printed beside reward-to-go − V(s)'s. Then, for each setting, it prints the mean δ of the first 50 pushes, the last 50 pushes and the very last push of every episode that lasted the full 500 steps, and the critic's value of the evaluation episodes' first states after training. A 500-step episode is worth (1 − 0.99^500) / (1 − 0.99) = 99.3 there. Writes `results/actor_critic_run.json`.

## How the code fits together

```
actor ──play_transitions × 10──▶ rows: obs, actions, rewards, next_obs, terminated
                                    │
                         td_errors, with the critic as it is
                                    │
              ┌─────────────────────┴──────────────────────┐
   pg_loss(actor(obs), actions, δ)            critic_loss(critic, rows) × critic_steps
         one actor step                             critic steps
              └─────────────────────┬──────────────────────┘
                     throw the rows away, play a fresh batch
```

- `actor_critic.py`: `Transitions` (one row per step: the observation, the action, the reward, the observation it led to, and whether the episode ended there), `play_transitions`, `td_targets`, `td_errors`, `critic_loss`, and `train_actor_critic`, the loop that ties them together.
- `run_actor_critic.py` trains the three settings above and scores each the way `run_reinforce.py` does: the mean return of the last 10 batches, still drawing actions, and greedy play on 20 episodes it never trained on.

## How it's checked

- **Recording.** A scripted environment's observations say which episode and step they come from, so the tests check that each row's next observation is the one its action led to, that only a step where the environment said terminated is marked as an ending, and that a cut-off episode is marked nowhere and keeps the observation it stopped on. Every observation is stored as a copy. On CartPole, `play_transitions` draws exactly the actions, observations and rewards `play_episode` does from the same seeds, and an episode limited to 5 steps ends unmarked.
- **Targets and grades.** The table above comes out exactly. A critic that says 0 everywhere grades every push by its reward alone, the last push before a fall included. The next state of a step where the pole fell is never read. Nothing is recorded for autograd.
- **The critic's loss.** Its value matches the table: (2 − 3.7)², (3 − 1)² and (4 − 10)² average 14.30. Its gradient on V(s) = w × s is −14.27, the gradient with the target held constant. Letting it flow through V(s′) as well would give +24.79.
- **Training.** With plain SGD on both networks, every actor update equals minus the gradient of `pg_loss` with the δ's from the critic as it was when the batch was played. The critic takes exactly `critic_steps` steps, each with its targets recomputed. With no critic steps, the critic is untouched and has no gradient at all. Each optimizer moves only its own network. A cut-off episode's last push bootstraps by default and is graded as a fall with `bootstrap_at_time_limit=False`, and the switch changes nothing for episodes that ended by falling. The discount is 0.99 by default. With the actor frozen, every draw matches REINFORCE's from the same seed, so all draws come from one generator, and only the run's first reset is seeded.
- **The run script.** Every setting plays the same first batch as REINFORCE, a run repeats exactly, and the grades at the two ends of full-length episodes are picked out of the batch correctly.

## Builds on

- [REINFORCE](README.md): `sample_action`, `play_episode`'s way of playing, `pg_loss`, and the run script's scoring.
- [Reward-to-go and baselines](baselines.md): V(s) as a baseline, and the time-limit gotcha this fixes.
- [TD learning](../tabular/README.md): the one-step TD error and the TD(0) update, here with a network.
- [DQN](../dqn/README.md): `QNet`, for the actor and the critic, and the same split between `terminated` and the time limit in its TD target.

## References

- Barto, Sutton & Anderson (1983), *Neuronlike adaptive elements that can solve difficult learning control problems*: an actor and a critic learning to balance a pole on a cart.
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd edition, section 13.5: one-step actor-critic.
- Konda & Tsitsiklis (2000), *Actor-critic algorithms*: when an actor trained on a learned critic's grades converges.
- Mnih et al. (2016), *Asynchronous methods for deep reinforcement learning*: A3C, an actor and critic sharing a network and grading pushes with an advantage estimate.
- Pardo, Tavakoli, Levdik & Kormushev (2018), *Time Limits in Reinforcement Learning*: bootstrapping through a time limit instead of treating it as an ending.
