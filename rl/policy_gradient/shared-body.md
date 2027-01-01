# One network for actor and critic

[Actor-critic](actor-critic.md) and [generalized advantage estimation](gae.md) train two separate networks: an actor that picks pushes and a critic that values states, each with its own optimizer. Here they become one network. A shared body turns the observation into features, a policy head turns those into two logits, and a value head turns them into V(s). One loss with two terms trains all of it with a single `backward()`.

Sharing saves a network and lets each part learn from features the other one needed. The catch is the number of steps. With two networks, the critic took 20 steps per batch and the actor took 1. With one network there's no clean way to keep that split, and the three settings here try the three ways round it.

## The idea

**One loss, one backward().**

L = L_actor + c × L_critic

L_actor is the policy-gradient loss with the GAE grades as weights, and L_critic is the mean of (V(s) − y)² with y = r + γ V(s′), as before. `backward()` adds up gradients wherever the two terms meet:

- the policy head hears only the actor's term;
- the value head hears only the critic's term, times c;
- the body hears both, added up.

So c sets the mix inside the body. If it's too big, the body mostly learns what the critic needs; if it's too small, the critic can barely shape the features it reads. Adam scales each weight's step by that weight's own recent gradients, which takes care of each head on its own, but not of the mix in the body, where both terms land on the same weights. Here c = 0.5. The grades and the critic's target stay constants, as with two networks, so the actor's term can't move the critic through the grades and the critic's term can't chase its own target.

**Why one network can't split the steps.** The actor takes one step per batch because the batch was played by the policy as it was. After a step the policy has changed, the batch describes an older player, and more steps on the same grades push further than they should. The critic is plain regression, so it can take many steps on the same batch, and it needs them: with one critic step per batch, [one-step actor-critic](actor-critic.md) stayed far too hopeful, praised every push, and collapsed on every seed. With a shared body:

- **Steps on the critic's term alone** still move the body. The policy head isn't touched, but it reads the body, so the policy changes with no grade behind the change.
- **Steps on the combined loss** give the actor as many steps as the critic.

The three settings:

| Setting | Steps per batch on the combined loss | Steps on the critic's term alone | Actor's steps | Critic's steps |
|---|---|---|---|---|
| one combined step | 1 | 0 | 1 | 1 |
| combined + 19 critic-only | 1 | 19 | 1, plus 19 moves of the body it reads | 20 |
| 20 combined steps | 20 | 0 | 20 | 20 |

**How far a batch moves the policy.** The KL divergence from the policy before to the policy after, averaged over the batch's own observations:

KL(π_old ‖ π_new) = Σ_a π_old(a) × (log π_old(a) − log π_new(a))

It's 0 when nothing changed and grows as the two policies come apart. It's measured twice per batch: once across the combined steps, and once across the critic-only steps, which is how far the policy moved with no grade behind it. By hand: from (0.5, 0.5) to (0.75, 0.25) it's 0.5 × log(0.5 / 0.75) + 0.5 × log(0.5 / 0.25) = 0.5 × log(4/3) ≈ 0.144. The other way round it's 0.75 × log(1.5) + 0.25 × log(0.5) ≈ 0.131: KL isn't symmetric, and the old policy is the one doing the weighting.

## Run it

```bash
uv run pytest rl/policy_gradient/test_shared.py rl/policy_gradient/test_run_shared.py
uv run python -m rl.policy_gradient.run_shared                              # 5 seeds of each setting
uv run python -m rl.policy_gradient.run_shared --seeds 1 --iterations 50    # quick look
uv run python -m rl.policy_gradient.run_shared --value-coef 1               # weigh the critic's term more
```

`run_shared` trains the three settings from five seeds, with everything else as in GAE's λ = 0.95 setting: γ = 0.99, λ = 0.95, 150 updates of 10 episodes, and bootstrapping from the critic at the time limit. One Adam optimizer at learning rate 0.01 holds the whole network. `TwoHeads(4, 2)` has the layers of DQN's `QNet` with a second head, so it starts from different weights than the two-network runs and plays a different first batch. The scores are printed beside the two networks at λ = 0.95, read from `results/gae_run.json`. Then it prints how far each batch moved the policy, from the combined steps and from the critic-only steps (the first update, the median of the first 20, and the median of all 150), and the critic's value of the evaluation episodes' first states, against the 99.3 a 500-step episode is worth there. Writes `results/shared_run.json`.

## What happened

One network can learn CartPole, but not as well as two, and two of the three ways of splitting the steps break it. With one combined step per batch every seed learned, more slowly and less steadily than two networks: the last 10 batches average 423 against 499.8, and the first batch averaging 475 came at updates 47 to 144, with one seed never getting there, against 22 to 30. Adding 19 steps on the critic's term alone, the split two networks used, broke four of five seeds: three were down to about 10 steps an episode by the second batch. Twenty combined steps per batch broke all five. They helped for a batch or two, and by update 3 to 5 every seed pushed the same way every time.

![Four small charts of the mean return of each batch against updates, five seeds each, for two networks at λ = 0.95, one combined step, one combined step plus 19 critic-only steps, and 20 combined steps, then three dot strips per setting: each seed's last-10-batch return, its number of batches where all 10 episodes reached 500, and its critic's value of the evaluation episodes' first states against the 99.3 a 500-step episode is worth there](img/shared-body.png)

Each setting trained `TwoHeads(4, 2)` from five seeds for 150 updates of 10 episodes (`results/shared_run.json`). The two networks are GAE's λ = 0.95 run (`results/gae_run.json`). The one network starts from different weights, so its first batches aren't the same as theirs.

| Setting | Last 10 batches (drawing) | Greedy, 20 new episodes | Seeds whose greedy play always reaches 500 | First update averaging 475 or more | Batches with all 10 episodes at 500, of 150 | Critic's value at the start |
|---|---|---|---|---|---|---|
| Two networks, λ = 0.95 | 499.8 ± 0.2 | 500.0 ± 0.0 | 5 of 5 | 22 to 30 | 105 to 123 | 99.5 ± 0.5 |
| One combined step | 422.9 ± 27.6 | 461.2 ± 32.0 | 2 of 5 | 47 to 144; never for 1 seed | 0 to 69 | 85.9 ± 8.2 |
| Combined + 19 critic-only | 116.7 ± 95.9 | 108.2 ± 98.0 | 1 of 5 | 110 for 1 seed; never for 4 | 0 to 30 | 30.0 ± 17.6 |
| 20 combined steps | 9.3 ± 0.0 | 9.3 ± 0.0 | 0 of 5 | never | 0 | 9.0 ± 0.0 |

Mean ± 1 standard error over the 5 seeds. The critic's value is its mean over the 20 evaluation episodes' first states once training is over; a 500-step episode is worth 99.3 there. The last 10 batches, seed by seed:

| Seed | Two networks | One combined step | Combined + 19 critic-only | 20 combined steps |
|---|---|---|---|---|
| 0 | 500.0 | 333.1 | 22.2 | 9.3 |
| 1 | 500.0 | 496.4 | 26.2 | 9.3 |
| 2 | 500.0 | 432.9 | 500.0 | 9.3 |
| 3 | 499.2 | 397.2 | 10.9 | 9.4 |
| 4 | 500.0 | 454.7 | 24.2 | 9.3 |

### How far each batch moved the policy

![Left: the KL divergence each update caused in the combined + 19 critic-only setting, on a log scale over 150 updates, with the critic-only steps' line above the combined step's for most of the run. Right: the mean return of the first 8 batches with 20 combined steps, where two seeds climb for two or three batches before every seed drops to about 9 steps](img/policy-shift.png)

The mean KL from the policy before a phase to the policy after it, on the batch's own observations, mean ± 1 standard error over the 5 seeds:

| Setting | Phase | First update | Median of the first 20 | Median of all 150 |
|---|---|---|---|---|
| One combined step | the combined step | 0.0038 ± 0.0011 | 0.0039 ± 0.0007 | 0.0067 ± 0.0007 |
| Combined + 19 critic-only | the combined step | 0.0038 ± 0.0011 | 0.0049 ± 0.0024 | 0.0006 ± 0.0001 |
| | the 19 critic-only steps | 0.57 ± 0.28 | 0.041 ± 0.015 | 0.016 ± 0.008 |
| 20 combined steps | the 20 combined steps | 0.027 ± 0.011 | 0.0000 | 0.0000 |

The first two settings start from the same network, play the same first batch and take the same first combined step, so their first numbers match.

- **The critic's own steps moved the policy further than the actor's step did.** On the first update, the 19 critic-only steps moved the policy by a KL of 0.57 on average (1.63, 0.57, 0.13, 0.03 and 0.49, seed by seed), against 0.004 for the combined step that carried the actor's grades, about 150 times as far. The three seeds moved 0.49 or more played their next batch at about 10 steps an episode; the two moved 0.13 and 0.03 didn't. Over the whole run, the critic-only steps moved the policy further than the combined step in 98 to 145 of the 150 updates. A value head fitting its targets pulls hard on the body it shares, and the policy head reads that body.
- **Once a seed fell, its critic learned the fall.** Four seeds ended at 11 to 26 steps an episode, with critics that value the starting states at 9 to 17, about what 10- to 20-step episodes are worth there (9.6 to 18.2). That's the same place [one-step actor-critic](actor-critic.md) got stuck with one critic step per batch: a critic that is right about a policy that pushes one way.
- **One seed got out, on this machine only.** Seed 2 of combined + 19 critic-only wandered between about 12 and 100 steps for 100 updates, then climbed from 139 to 488 between updates 106 and 110 and stayed near 500, with 30 perfect batches. The same code and seeds on a second machine matched this run's first update digit for digit. Later the runs parted, and there no seed got out: 12.4, 20.9, 48.9, 11.3 and 11.3, or 21.0 ± 7.2. One combined step ended at 351.6 ± 68.1 there, and 20 combined steps at 9.3 on every seed. The order of the three settings held on both machines; seed 2's escape didn't.
- **Reusing the batch for the actor helps, then overshoots.** On the first update, 20 combined steps moved the policy about 7 times as far as one step did, 0.027 against 0.0038. Seed 0's first three batches averaged 24, 51 and 194 steps, while the KL of updates 1 to 4 grew from 0.07 to 1.2, 6.6 and 173. Then came 61, then 10. By update 3 to 5 every seed was down to about 9 steps, pushing the same way every time, and none came back. A batch's grades say which way to move the policy, not how far. Twenty steps on the same grades keep going long after the policy has stopped being the one that played the batch, which is the problem PPO's clip is built to stop.
- **One combined step works, and this run can't say why it's slower.** Every seed learned, none fell to one push, and two played all 20 greedy episodes to 500. But three of the four seeds that reached a 475-step batch later fell below 200 (lowest 52 to 135), against one of five for two networks, and the critic ended at 86 against 99.5. Two things differ from two networks: the critic gets 1 step per batch instead of 20, and the two losses share a body. Two networks with one critic step per batch ended at 9.4 on every seed in [actor-critic](actor-critic.md), but that was with the one-step grade, λ = 0, not λ = 0.95. Telling the two apart would take two networks with one critic step at λ = 0.95, which wasn't run.

### Gotcha

Freezing the policy head doesn't freeze the policy. The critic-only steps never give the policy head a gradient, and a test checks that not one of its weights changes, yet on the first update they moved the policy about 150 times as far as the actor's own step did, and three seeds were down to about 10 steps an episode in the very next batch. The policy is the policy head applied to the body's features, so every step that moves the body moves the policy too. On a shared body, every loss is also a policy update that no grade asked for. That's why Phasic Policy Gradient, which trains a value head on the policy's network for several epochs at a time, adds a KL term to that phase to hold the policy where it was.

## How the code fits together

```
                      ┌─ policy head ─▶ logits ──play_transitions × 10──▶ rows ──td_errors, gae──▶ grades (fixed)
obs ──▶ shared body ──┤                                                    │
                      └─ value head ──▶ V(s)        combined_loss(net, rows, grades, γ, c) × steps
                                                    c × critic_loss(net.values, rows, γ)   × critic_steps
                                                    mean_kl across each phase, then throw the rows away
```

- `shared.py`: `TwoHeads`, the network, whose `logits` and `values` drop in wherever a policy network or a critic went before; `combined_loss`, the two terms in one scalar; `mean_kl`; and `train_shared`, the loop.
- `run_shared.py` trains the three settings and scores them the way `run_gae.py` does.

## How it's checked

- **The network.** Its layers are QNet's, without the last one, under two heads, and it has no other parameters. Moving a body weight changes both outputs, a policy-head weight only the logits, and a value-head weight only the values. `logits` and `values` match `forward` and drop into `play_transitions`, `td_errors` and `critic_loss`.
- **The loss.** Two hand examples with every weight 0 come out exactly: log 2 + 0.5 with V = 0, and log 2 + 0.5 × 0.76 with V = 2, where the last row fell. It equals the policy-gradient loss plus c times the critic's loss for several c. The policy head's gradient is the actor term's alone, the value head's is c times the critic term's, and the body's is the sum. The target is a constant (its gradient on V's bias matches the hand number, not the one that flows through V(s′)) and the grades get no gradient.
- **The KL.** 0 for the same policy and for logits shifted by a constant. The hand example comes out in both directions, it averages over rows, and it matches the formula for four actions.
- **Training.** With plain SGD, every iteration equals, step for step, gradient steps on the combined loss with grades from the network as it was when the batch was played, then steps on c times the critic's loss. The grades stay fixed across the steps while the critic's target is recomputed. Critic-only steps leave every policy-head weight as it was and still change the policy. Both reported KLs match the ones worked out from copies of the network, λ reaches the grades, and counting the time limit as a fall changes them. Each iteration plays with the network the previous one left, every draw comes from one generator, only the first reset is seeded, and a CartPole run repeats exactly.
- **The run script.** The three settings split the steps as named, everything else is GAE's λ = 0.95 setting with one Adam optimizer over the whole network, the network starts from the seed, and a run repeats exactly.

## Builds on

- [Actor-critic](actor-critic.md): `Transitions`, `play_transitions`, `td_targets`, `td_errors`, `critic_loss`, the training loop and the run script's scoring.
- [Generalized advantage estimation](gae.md): the grades, and the two-network runs this is set beside.
- [DQN](../dqn/README.md): `QNet`, whose layers the body and the heads are built from.

## References

- Mnih et al. (2016), *Asynchronous Methods for Deep Reinforcement Learning*: A3C, whose policy and value share every layer but the outputs.
- Schulman, Wolski, Dhariwal, Radford & Klimov (2017), *Proximal Policy Optimization Algorithms*: one objective with a policy term, a value term and an entropy term for a shared network, and several steps per batch with the policy's term clipped.
- Cobbe, Hilton, Klimov & Schulman (2021), *Phasic Policy Gradient*: a shared network has to train both parts on the same data with the same reuse, though the value function can take far more reuse than the policy, so they train the two in separate phases.
