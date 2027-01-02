# Policy gradients

[Behaviour cloning](../behaviour_cloning/README.md) trained a network to choose actions by copying an expert: cross-entropy against the expert's action at every step. Policy gradient methods train the same kind of network with no expert at all. The network plays by itself, drawing each action at random from its own probabilities, and the only feedback is the reward. After a batch of episodes, every action it took is made more likely in proportion to the reward its episode collected: actions from good episodes get pushed up hard, actions from poor ones barely move. Over many batches, the actions that tend to come before high returns win out.

That's REINFORCE (Williams, 1992), the simplest policy gradient method, here on CartPole. Its loss is behaviour cloning's cross-entropy with one change: each row is weighted by the return of the episode it came from, instead of by 1. The policy gradient theorem says why that weighting is the right one: on episodes drawn from the current policy, the gradient of this loss points, on average, straight uphill on the expected return. [Reward-to-go and baselines](baselines.md) takes noise out of those updates without changing where they point on average. [Actor-critic](actor-critic.md) grades each push one step ahead instead, with one real reward and a learned value of the state it led to. [Generalized advantage estimation](gae.md) slides between the two grades with one number, λ. [One network for actor and critic](shared-body.md) puts the two on a shared body and trains them with one loss. [Freezing part of a network](freezing.md) stops the body learning and checks that it really stopped.

## The idea

```
policy network ──sample_action──▶ play_episode, a batch of them ──▶ episodes: obs, actions, rewards
      ▲                                                                        │
      │                                                                  return_weights
      │                                                                        │
      └──── one optimizer step ◀──── pg_loss(logits, actions, weights) ◀────────┘
            then the episodes are thrown away and a fresh batch is played
```

- **Draw, don't pick.** `sample_action` turns the network's two outputs (logits) into probabilities with a softmax and draws an action at random. The draws are how the policy explores: an action it gives 0.3 still gets tried about 3 times in 10, so its effect can show up in the returns. DQN explored with ε-greedy on top of its Q-values; here the policy's own probabilities do the exploring.
- **Play.** `play_episode` records every step: the observation, the action drawn from it, and the reward the environment paid for that action.
- **Weight.** `return_weights` gives every step of an episode the same weight: the episode's total reward. In CartPole that's the episode's length, so each action in a 200-step episode weighs 200 and each action in a 15-step episode weighs 15.
- **The loss.** `pg_loss` is −mean(weight × log π(action | observation)). With every weight 1 it's exactly the cross-entropy behaviour cloning trains with; the weight decides how hard each action is pushed. The gradient of log π with respect to the logits is onehot(action) − π, so a step raises the taken action's logit, lowers the others, and scales both by the weight.
- **One step, then throw the batch away.** The theorem is about episodes drawn from the current policy. After one update the policy has changed, so the old episodes are no longer its samples, and `train_reinforce` plays a fresh batch.
- **The loss isn't a score.** A regression loss falls as the model improves; this one needn't, because the weights grow as the episodes get longer. Watch the returns instead.

### One update by hand

One state, two actions, logits z = (0, 0), so π = (0.5, 0.5). Episode A pushed left and returned 10; episode B pushed right and returned 2.

- The loss over the two rows: −(10 log 0.5 + 2 log 0.5) / 2 = 6 log 2 ≈ 4.16.
- Row A's gradient on z: −10 × ((1, 0) − (0.5, 0.5)) / 2 = (−2.5, +2.5). Row B's: −2 × ((0, 1) − (0.5, 0.5)) / 2 = (+0.5, −0.5). Together: (−2, +2).
- One gradient-descent step with learning rate 0.1 moves z to (0.2, −0.2), so π(left) goes from 0.5 to 0.599.

Both episodes pushed their own action up; left wins only because its episode returned more. With two actions, raising one logit and lowering the other is the same move seen from both sides.

## Run it

```bash
uv run pytest rl/policy_gradient                                            # all tests
uv run python -m rl.policy_gradient.run_reinforce                           # 5 seeds, 150 iterations of 10 episodes
uv run python -m rl.policy_gradient.run_reinforce --seeds 1 --iterations 50 # quick look
uv run python -m rl.policy_gradient.run_reinforce --batch 20                # 20 episodes per update
uv run python -m rl.policy_gradient.run_reinforce --live                    # same, watched in your browser
```

## What happened

REINFORCE learns to balance the pole from its own trials, with no expert and no Q-values, but not reliably, and it doesn't hold on to what it learns. After 1,500 episodes each, one seed plays all 20 of its evaluation episodes to the full 500 steps by always taking its likelier push. Another never averaged more than 100 steps in a batch. A third kept the pole up for all 500 steps in every episode of five batches in a row, and ten updates later its batches averaged about 100, where they stayed.

![Five small charts, one per seed, of the mean return of each batch against episodes played, beside DQN's curve over its 300 episodes, and a bar chart of each seed's last-10-batch return next to its greedy score](img/reinforce.png)

Each seed trained for 150 updates of 10 episodes, with Adam at learning rate 0.01 (`results/reinforce_run.json`):

| Seed | Last 10 batches (drawing) | Greedy, 20 new episodes | Greedy episodes that reach 500 | Best batch | Steps played |
|---|---|---|---|---|---|
| 0 | 101.4 | 103.7 | 0 of 20 | 500, updates 124 to 128 | 214,429 |
| 1 | 36.5 | 31.9 | 0 of 20 | 100, update 80 | 80,891 |
| 2 | 250.1 | 407.7 | 9 of 20 | 420, update 84 | 211,901 |
| 3 | 363.7 | 500.0 | 20 of 20 | 500, update 103 | 348,540 |
| 4 | 119.5 | 121.8 | 0 of 20 | 309, update 74 | 108,547 |

Over the five seeds: last 10 batches 174.2 ± 58.7, greedy 233.0 ± 92.6 (mean ± 1 standard error). A policy that pushes at random lasts about 22 steps.

- **It learns from the score alone.** Every seed starts near 22 steps and ends above it, and seed 3 ends up playing perfectly when it takes its likelier push.
- **It doesn't keep what it learns.** Seed 0's batches at updates 124 to 128 were perfect, all 50 episodes at 500; by update 137 they averaged 120, and they stayed around 100 to the end. Seed 2 climbed to 420 at update 84 and fell to 20 by update 99 before climbing back to about 300. Seed 4 reached 309 at update 74, then sat between 32 and 47 for some 40 updates. [Reward-to-go and baselines](baselines.md) fixes this: with a learned value of the state subtracted from every weight, all five seeds reach 500 within 30 updates and hold it.
- **Drawing costs points once it has learned something.** Taking its likelier push every time beats drawing for seed 2 (408 against 250) and seed 3 (500 against 364). Where it learned little, seeds 0, 1 and 4, the two scores are about the same.
- **It needs far more play than DQN.** Its 1,500 episodes per seed are 81,000 to 349,000 steps, for an average of 174. DQN with a target network averaged 448 over its last 50 episodes after 300 episodes, 42,000 to 60,000 steps. REINFORCE uses each episode for one update and drops it, while DQN's replay buffer reuses every step many times. In updates it's the other way round: REINFORCE made 150, DQN about 50,000.

### Gotcha

Same code, same seeds, two machines, two different results. The run above was on a Mac. On a Linux machine, the same code with the same seeds matched it exactly for the first 46 to 73 updates of every seed, and for all 150 of seed 1. Then a single episode came out one step different (seed 4 at update 74: 438 steps on one machine, 439 on the other), and from there each run went its own way:

| Seed | Last 10 batches, Mac | Last 10 batches, Linux |
|---|---|---|
| 0 | 101.4 | 215.8 |
| 1 | 36.5 | 36.5 |
| 2 | 250.1 | 49.5 |
| 3 | 363.7 | 470.8 |
| 4 | 119.5 | 500.0 |
| Mean ± 1 SE | 174.2 ± 58.7 | 254.5 ± 99.5 |

Seed 4 holds the pole for 500 steps on one machine and 120 on the other. Nothing differs but the machine, so the difference can only be rounding in the last bits of the arithmetic. It's enough here because every update is a big, noisy step, and the next batch is played by whatever policy that step leaves. One seed says almost nothing about how well REINFORCE works, and even the five-seed mean moved from 174 to 254.

## Watching it

![The live view at the end of a five-seed run: seed 4's policy balancing the pole, the strip of its chance of pushing right at every step, the learning curves next to DQN's, how sure the policy is after each update, and drawing against greedy per seed](img/live.png)

*The page at the end of a run on the Linux machine from the gotcha, so its curves and bars are that run's, not the table's. The replay is seed 4 after 140 updates, 18 steps into an episode it plays to 500. Its chance of pushing right flips between nearly 0 and nearly 1 almost every step, which is how it balances, and it drew its less likely push at 57 of the 500 steps.*

`--live` opens a page in your browser (http://127.0.0.1:8765/) that fills in as the policy trains:

- **The policy playing.** Every 10 updates (`--every N` to change it), one episode of the policy as it is right then, drawing its actions the way it does in training, always from the same starting position, so the episodes can be compared. Under the cart, a strip shows the chance it gave pushing right at every step, and dots mark the push it drew: its likelier push, or the less likely one, which is how it explores. Early on the line sits near the middle, a coin flip; as training goes on it moves towards the top and bottom.
- **The learning curve, next to DQN's.** Each seed's mean return per batch, drawn beside [DQN](../dqn/README.md)'s five seeds with the target network refreshed every 100 updates (read from `rl/dqn/results/target_every100_300ep.json`). Along the bottom, pick episodes, environment steps or updates. DQN makes one update per environment step once its buffer holds 1,000 transitions, about 50,000 in its 300 episodes; REINFORCE makes one per batch of 10 episodes, 150 in all, so the updates view uses a log scale.
- **How sure it is overall.** After every update, the average chance the policy gives its likelier push on the states it just trained on: 0.5 is a coin flip, 1 is certain.
- **Drawing vs greedy.** For each seed once it finishes: the mean return of its last 10 batches, drawing its actions, next to its greedy score on 20 episodes it never trained on.

Watching changes nothing: the replays use their own environment and their own random generator, and `test_run_reinforce.py` checks that every return and the greedy scores come out identical with and without the page.

## How the code fits together

```
QNet (logits) → play_episode × 10 → return_weights → pg_loss → Adam step → repeat with fresh episodes
                                                                         → greedy play on 20 unseen episodes
```

**The data.**

- **Input:** CartPole's observation: cart position, cart velocity, pole angle, pole angular velocity.
- **Output:** two logits, one per action (push left, push right). The network has the same shape as DQN's Q-network and behaviour cloning's copy.
- **Feedback:** the reward, 1 per step until the pole falls or the cart leaves the track, at most 500.
- **Batch:** every step of 10 freshly played episodes, used for one update and then dropped.

**The files.**

- `reinforce.py`: `Episode` (one episode's observations, actions and rewards), `sample_action`, `play_episode`, `return_weights`, `pg_loss` and `train_reinforce`, the loop that ties them together. `reward_to_go_weights` and `train_reinforce`'s `baseline` belong to [Reward-to-go and baselines](baselines.md), as do `baselines.py` and `run_baselines.py`. `actor_critic.py` and `run_actor_critic.py` belong to [Actor-critic](actor-critic.md). `gae.py`, `run_gae.py` and `train_actor_critic`'s `lam` belong to [Generalized advantage estimation](gae.md). `shared.py` and `run_shared.py` belong to [One network for actor and critic](shared-body.md). `freeze.py` and `run_freeze.py` belong to [Freezing part of a network](freezing.md).
- `reinforce.py`: `Episode` (one episode's observations, actions and rewards), `sample_action`, `play_episode`, `return_weights`, `pg_loss` and `train_reinforce`, the loop that ties them together. `reward_to_go_weights` and `train_reinforce`'s `baseline` belong to [Reward-to-go and baselines](baselines.md), as do `baselines.py` and `run_baselines.py`. `actor_critic.py` and `run_actor_critic.py` belong to [Actor-critic](actor-critic.md). `gae.py`, `run_gae.py` and `train_actor_critic`'s `lam` belong to [Generalized advantage estimation](gae.md). `shared.py`, `run_shared.py` and `viz.py` belong to [One network for actor and critic](shared-body.md), whose updates can be stepped through in [nnviz](shared-body.md#watching-it).
- `run_reinforce.py` trains one policy per seed with Adam at learning rate 0.01, for 150 iterations of 10 episodes, then scores it two ways: the mean return of its last 10 batches, still drawing its actions as it trained, and greedy play (always its most likely action) on 20 episodes it never trained on. Writes `results/reinforce_run.json`. `playback` plays the episodes the live view replays; `--live` sends them, with every batch's returns, to `live.html`, served through DQN's `live.py`.

## How it's checked

- **Sampling.** Over thousands of draws the actions come up at the softmax's probabilities; a near-certain logit is always followed; the same generator seed repeats the same draws; and torch's global random state is never used.
- **Playing.** A scripted environment's observations say which episode and step they come from, so the tests check that every action sits next to the observation it was drawn from and every reward next to the action it paid for, that an episode ends on truncation as well as termination, that only the given seed goes to the reset, and that each observation is stored as a copy.
- **The loss.** With every weight 1 it equals `F.cross_entropy`. It averages over rows rather than summing, sends no gradient into the weights, and pushes the taken action down when the weight is negative. The update by hand above comes out exactly: gradient (−2, +2), logits (0.2, −0.2).
- **Training.** With plain SGD, every update equals minus the gradient of the loss over that iteration's episodes alone, at the weights they were played with. There's one update per iteration, each iteration's episodes come from the weights the previous update left, every draw of the run comes from one generator, and only the run's first reset is seeded.
- **The run script.** Watching changes nothing: every batch's returns and the greedy scores are identical with and without the live view. The page gets one event per update and a replay every few updates and after the last one, and a replay repeats exactly from the same start without touching torch's global random state.

## Builds on

- [DQN](../dqn/README.md): `QNet`, the network, and the live-view server; its results file is the comparison on the live page.
- [Behaviour cloning](../behaviour_cloning/README.md), as an idea: the same network and the same cross-entropy, with the expert's labels replaced by the policy's own actions and a weight on every row.

## References

- Williams (1992), *Simple statistical gradient-following algorithms for connectionist reinforcement learning*: REINFORCE.
- Sutton, McAllester, Singh & Mansour (2000), *Policy gradient methods for reinforcement learning with function approximation*: the policy gradient theorem.
- OpenAI Spinning Up, *Part 3: Intro to Policy Optimization*: the same result derived step by step.
