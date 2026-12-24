# DQN

Q-learning keeps a table with one number for every state and action: how much reward that action leads to from that state, its Q-value. A table works when there are a few dozen states. CartPole has no such list. A cart on a track has to keep a pole balanced upright by pushing left or right, and its state is four continuous numbers (cart position, cart speed, pole angle, how fast the pole is tipping), so there is no table to fill in. DQN (Deep Q-Network) replaces the table with a small neural network: the state goes in, and one Q-value per action comes out.

Swapping in a network is not enough on its own, and this folder shows why by adding one piece at a time. First a naive version that learns from each step the moment it happens (online). Then one that stores past steps and learns from random batches of them (a replay buffer). Then one that builds its learning targets from a frozen copy of the network, refreshed every so often (a target network).

An episode ends when the pole tips too far or the cart runs off the track, or after 500 steps, so 500 is a perfect score. Every run here is 5 seeds × 300 episodes unless it says otherwise.

![The live view at the end of a run: seed 2's greedy agent drops the pole in 9 steps before training and balances it for all 500 steps after 300 episodes, above every seed's learning curve](img/live.gif)

*`python -m rl.dqn.run_target --target-every 100 --live` at the end of its run. Seed 2's greedy agent drops the pole in 9 steps before training; after 300 episodes it holds it for all 500 (shown at 2.5× speed). Below, each seed's return over its 300 episodes (10-episode average), seed 2 in orange.*

## The idea

- **The Q-network:** state in, one Q-value per action out. It plays ε-greedy: the action with the highest Q-value, except a random one with probability ε, so it keeps exploring.
- **The TD target:** the label for Q(s, a) is the reward plus γ times the best Q-value of the next state, or just the reward if the episode ended there.
- **The loss:** half the mean squared error between Q(s, a) and that label. It's a semi-gradient regression: the label is treated as a fixed number, so no gradient flows through it.
- **Online training:** one update per environment step, on a batch of one: the step that just happened.
- **Replay buffer (`replay.py`):** every step goes into a store, and each update trains on a random minibatch drawn from it, so consecutive, nearly identical steps no longer arrive one after another.
- **Target network (`target.py`):** a frozen copy of the Q-network computes the TD target, and is refreshed from the online network every C updates, so the labels stop moving with every update.

## Run it

```bash
uv run pytest rl/dqn                                  # all DQN tests
uv run python -m rl.dqn.run_online                    # naive online DQN, 5 seeds x 300 episodes
uv run python -m rl.dqn.run_online --live             # same, watched live in your browser (WebGL)
uv run python -m rl.dqn.run_online --seeds 1 --trace  # step through training steps in nnviz (seed 0, every 500 env steps)
uv run python -m rl.dqn.run_replay                    # with a replay buffer
uv run python -m rl.dqn.run_target                    # with a replay buffer and a target network (refresh every 500 updates)
uv run python -m rl.dqn.run_target --target-every 100 # refresh the target every 100 updates
uv run python -m rl.dqn.run_replay --seeds 1 --trace  # same with the replay buffer, plus a Sample stage for the replayed transition
uv run python -m rl.dqn.run_target --seeds 1 --trace  # same with the target network: Target runs through the frozen copy (every 499 steps)
```

Every run also writes its results (`results/online_run.json`, `replay_run.json`, `target_run.json`), which you can replay later on the visual notes page ("Watch the trained agent"). The saved target-network runs are renamed by setting: `target_every500_300ep.json`, `target_every100_300ep.json`, `target_every500_600ep.json`.

## What happened

Each piece helped, except a target network that refreshes too rarely. Online DQN learns and then collapses. A replay buffer roughly triples its score, and a target network refreshed every 100 updates does best of all, with every seed reaching 500. Refreshed every 500 updates, the target network does worse than having none, within 300 episodes.

Naive online DQN first (no replay, no target network): CartPole-v1, 5 seeds × 300 episodes, Adam 1e-3, γ 0.99, ε 1 → 0.05 over 10k steps. Last-50 training return per seed: 165, 135, 112, 70, 67, mean 109.5 ± 16.8 (1 SE). Unstable, as predicted: seed 3 hit 500 nine times between episodes 205 and 250, then collapsed to ~60–70; seed 0 averaged 330+ in its last training episodes but its final greedy test game lasted 10 steps. No seed holds 500. This is the baseline for the replay buffer and the target network.

Same seeds and settings, adding one piece at a time (replay: buffer 50,000, batch 64, learning starts at 1,000 steps; target network refreshed every C updates):

| | episodes | last-50 return per seed | mean ± 1 SE |
|---|---|---|---|
| online | 300 | 165, 135, 112, 70, 67 | 109.5 ± 16.8 |
| replay buffer | 300 | 352, 320, 317, 353, 252 | 318.9 ± 16.5 |
| replay + target, C = 500 | 300 | 139, 126, 120, 167, 148 | 140.2 ± 7.4 |
| replay + target, C = 500 | 600 | 436, 238, 281, 466, 394 | 363.1 ± 39.6 |
| replay + target, C = 100 | 300 | 377, 423, 494, 454, 491 | 447.5 ± 19.6 |

- **Replay** roughly triples the online score: every seed reaches 500, but late dips remain (seed 4 fell from 450 to 177).
- **Target network, C = 500,** makes things worse within 300 episodes: learning starts later, no seed reaches 500, and every final greedy test ends with the cart leaving the track. The labels stay stale for 500 updates, so value spreads back slowly. Given 600 episodes the same agent climbs to 363 (runs are deterministic by seed, so its first 300 episodes are exactly the 300-episode run), but its first 500 comes at episode 362 to 472 and the spread between seeds doubles.
- **Target network, C = 100,** is the best of all: every seed reaches 500 between episodes 147 and 246, seeds 2 and 4 hold 500 in 47 of their last 50 episodes, and 3 of 5 final greedy tests last the full 500 steps.

### Gotcha

`~terminated` to mask the bootstrap only works on bool tensors; a float `terminated` raises a TypeError, so the mask is written `1 - terminated.float()`, which works for both. And without `torch.no_grad()` on the target, the hand example shows the label chasing the prediction: one step pulls the target from 3.7 down to 2.323, below the new prediction of 2.85. With the target network, a refresh period that is too long looks like a bug (C = 500 learned slower than no target network at all) but is a hyperparameter: same code, C = 100, best result.

## Watching it

**Live view.** `--live` serves a local page (`live.html`, via `live.py`, standard library only) at http://127.0.0.1:8765/ and replays a greedy episode every 25 episodes. If the port is busy it moves to the next free one.

**Stepping through one update.** `--trace` writes `runs/dqn_online_seed0.jsonl` and opens the nnviz viewer at http://127.0.0.1:8766/, which fills in as training runs: six stages per recorded step (Act, Env step, Target, Loss, Backprop, Update). What each stage shows is set in `viz.py`; tracing doesn't change training (`test_viz.py` checks the returns and weights are identical with and without it). Reopen a finished trace with `uv run python -m nnviz runs/dqn_online_seed0.jsonl` (with replay: `runs/dqn_replay_seed0.jsonl`; with the target network: `runs/dqn_target_seed0.jsonl`).

- With replay, the update trains on a random minibatch, so the screen follows one replayed transition (row 1 of 64, with how long ago it was stored); Backprop shows that transition's gradient, while the optimizer gets the batch mean.
- With the target network, Target draws the frozen copy instead of the online network, and its panel shows how many updates have passed since the last refresh and how far the online weights have moved from the copy (‖θ − θ⁻‖ / ‖θ‖); Update shows the label y staying where it was across the step, except on the update that refreshes the copy.
- A traced run saves its results JSON to `runs/` rather than `results/`, so a quick look never overwrites a full run.

![Online DQN, Backprop stage at env step 20,000](img/online-backprop.png)

*Online DQN, seed 0, env step 20,000, Backprop: the gradient starts at Q(s, left), the action taken, and spreads back through every unit that was on. Q(s, right) gets none.*

![Online DQN, Update stage at the same step](img/online-update.png)

*Online DQN, the same step, Update: Q(s, left) and its label y, before and after Adam's step.*

![DQN with replay, Sample stage](img/replay-sample.png)

*With replay, Sample: the update trains on one row of a random batch of 64, here a transition stored 11,017 steps earlier.*

![DQN with a target network, Target stage](img/target-network.png)

*With a target network (C = 100), Target: the frozen copy scores s′, 61 updates after its last refresh. Its best value is 36.27 where the online network would give 36.16, and the label y is built from the copy's.*

## How the code fits together

```
env step → (s, a, r, s′, terminated) → [replay buffer → random minibatch] → TD target (online net, or the frozen copy) → loss → one update
```

- `q_net.py`: `QNet`, the Q-network.
- `dqn.py`: `q_taken` picks out Q(s, a) for the actions taken, `td_target` builds the label, `dqn_loss` puts them together (with an optional `target_net`), and `epsilon_greedy` chooses actions.
- `train.py`: `train_online`, the naive loop, and `linear_epsilon`, the ε schedule.
- `replay.py`: `ReplayBuffer` and `train_replay`.
- `target.py`: `TargetNetwork`, the frozen copy that refreshes every C updates, and `train_target`.
- `run_online.py`, `run_replay.py`, `run_target.py`: run 5 seeds and summarise the returns; `--live` and `--trace` as above.
- `live.py` and `live.html`: the live view. `viz.py`: what nnviz shows for each stage.

## How it's checked

The core is checked against a hand-worked toy example: a linear Q with Q(s, L) = s + 2 and Q(s, R) = −s + 2, transition (0, R, 1, +1), γ = 0.9. Target 3.7, loss 1.445, one SGD step (lr 0.5) moves only b_R, 2 → 2.85, and the whole R line lifts to 3.85 / 2.85 / 1.85; from s = 0.5 the step moves two knobs, w_R → −0.45 and b_R → 3.1.

The tests also check: zero gradient on the knobs inside the frozen target, terminal transitions give y = r, the loss is the batch mean, gradients reach every QNet layer, and ε-greedy action frequencies. For the target network: in the same toy example with a target copy whose b_L is 3, the label comes from the copy (y = 4.6, loss 3.38) and no gradient reaches it; the copy shares no tensors with the online network, refreshes exactly on every C-th update, and never writes back.

## Builds on

The idea of [Q-learning](../tabular/README.md#sarsa-vs-q-learning-vs-expected-sarsa-cliff-walking), with a network in place of the table (no code is shared), and [nnviz](../../nnviz/README.md) for `--trace`.

## References

Mnih et al. 2015, "Human-level control through deep reinforcement learning" (Nature); visual notes: https://claude.ai/artifact/CD5WguJusESPuaDLuBKYHq
