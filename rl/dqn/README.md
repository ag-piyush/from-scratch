# DQN

**What it is:** Deep Q-Network, Q-learning with a neural network in place of the Q table: the Q-network (state in, one Q-value per action out), the TD target, the semi-gradient regression loss, ε-greedy action selection, a naive online training loop on CartPole (one update per env step, batch of one), training from a replay buffer (`replay.py`), and a target network (`target.py`): a frozen copy of the Q-network that computes the TD target and is refreshed from the online network every C updates.

![The live view at the end of a run: seed 2's greedy agent drops the pole in 9 steps before training and balances it for all 500 steps after 300 episodes, above every seed's learning curve](img/live.gif)

*`python -m rl.dqn.run_target --target-every 100 --live` at the end of its run. Seed 2's greedy agent drops the pole in 9 steps before training; after 300 episodes it holds it for all 500 (shown at 2.5× speed). Below, each seed's return over its 300 episodes (10-episode average), seed 2 in orange.*

**Checked against:** a hand-worked toy example: a linear Q with Q(s, L) = s + 2 and Q(s, R) = −s + 2, transition (0, R, 1, +1), γ = 0.9. Target 3.7, loss 1.445, one SGD step (lr 0.5) moves only b_R, 2 → 2.85, and the whole R line lifts to 3.85 / 2.85 / 1.85; from s = 0.5 the step moves two knobs, w_R → −0.45 and b_R → 3.1. Plus: zero gradient on the knobs inside the frozen target, terminal transitions give y = r, loss is the batch mean, gradients reach every QNet layer, ε-greedy action frequencies. For the target network: in the same toy example with a target copy whose b_L is 3, the label comes from the copy (y = 4.6, loss 3.38) and no gradient reaches it; the copy shares no tensors with the online network, refreshes exactly on every C-th update, and never writes back.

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

`--trace` writes `runs/dqn_online_seed0.jsonl` and opens the nnviz viewer at http://127.0.0.1:8766/, which fills in as training runs: six stages per recorded step (Act, Env step, Target, Loss, Backprop, Update). What each stage shows is set in `viz.py`; tracing doesn't change training (`test_viz.py` checks the returns and weights are identical with and without it). Reopen a finished trace with `uv run python -m nnviz runs/dqn_online_seed0.jsonl` (with replay: `runs/dqn_replay_seed0.jsonl`; with the target network: `runs/dqn_target_seed0.jsonl`). With replay, the update trains on a random minibatch, so the screen follows one replayed transition (row 1 of 64, with how long ago it was stored); Backprop shows that transition's gradient, while the optimizer gets the batch mean. With the target network, Target draws the frozen copy instead of the online network, and its panel shows how many updates have passed since the last refresh and how far the online weights have moved from the copy (‖θ − θ⁻‖ / ‖θ‖); Update shows the label y staying where it was across the step, except on the update that refreshes the copy. A traced run saves its results JSON to `runs/` rather than `results/`, so a quick look never overwrites a full run.

![Online DQN, Backprop stage at env step 20,000](img/online-backprop.png)

*Online DQN, seed 0, env step 20,000, Backprop: the gradient starts at Q(s, left), the action taken, and spreads back through every unit that was on. Q(s, right) gets none.*

![Online DQN, Update stage at the same step](img/online-update.png)

*Online DQN, the same step, Update: Q(s, left) and its label y, before and after Adam's step.*

![DQN with replay, Sample stage](img/replay-sample.png)

*With replay, Sample: the update trains on one row of a random batch of 64, here a transition stored 11,017 steps earlier.*

![DQN with a target network, Target stage](img/target-network.png)

*With a target network (C = 100), Target: the frozen copy scores s′, 61 updates after its last refresh. Its best value is 36.27 where the online network would give 36.16, and the label y is built from the copy's.*

`--live` serves a local page (`live.html`, via `live.py`, standard library only) at http://127.0.0.1:8765/ and replays a greedy episode every 25 episodes. If the port is busy it moves to the next free one. Every run also writes its results (`results/online_run.json`, `replay_run.json`, `target_run.json`), which you can replay later on the visual notes page ("Watch the trained agent"). The saved target-network runs are renamed by setting: `target_every500_300ep.json`, `target_every100_300ep.json`, `target_every500_600ep.json`.

**Result:** naive online DQN (no replay, no target network), CartPole-v1, 5 seeds × 300 episodes, Adam 1e-3, γ 0.99, ε 1 → 0.05 over 10k steps. Last-50 training return per seed: 165, 135, 112, 70, 67, mean 109.5 ± 16.8 (1 SE). Unstable, as predicted: seed 3 hit 500 nine times between episodes 205 and 250, then collapsed to ~60–70; seed 0 averaged 330+ in its last training episodes but its final greedy test game lasted 10 steps. No seed holds 500. Baseline for the replay buffer and the target network.

Same seeds and settings, adding one piece at a time (replay: buffer 50,000, batch 64, learning starts at 1,000 steps; target network refreshed every C updates):

| | episodes | last-50 return per seed | mean ± 1 SE |
|---|---|---|---|
| online | 300 | 165, 135, 112, 70, 67 | 109.5 ± 16.8 |
| replay buffer | 300 | 352, 320, 317, 353, 252 | 318.9 ± 16.5 |
| replay + target, C = 500 | 300 | 139, 126, 120, 167, 148 | 140.2 ± 7.4 |
| replay + target, C = 500 | 600 | 436, 238, 281, 466, 394 | 363.1 ± 39.6 |
| replay + target, C = 100 | 300 | 377, 423, 494, 454, 491 | 447.5 ± 19.6 |

Replay roughly triples the online score: every seed reaches 500, but late dips remain (seed 4 fell from 450 to 177). With C = 500 the target network makes things worse within 300 episodes: learning starts later, no seed reaches 500, and every final greedy test ends with the cart leaving the track. The labels stay stale for 500 updates, so value spreads back slowly. Given 600 episodes the same agent climbs to 363 (runs are deterministic by seed, so its first 300 episodes are exactly the 300-episode run), but its first 500 comes at episode 362 to 472 and the spread between seeds doubles. With C = 100 it is the best of all: every seed reaches 500 between episodes 147 and 246, seeds 2 and 4 hold 500 in 47 of their last 50 episodes, and 3 of 5 final greedy tests last the full 500 steps.

**Gotcha:** `~terminated` to mask the bootstrap only works on bool tensors; a float `terminated` raises a TypeError, so the mask is written `1 - terminated.float()`, which works for both. And without `torch.no_grad()` on the target, the hand example shows the label chasing the prediction: one step pulls the target from 3.7 down to 2.323, below the new prediction of 2.85. With the target network, a refresh period that is too long looks like a bug (C = 500 learned slower than no target network at all) but is a hyperparameter: same code, C = 100, best result.

**References:** Mnih et al. 2015, "Human-level control through deep reinforcement learning" (Nature); visual notes: https://claude.ai/artifact/CD5WguJusESPuaDLuBKYHq