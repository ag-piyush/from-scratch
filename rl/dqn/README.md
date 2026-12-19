# DQN

**What it is:** Deep Q-Network, Q-learning with a neural network in place of the Q table. So far: the Q-network (state in, one Q-value per action out), the TD target, the semi-gradient regression loss, ε-greedy action selection, a naive online training loop on CartPole (one update per env step, batch of one), and training from a replay buffer (`replay.py`). The target network comes next.

**Checked against:** a hand-worked toy example: a linear Q with Q(s, L) = s + 2 and Q(s, R) = −s + 2, transition (0, R, 1, +1), γ = 0.9. Target 3.7, loss 1.445, one SGD step (lr 0.5) moves only b_R, 2 → 2.85, and the whole R line lifts to 3.85 / 2.85 / 1.85; from s = 0.5 the step moves two knobs, w_R → −0.45 and b_R → 3.1. Plus: zero gradient on the knobs inside the frozen target, terminal transitions give y = r, loss is the batch mean, gradients reach every QNet layer, ε-greedy action frequencies.

**Setup:** the training tests and runs need Gymnasium (for CartPole). Add it once:

```bash
uv add gymnasium
```

```bash
uv run pytest rl/dqn                                  # all DQN tests
uv run python -m rl.dqn.run_online                    # naive online DQN, 5 seeds x 300 episodes
uv run python -m rl.dqn.run_online --live             # same, watched live in your browser (WebGL)
uv run python -m rl.dqn.run_online --seeds 1 --trace  # step through training steps in nnviz (seed 0, every 500 env steps)
uv run python -m rl.dqn.run_replay --seeds 1 --trace  # same with the replay buffer, plus a Sample stage for the replayed transition
```

`--trace` writes `runs/dqn_online_seed0.jsonl` and opens the nnviz viewer at http://127.0.0.1:8766/, which fills in as training runs: six stages per recorded step (Act, Env step, Target, Loss, Backprop, Update). What each stage shows is set in `viz.py`; tracing doesn't change training (`test_viz.py` checks the returns and weights are identical with and without it). Reopen a finished trace with `uv run python -m nnviz runs/dqn_online_seed0.jsonl` (with replay: `runs/dqn_replay_seed0.jsonl`). With replay, the update trains on a random minibatch, so the screen follows one replayed transition (row 1 of 64, with how long ago it was stored); Backprop shows that transition's gradient, while the optimizer gets the batch mean. A traced run saves its results JSON to `runs/` rather than `results/`, so a quick look never overwrites a full run.

![Online DQN, Backprop stage at env step 20,000](img/online-backprop.png)

*Online DQN, seed 0, env step 20,000, Backprop: the gradient starts at Q(s, left), the action taken, and spreads back through every unit that was on. Q(s, right) gets none.*

![Online DQN, Update stage at the same step](img/online-update.png)

*Online DQN, the same step, Update: Q(s, left) and its label y, before and after Adam's step.*

![DQN with replay, Sample stage](img/replay-sample.png)

*With replay, Sample: the update trains on one row of a random batch of 64, here a transition stored 11,017 steps earlier.*

`--live` serves a local page (`live.html`, via `live.py`, standard library only) at http://127.0.0.1:8765/ and replays a greedy episode every 25 episodes. If the port is busy it moves to the next free one. Every run also writes `results/online_run.json`, which you can replay later on the visual notes page ("Watch your agent").

**Result:** 24/24 core tests (`test_dqn_core.py`), 14/14 training-loop tests (`test_train_online.py`).

Naive online DQN (no replay, no target network), CartPole-v1, 5 seeds × 300 episodes, Adam 1e-3, γ 0.99, ε 1 → 0.05 over 10k steps. Last-50 training return per seed: 165, 135, 112, 70, 67, mean 109.5 ± 16.8 (1 SE). Unstable, as predicted: seed 3 hit 500 nine times between episodes 205 and 250, then collapsed to ~60–70; seed 0 averaged 330+ in its last training episodes but its final greedy test game lasted 10 steps. No seed holds 500. Baseline for the replay buffer and the target network.

**Gotcha:** `~terminated` to mask the bootstrap only works on bool tensors; a float `terminated` raises a TypeError, so the mask is written `1 - terminated.float()`, which works for both. And without `torch.no_grad()` on the target, the hand example shows the label chasing the prediction: one step pulls the target from 3.7 down to 2.323, below the new prediction of 2.85.

**References:** Mnih et al. 2015, "Human-level control through deep reinforcement learning" (Nature); visual notes: https://claude.ai/artifact/CD5WguJusESPuaDLuBKYHq