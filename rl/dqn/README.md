# DQN

**What it is:** Deep Q-Network, Q-learning with a neural network in place of the Q table. So far (M1): the Q-network (state in, one Q-value per action out), the TD target, the semi-gradient regression loss and ε-greedy action selection. Replay buffer, target network and the CartPole run come next.

**Checked against:** a hand-worked toy example: a linear Q with Q(s, L) = s + 2 and Q(s, R) = −s + 2, transition (0, R, 1, +1), γ = 0.9. Target 3.7, loss 1.445, one SGD step (lr 0.5) moves only b_R, 2 → 2.85, and the whole R line lifts to 3.85 / 2.85 / 1.85; from s = 0.5 the step moves two knobs, w_R → −0.45 and b_R → 3.1. Plus: zero gradient on the knobs inside the frozen target, terminal transitions give y = r, loss is the batch mean, gradients reach every QNet layer, ε-greedy action frequencies.

```bash
uv run pytest rl/dqn
```

**Result:** 24/24 tests (`test_dqn_core.py`). CartPole return curve goes here after the training run.

**Gotcha:** `~terminated` to mask the bootstrap only works on bool tensors; a float `terminated` raises a TypeError, so the mask is written `1 - terminated.float()`, which works for both. And without `torch.no_grad()` on the target, the hand example shows the label chasing the prediction: one step pulls the target from 3.7 down to 2.323, below the new prediction of 2.85.

**References:** Mnih et al. 2015, "Human-level control through deep reinforcement learning" (Nature); visual notes: https://claude.ai/artifact/CD5WguJusESPuaDLuBKYHq