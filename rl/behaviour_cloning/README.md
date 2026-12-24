# Behaviour cloning

```
expert net ──greedy──▶ expert policy ──rollout──▶ expert episodes ──split_episodes──▶ train, val
                                                                                        │
fresh net ◀───────────────────────────────── train_bc(train) ◀──────────────────────────┘
    │
    ├── accuracy(val)                                   score 1: does it pick the expert's action?
    └──greedy──▶ copy's policy ──rollout──▶ returns     score 2: does it balance the pole on its own?
```

greedy: networks output numbers, but an env needs one action. Both networks need converting the same way. For the expert (a Q-network), argmax Q is its policy. For the copy (logits), argmax is its most likely action. Without greedy, neither one can play.

rollout: the only place data comes from. It's used twice, for two different jobs:

run with the expert, it records the expert's episodes as (observation, action) rows, which is BC's dataset;
run with the copy, it gives you the copy's returns.

It's the same function with a different policy. That's deliberate: the copy is judged by actually playing, the same way the expert was recorded.

split_episodes: so the accuracy number isn't a lie. Accuracy on training rows mostly tells you the copy memorised them. You need episodes it never saw. They have to be whole episodes, because step 41 and step 42 of one episode are nearly the same row. Split by single rows, every held-out row would have a near-twin in training.

train_bc: the actual behaviour cloning. This is the only step where anything learns: plain supervised learning, observation in, expert's action as the label. Everything else in the file is plumbing around it.

accuracy: score 1, the supervised-learning score. It measures, on the expert's own states, how often the copy picks what the expert picked.

The two scores test the copy on different sets of states. Accuracy uses the states the expert visited. Return uses the states the copy visits when it drives itself. Whether those two sets stay alike is what your prediction is about.

**What it is:** learning a policy by copying an expert. Record the expert playing, then train a network to predict, from each observation, the action the expert took there. It's supervised classification: no reward, no Bellman target, and no environment while training. Here the expert is the DQN from [rl/dqn](../dqn/README.md), the task is CartPole-v1, and the copy is scored two ways: how often it picks the expert's action on episodes it never trained on, and how long it keeps the pole up when it plays by itself.

**Builds on:** the loader and training loop from [Fitting Q* with a network](../q_regression/README.md) (`make_loader`, `train_epoch`, `split_states`), with cross-entropy in place of mean squared error; and the Q-network, target network and training settings from [DQN](../dqn/README.md), which train the expert.

**Checked against:** a scripted environment whose observations say which episode and step they come from, so the tests can check that every recorded action sits next to the observation it was chosen from, that the observation an episode ends on is never recorded, that an episode ends on truncation as well as termination, that only the first reset is seeded, and that the recording holds copies, not references to an array the environment keeps overwriting. The split sends whole episodes to one side and keeps their rows intact. The loss is checked against `F.cross_entropy` with the weights held still, and the loader serves every row once per epoch in a fresh order. In the runs, the expert's own return (500 on every evaluation episode) is the ceiling, and always picking the expert's most common action is the accuracy floor.

```bash
uv run pytest rl/behaviour_cloning                       # all tests
uv run python -m rl.behaviour_cloning.expert             # once: train the expert and save it (about a minute)
uv run python -m rl.behaviour_cloning.run                # copy 5 expert episodes, 5 seeds
uv run python -m rl.behaviour_cloning.run --demos 1      # copy a single episode
```

**The task.**

- **Input:** CartPole's observation: cart position, cart velocity, pole angle, pole angular velocity.
- **Output:** two logits, one per action (push left, push right). The network has the same shape as the expert's Q-network.
- **Target:** the action the expert took in that observation. The loss is cross-entropy.
- **Dataset:** every step of the expert's demonstration episodes, one row per step. A CartPole episode the expert plays to the end is 500 rows.

**Why split by episode.** Consecutive steps of one episode are nearly identical observations with nearly always the same action. Split row by row, the held-out rows would have near-copies on the training side, and accuracy would measure memory instead of what the copy learned. So whole episodes are held out.

**How the pieces fit.**

```
saved expert → rollout → Demos → split_episodes → train_bc (cross-entropy) → accuracy on held-out episodes
                                                                          → rollout with the copy → return
```

- `expert.py`: trains the DQN with a target network refreshed every 100 updates, keeps the first seed whose greedy policy averages at least 475 over 20 unseen episodes, and saves it; `load` reads it back, frozen.
- `bc.py`: `greedy` turns a network into a policy. `rollout` plays episodes with any policy and records them as `Demos`: observations, actions, episode numbers and returns. `split_episodes` holds out whole episodes. `train_bc` trains a copy with cross-entropy through `make_loader` and `train_epoch`. `accuracy` scores it against recorded actions.
- `run.py`: records the expert, trains a fresh copy per seed, and prints each copy's accuracy and return next to the expert's.

**Result:**

**Gotcha:**

**References:** Pomerleau (1989), *ALVINN: An Autonomous Land Vehicle in a Neural Network*: a network that learned to steer a van by copying a human driver.
