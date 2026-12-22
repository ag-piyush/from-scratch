# Fitting Q* with a network

**What it is:** a supervised training loop on a fixed dataset. A small network learns Cliff Walking's exact Q* from value iteration: the state one-hot in, four Q-values out. Behaviour cloning trains with the same loop on logged actions.

**Builds on:** [Value iteration](../tabular/README.md#value-iteration) for the targets, and the Q-network and live-view server from [DQN](../dqn/README.md).

**Checked against:** the exact Q* from value iteration.

```bash
uv run pytest rl/q_regression                              # all tests
uv run python -m rl.q_regression.run                       # fit Q*: 300 epochs, batches of 8, shuffled
uv run python -m rl.q_regression.run --live                # same, watched in your browser (WebGL)
uv run python -m rl.q_regression.run --live --no-shuffle   # stored order, every epoch
```

`--live` serves `live.html` through DQN's `live.py` at http://127.0.0.1:8765/ and plays the run back update by update, with a slider. The grid shows the network's Q-value for every state and action (or its error against Q*), its greedy action, and which states the current batch holds. Beside it, a second grid fills in batch by batch over each epoch, and the loss chart shows the loss on all 37 states after every update next to the epoch loss `train_epoch` returns. Recording doesn't change training: `test_run.py` checks the losses and weights are identical with and without it.

**References:** PyTorch's [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) tutorial.
