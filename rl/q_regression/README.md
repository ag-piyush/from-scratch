# Fitting Q* with a network

**What it is:** a supervised training loop on a fixed dataset. A small network learns to reproduce Cliff Walking's exact Q* table, the state in and four Q-values out. Behaviour cloning uses the same loop: it trains a policy to copy the actions in a logged dataset, with the state as input and the logged action as the target.

**Builds on:** [Value iteration](../tabular/README.md#value-iteration) for the targets, and the Q-network and live-view server from [DQN](../dqn/README.md).

**Checked against:** the exact Q* from value iteration: the loss over all 37 states, the largest |Q − Q*|, and whether the network's greedy action is optimal in every state. The tests also check that the loader serves every row exactly once per epoch, in a fresh order every epoch and the same orders for the same seed, and that the epoch loss is the mean over samples even when the last batch is short.

```bash
uv run pytest rl/q_regression                              # all tests
uv run python -m rl.q_regression.run                       # fit Q*: 300 epochs, batches of 8, shuffled
uv run python -m rl.q_regression.run --live                # same, watched in your browser (WebGL)
uv run python -m rl.q_regression.run --live --no-shuffle   # stored order, every epoch
```

**The task.**

- **Input:** the state, as a one-hot vector over Cliff Walking's 48 cells.
- **Output:** four Q-values, one per action (north, south, east, west).
- **Target:** that state's row of Q*, computed by value iteration on the grid's model. The loss is mean squared error.
- **Dataset:** 37 rows, one per state the agent can stand in: the three rows above the cliff, plus the start. The goal and the cliff cells are left out, because nobody ever stands there.

**Why Q\*.** The exact answer is known, so a broken loop can't hide: the loss should fall towards zero and the greedy arrows should match the optimal ones. It is DQN's network with the reinforcement learning taken out. DQN regresses on targets built from its own estimates, which move as it learns; here the target is fixed and exact. And 37 rows train in a couple of seconds.

**How the pieces fit.**

```
Q* table (48×4) → QStarDataset (37 rows) → DataLoader (batches of 8, reshuffled every epoch) → train_epoch (QNet, MSE) → epoch loss
```

- `data.py`: `cliff_q_star` builds Q* from Cliff Walking's model. `QStarDataset` turns the table into rows: `ds[i]` returns the one-hot state and its four Q* values. `make_loader` wraps the dataset in a `DataLoader` that reshuffles every epoch from a seed.
- `train.py`: `train_epoch` makes one pass over the loader, with one optimizer update per batch, and returns the mean loss per sample.
- `run.py`: trains a fresh Q-network for 300 epochs and reports how close it got to Q*.

**Watching it.** `--live` serves `live.html` through DQN's `live.py` at http://127.0.0.1:8765/ and plays the run back update by update, with a slider. The grid shows the network's Q-value for every state and action (or its error against Q*), its greedy action, and which states the current batch holds. Beside it, a second grid fills in batch by batch over each epoch, and the loss chart shows the loss on all 37 states after every update next to the epoch loss `train_epoch` returns. Recording doesn't change training: `test_run.py` checks the losses and weights are identical with and without it.

**Gotcha:** an unseeded `torch.Generator()` isn't random. It always starts from the same default seed (`torch.Generator().initial_seed()` is 67280421310721 every time), so a loader given one when no seed was asked for shuffles identically on every run. Each epoch's order still differs from the last, so nothing looks wrong until you compare two runs. For a random order, pass `generator=None` and the `DataLoader` picks its own starting point; build a generator only when there's a seed to give it. `test_loader_no_seed_is_random` catches it.

**References:** PyTorch's [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) tutorial.