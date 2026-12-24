# Fitting Q* with a network

This is ordinary supervised learning, fitting a network to a table of correct answers, used as a test bench. The table is Cliff Walking's Q*. Cliff Walking is a small grid where an agent walks from a start square to a goal along the edge of a cliff, and Q* gives, for every square and every move, the exact long-run reward of making that move there and playing perfectly after it (all of it negative, because every step costs and falling costs most). It comes from value iteration in [rl/tabular](../tabular/README.md#value-iteration), so the right answer is known to the last digit.

Because the answer is exact, a broken training loop has nowhere to hide: the loss should fall towards zero and the network's best move in each square should match the optimal one. The same setup also asks what a network learns beyond its training data. Hold out some squares, train on the rest, and check the ones it never saw.

Behaviour cloning trains with this same loop: it teaches a policy to copy the actions in a logged dataset, with the state as input and the logged action as the target.

![The live view: the network's Q-values on the Cliff Walking grid go from a random start to Q*, with the greedy arrows, the batch each update trains on, and the loss falling](img/live.gif)

*`python -m rl.q_regression.run --live`: the network's Q-values on the grid, from a random start to Q* over 300 epochs. Each square is a state, split into one triangle per action, darker for a costlier action; the arrow is the greedy action and the amber squares are the batch the update trained on. It ends with the greedy action optimal in all 37 states.*

## The idea

**Why Q\*.** It is DQN's network with the reinforcement learning taken out. DQN regresses on targets built from its own estimates, which move as it learns; here the target is fixed and exact, so a broken loop shows up at once. And 37 rows train in a couple of seconds.

**Validation.** `--val n` holds out n states, picked at random from a seed, and trains on the rest. The network never sees the held-out states: they never land in a batch, and when the inputs are (row, column), the mean and standard deviation used to normalise them come from the training states alone. After every epoch, `evaluate` measures the loss on the held-out states without training on them. In behaviour cloning the unit to hold out is a whole episode rather than a single step, because consecutive steps of one episode are nearly identical and would otherwise land on both sides.

**Sanity checks before a run.** `--check` runs two quick checks that catch a broken setup before any time goes into training. First, a freshly built network outputs values close to 0, so its starting loss should be close to the loss of always predicting 0, which is the mean of Q*² (1031 here); it starts at 1032. Second, a network this size can memorise one batch of 8 states, so 300 updates on that batch alone should drive its loss to almost zero (880 → 0.06). If either check fails, the problem is in the code, not in the data or the settings.

**Keeping the best epoch.** The validation loss doesn't have to keep falling. With `--val 7 --features coords --seed 1` it's lowest at epoch 70 (152) and ends at 361, because the network goes on fitting the training states in ways that hurt the held-out ones. `--keep-best` keeps a copy of the weights each time the validation loss reaches a new low, and puts the best copy back at the end. Evaluating again after restoring gives the same 152.2, which confirms the copy was a real copy: `model.state_dict()` hands back the model's own tensors, so storing it without cloning would quietly return the last epoch's weights instead. Two things to keep in mind. The kept weights are the best guess for unseen states, not the best fit to the training states: at epoch 70 the training states are still off by up to 55. And their validation loss is a little optimistic, because the same 7 states that measure it also picked the epoch. An honest number for the kept weights needs a third set of states, measured only once, at the end.

## Run it

```bash
uv run pytest rl/q_regression                              # all tests
uv run python -m rl.q_regression.run                       # fit Q*: 300 epochs, batches of 8, shuffled
uv run python -m rl.q_regression.run --live                # same, watched in your browser (WebGL)
uv run python -m rl.q_regression.run --live --no-shuffle   # stored order, every epoch
uv run python -m rl.q_regression.run --val 7                       # hold out 7 states for validation
uv run python -m rl.q_regression.run --val 7 --features coords     # (row, column) in, instead of one-hot
uv run python -m rl.q_regression.run --check                       # two sanity checks before training
uv run python -m rl.q_regression.run --val 7 --features coords --seed 1 --keep-best   # end on the best epoch
```

## What happened

How the state is fed in decides whether the network can say anything about squares it never trained on. With one-hot inputs it memorises the training squares but gets every held-out square badly wrong, off by 24 to 79. With (row, column) inputs the held-out squares come out close, off by 0.8 to 4.1, filled in from their neighbours.

The run: seed 0, 7 of the 37 states held out, 300 epochs.

![With one-hot input each cell is its own direction, so held-out cells get nothing from training; with (row, column) input every neuron is a bent straight line, so held-out cells lie on a curve between their neighbours](img/generalisation.png)

**Why one-hot can't generalise and (row, column) can.** A first-layer neuron computes $z = w \cdot x + b$.

- **One-hot**, $x = e_s$: $z = w_s + b$, a weight that belongs to state $s$ alone. Its gradient, $\partial L / \partial w_s = (\partial L / \partial z)\, x_s$, is zero unless state $s$ is in the batch, so a held-out state's weights keep their random starting values. The network memorises the 30 training states (all within 0.5), but the held-out ones are off by 24 to 79, and the validation loss stays near 800 from the first few epochs, ending at 814.
- **(row, column)**, $x = (r, c)$: $z = w_r r + w_c c + b$. Every state goes through the same $w_r$ and $w_c$, so every training state moves the weights the held-out states use. Along a row, $z = w_c\, c + (w_r r + b)$ is a straight line in $c$. ReLU bends that line but never reverses its order, and the layers above only add and bend such lines. So the output is one connected curve of straight pieces, and a held-out state lies on it between its neighbours: off by 0.8 to 4.1, validation loss 2.5.

Shared weights only help as far as nearby inputs have similar targets. Q* changes steadily with row and column almost everywhere, which is why the curve fits. Where Q* jumps, at the cliff, it can't: the largest miss, 9.4, is a training state next to the right end of the cliff. Which states are held out matters too. With `--seed 1`, state 24 is held out, the one cell above the cliff where stepping south is safe; the curve fills in its neighbours' −113 where the truth is −14, and the validation loss ends at 361.

### Gotcha

An unseeded `torch.Generator()` isn't random. It always starts from the same default seed (`torch.Generator().initial_seed()` is 67280421310721 every time), so a loader given one when no seed was asked for shuffles identically on every run. Each epoch's order still differs from the last, so nothing looks wrong until you compare two runs. For a random order, pass `generator=None` and the `DataLoader` picks its own starting point; build a generator only when there's a seed to give it. `test_loader_no_seed_is_random` catches it.

## Watching it

`--live` serves `live.html` through DQN's `live.py` at http://127.0.0.1:8765/ and plays the run back update by update, with a slider. The grid shows the network's Q-value for every state and action (or its error against Q*), its greedy action, and which states the current batch holds. Beside it, a second grid fills in batch by batch over each epoch, and the loss chart shows the loss on the training states after every update next to the epoch loss `train_epoch` returns. With `--val`, held-out states carry a dark corner tag, the readout reports them separately, and the chart adds the validation loss after each epoch. Recording doesn't change training: `test_run.py` checks the losses and weights are identical with and without it.

## How the code fits together

```
Q* table (48×4) → QStarDataset (37 rows) → DataLoader (batches of 8, reshuffled every epoch) → train_epoch (QNet, MSE) → epoch loss
```

**The task.**

- **Input:** the state, as a one-hot vector over Cliff Walking's 48 cells, or as its (row, column) on the grid.
- **Output:** four Q-values, one per action (north, south, east, west).
- **Target:** that state's row of Q*, computed by value iteration on the grid's model. The loss is mean squared error.
- **Dataset:** 37 rows, one per state the agent can stand in: the three rows above the cliff, plus the start. The goal and the cliff cells are left out, because nobody ever stands there.

**The files.**

- `data.py`: `cliff_q_star` builds Q* from Cliff Walking's model. `features` turns states into inputs, one-hot or (row, column). `QStarDataset` turns the table into rows: `ds[i]` returns a state's input and its four Q* values. `make_loader` wraps the dataset in a `DataLoader` that reshuffles every epoch from a seed. `split_states` and `make_split` hold out states for validation and normalise both sides with the training statistics.
- `train.py`: `train_epoch` makes one pass over the loader, with one optimizer update per batch, and returns the mean loss per sample. `train_epochs` runs `train_epoch` for a given number of epochs on the same loader, so each epoch gets a fresh order, and returns the list of epoch losses. `evaluate` returns the mean loss per sample without training: evaluation mode, no gradients. `zero_baseline` and `overfit_batch` are the two checks.
- `checkpoint.py`: `BestCheckpoint` keeps a copy of the weights whenever the validation loss reaches a new low, puts it back into a model, and saves it to disk with its epoch and validation loss.
- `run.py`: trains a fresh Q-network for 300 epochs and reports how close it got to Q*, on the training and the held-out states separately.

## How it's checked

Against the exact Q* from value iteration: the loss over all 37 states, the largest |Q − Q*|, and whether the network's greedy action is optimal in every state. The tests also check that the loader serves every row exactly once per epoch, in a fresh order every epoch and the same orders for the same seed, and that the epoch loss is the mean over samples even when the last batch is short. For the split: the two sides never share a state, (row, column) inputs are normalised with the training states' statistics only, and `evaluate` measures the model without training it. For the checkpoint: it keeps a real copy of the weights, not a view that keeps changing, and the restored model scores its kept validation loss again.

## Builds on

[Value iteration](../tabular/README.md#value-iteration) for the targets, and the Q-network and live-view server from [DQN](../dqn/README.md).

## References

PyTorch's [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) tutorial.
