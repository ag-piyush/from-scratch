# Behaviour cloning

Behaviour cloning teaches a network to act by copying an expert, the way you might learn a game by watching someone good play it. You record the expert playing and write down, at every step, what it saw and what it did. Then you train a network to answer one question: "in this situation, what would the expert do?" There's no reward and no trial and error. It's ordinary supervised learning, with the expert's choices as the labels.

Here the expert is the DQN agent from [rl/dqn](../dqn/README.md), which taught itself to balance a pole on a moving cart (CartPole). The copy never plays while it learns; it only studies recordings of the expert. Then it's tested two ways: does it pick the action the expert would have picked, and can it keep the pole up when it plays on its own?

Those two tests can disagree, and that's what this folder is about. Picking the expert's action is measured on situations the expert got itself into. Playing alone puts the copy in situations it got itself into, and a copy that chooses a little differently can drift somewhere the expert never went, where it has no recording to go on. [Measuring the drift](distribution-shift.md) shows where and when that happens, and [DAgger](dagger.md) goes after it by asking the expert about the copy's own situations. [Mixed-quality recordings](mixed-quality.md) drops the assumption that every recording is the expert's. [Two good drivers](multimodality.md) drops the assumption that each situation has one right answer: when two good drivers pass a wall on opposite sides, the copy's last layer decides whether it averages them into the wall.

![The live view: from the same start, the expert holds the pole for all 500 steps while the copy trained with seed 2 drifts left and runs off the track at step 342; the strip below marks every step where the expert would have pushed the other way](img/live.gif)

*`python -m rl.behaviour_cloning.run --live` after its run, showing copy 2 (87.6% held-out accuracy). From the same start, the expert holds the pole for all 500 steps; the copy drifts left and runs off the track at step 342. The strip marks every step of the copy's episode where the expert would have pushed the other way (shown at 2× speed).*

## The idea

```
expert network ──greedy──▶ expert policy ──rollout──▶ expert episodes ──split_episodes──▶ train, val
                                                                                            │
fresh network ◀──────────────────────────────── train_bc(train) ◀────────────────────────────┘
      │
      ├── accuracy(val)                                   test 1: does it pick the expert's action?
      └──greedy──▶ copy's policy ──rollout──▶ returns     test 2: does it keep the pole up on its own?
```

- **Turn a network into a player.** A network outputs one number per action; the environment wants one action. `greedy` picks the action with the biggest number. For the expert those numbers are Q-values, so this is exactly its policy. For the copy they're logits, so this is its most likely action.
- **Record the expert.** `rollout` plays some episodes with a policy and writes down every step as a row: the observation, and the action chosen from it. With the expert, those rows are the training data.
- **Hold some episodes back.** `split_episodes` keeps a few whole episodes out of training, so the copy can be tested on situations it never studied. It splits by whole episodes because step 41 and step 42 of one episode are nearly the same row; split row by row, every held-out row would have a near-twin in training.
- **Copy.** `train_bc` is the only step where anything learns: observation in, the expert's action as the label, cross-entropy as the loss. It's the same training loop as fitting Q* in [rl/q_regression](../q_regression/README.md), with a classification loss instead of a regression one.
- **Test, two ways.** `accuracy` is how often the copy's top action matches the expert's on the held-out episodes. Then `greedy` and `rollout` run again, this time with the copy, and its return (one point per step until the pole falls or the cart leaves the track, at most 500) is compared with the expert's on the same 20 starting positions.

## Run it

```bash
uv run pytest rl/behaviour_cloning                       # all tests
uv run python -m rl.behaviour_cloning.expert             # once: train the expert and save it (about a minute)
uv run python -m rl.behaviour_cloning.run                # copy 5 expert episodes, 5 seeds
uv run python -m rl.behaviour_cloning.run --demos 1      # copy a single episode
uv run python -m rl.behaviour_cloning.run --live         # same, watched in your browser (WebGL)
uv run python -m rl.behaviour_cloning.run --seeds 1 --trace   # step through one copy's training updates in nnviz
```

## What happened

The copies pick the expert's action 86% of the time on episodes they never trained on, far above the 50% you'd get by always pushing the same way. Yet left to play alone they last 383 steps on average, where the expert lasts all 500 every time, and most of the copies' failures aren't the pole falling: the cart slowly drifts and runs off the track. Getting most single choices right is not the same as playing well.

Each copy trained on 5 expert episodes (2,500 rows) for 50 epochs and was tested on 5 more held-out episodes. Returns are over the same 20 starting positions for every copy and for the expert (`results/bc_run.json`):

| Copy (seed) | Held-out accuracy | Mean return | Episodes that reach 500 |
|---|---|---|---|
| 0 | 87.6% | 434.8 | 9 of 20 |
| 1 | 83.5% | 345.6 | 0 of 20 |
| 2 | 87.6% | 393.8 | 3 of 20 |
| 3 | 85.4% | 341.0 | 0 of 20 |
| 4 | 86.4% | 398.0 | 8 of 20 |
| Expert | 100% | 500.0 | 20 of 20 |

Over the five copies: held-out accuracy 86.1% ± 0.7%, return 382.6 ± 15.7 (mean ± 1 standard error). Always picking the expert's most common action (push left) scores 50.3%. Of the copies' 100 evaluation episodes, 20 reach 500, 61 end with the cart off the track and 19 with the pole down (counted in a rerun that matched these returns to within 2 steps). Copies 0 and 2 match the expert equally often, yet copy 0 lasts 41 steps longer on average, so the accuracy figure doesn't settle how well a copy plays.

### Gotcha

Your numbers will differ from these, maybe a lot. `expert.py` trains the expert on your own machine, and two experts that both score 500 can be copied very differently. On one machine, the same code with the same settings gave copies of this expert that averaged 382 and copies of another expert (also 500 on every check) that averaged 499, at the same held-out accuracy, 86.0% both times. It's the expert that changed the result, not the machine: this expert's copies came out nearly the same on two different machines (382.6 and 382.3). Same accuracy, very different play.

## Watching it

**Live view.** `--live` opens a page in your browser. While each copy trains, two charts show its loss and accuracy after every pass over the data, next to the score you'd get by always picking the expert's most common action. When a copy finishes, two carts play from the same starting position: the expert on top, the copy below. At every step of the copy's episode, the expert is asked what it would have done in the copy's situation, and a strip under the carts marks each step where the answers differ. The copy's action is always the one played; the expert only answers. A slider and the strip jump to any step, and there's one button per copy.

**Stepping through one update.** `--trace` records seed 0's copy into `runs/bc_seed0.jsonl` and opens the [nnviz](../../nnviz/README.md) viewer at http://127.0.0.1:8766/, which fills in as the copy trains. It records the first update of every epoch (`--trace-every N` records one in every N instead), in four stages:

- **Batch:** the copy runs on one row of the 64 the update trains on. The panel says which episode and step the row came from, who played it, who labelled it, and whether the copy already picks the label.
- **Loss:** softmax turns the two logits into probabilities. The row's loss is −log of the probability the copy gives the label, shown next to the batch's mean loss, which is what the optimizer minimises.
- **Backprop:** that row's gradient. In DQN only the action taken gets a gradient. Here both logits get one, the same size with opposite signs: p(label) − 1 on the label's logit and p(other) on the other one.
- **Update:** after Adam's step, how much every weight moved, and the label's probability on the row and the batch's loss, before and after.

What each stage shows is set in `viz.py`. Tracing doesn't change training: `test_viz.py` checks that the losses and weights are identical with and without it. A traced run writes `bc_run.json` to `runs/` rather than `results/`, so a quick look never overwrites a full run. [DAgger](dagger.md#watching-it), [mixed-quality recordings](mixed-quality.md#watching-it) and [two good drivers](multimodality.md#watching-it) take `--trace` too.

![nnviz on behaviour cloning, Backprop stage at epoch 31: the gradient is +0.854 on the left logit and −0.854 on the right one, and spreads back through every unit that was on](img/trace-backprop.png)

*Seed 0's copy at epoch 31, Backprop. The expert pushed right here, but the copy gives left a probability of 0.854, so the gradient is +0.854 on the left logit and −0.854 on the right one. Gradient descent moves against the sign, so the step pushes left down and right up.*

![nnviz on behaviour cloning, Update stage at the same step: p(right) on this row falls from 0.146 to 0.139, and the batch's loss rises from 0.259 to 0.265](img/trace-update.png)

*The same step, Update. The step made right less likely on this row (0.146 to 0.139) and even raised the loss on its own batch (0.259 to 0.265). Neither has to fall. Adam follows the mean gradient over all 64 rows, not this row's, and it carries momentum from earlier batches. In the run shown here, the batch's own loss rose after 28% of the copy's 2,000 updates, though never in the first two epochs, and 92% of those steps pointed against that batch's gradient. Per-weight scaling alone can't do that; momentum can.*

## How the code fits together

```
saved expert → rollout → Demos → split_episodes → train_bc (cross-entropy) → accuracy on held-out episodes
                                                                          → rollout with the copy → return
```

**The data.**

- **Input:** CartPole's observation: cart position, cart velocity, pole angle, pole angular velocity.
- **Output:** two logits, one per action (push left, push right). The copy has the same network shape as the expert's Q-network.
- **Target:** the action the expert took from that observation.
- **Dataset:** every step of the expert's recorded episodes. An episode the expert plays to the end is 500 rows.

**The files.**

- `expert.py` trains the DQN with a target network refreshed every 100 updates, keeps the first seed whose greedy policy averages at least 475 over 20 episodes it never trained on, and saves it. `load` reads it back, frozen.
- `bc.py` holds the five pieces above, plus `relabel`, which [Measuring the drift](distribution-shift.md) uses. `Demos` is the recording: observations, actions, episode numbers and each episode's return.
- `run.py` records the expert, trains a fresh copy per seed with `clone`, and prints each copy's accuracy and return next to the expert's. `playback` plays one episode with the copy and asks the expert, at every step, what it would have done. `--live` sends both to `live.html`, served through DQN's `live.py`.
- `viz.py` sets what nnviz shows for one training update. `clone`'s `trace` argument hooks it in from outside the training loop: a hook on the network keeps the batch it was just given, and two optimizer hooks record the stages before and after each step. So `train_bc` doesn't change. The batch's labels, episodes and steps are found by matching its rows against the recording. The fork's heads in [two good drivers](multimodality.md) are watched the same way.

## How it's checked

- **Recording.** A scripted environment's observations say which episode and step they come from, so the tests can check that every action sits next to the observation it was chosen from, that the observation an episode ends on is never recorded, that an episode ends on truncation as well as termination, that only the first reset is seeded, and that each observation is stored as a copy, not as a reference to an array the environment keeps overwriting.
- **Splitting.** Whole episodes go to one side, keep their order and rows, and are renumbered from 0.
- **Training.** The loss matches `F.cross_entropy` with the weights held still, there's one update per batch, and every row is served once per epoch in a fresh order.
- **The run script.** Watching changes nothing: losses and weights come out identical with and without it. The per-epoch numbers are measured after each epoch's last update, and the playback only asks the expert; the episode is the same one the copy plays with nobody asked.
- **Tracing.** Losses and weights also come out identical with and without `--trace`. Retraining the same copy by hand, batch by batch, every recorded row is the first row of the batch its update trained on, with that batch's loss before and after the step. The gradient at the output is the softmax minus the label, both logits get one, and the panel names the right episode, step, player and labeller.
- **In the runs.** The expert's own return (500 on every evaluation episode) is the ceiling, and always picking its most common action is the floor for accuracy.

## Builds on

- [Fitting Q* with a network](../q_regression/README.md): `make_loader` and `train_epochs`, the loader and training loop.
- [DQN](../dqn/README.md): the Q-network, target network and training settings that make the expert, and its live-view server.
- [nnviz](../../nnviz/README.md): the viewer behind `--trace`.

## References

- Pomerleau (1989), *ALVINN: An Autonomous Land Vehicle in a Neural Network*: a network that learned to steer a van by copying a human driver.
