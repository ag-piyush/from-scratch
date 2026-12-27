# Two good drivers: copying a recording with more than one right answer

Everything else in this folder assumes each situation has one push worth copying, even when the recording mixes [good and bad drivers](mixed-quality.md). But two equally good drivers can handle the same situation in different ways. Then the recording holds two right answers for one situation, and what the copy does with them depends on its last layer, the head. A head that outputs one number and is trained on squared error learns the average of the answers. A head that outputs a score per choice and is trained with cross-entropy learns how often each choice was made. How the copy is played matters too: take the most likely choice, or draw one at random at those odds.

Two DQN agents that both balance CartPole can't show this. They pick different pushes at 48% of the steps either one plays, yet a player that switches between them at random every step, or pushes with the average of their two pushes, still balances for all 500 steps from every start. Halfway between two good balancers is another good balancer. So this page builds a task with a bad middle: a road with a wall across it. A left driver always passes on the left, a right driver always on the right, and halfway between them is the wall.

![Two charts. Left: the share of 500 episodes that got home for four copies, each trained twice, once seeing its exact position and once seeing it rounded to the nearest 0.5. Mean head: 60% exact, 0% rounded. Choice head played by argmax: 100% both. Choice head sampled: 87% exact, 49% rounded. Plan head sampled: 86% both. Right: 25 paths of one copy of each in the rounded view. The mean head's paths run straight down the middle into the wall. The argmax copy's paths all pass on the left. The sampled choice head's paths zigzag around the middle from step 8 and 12 of 25 hit the wall. The plan head's paths split to both sides and 24 of 25 get home](img/multimodality.png)

*Left: mean over five copies, 100 episodes each. Right: the copies trained with seed 0, in the rounded view.*

## The idea

```
left driver's episodes ──┐                                ┌─ mean head:   one number, squared error    ─▶ steer by it
                         ├─ aggregate ─▶ recording ─ view ─┼─ choice head: left / straight / right,     ─▶ argmax, or draw every step
right driver's episodes ─┘                                │               cross-entropy
                                                          └─ plan head:   the next 4 steps at once,    ─▶ draw a plan, follow it
                                                                          cross-entropy over 81 plans
```

- **The task.** A car drives up a road for 32 steps and only chooses how much to steer sideways: up to 0.15 per step, plus a little wind. At step 16 a wall stands across the middle of the road, from −1 to 1. An episode succeeds if the car gets past the wall and back near the middle by the end. Both drivers go straight until step 8, then turn fully to their side. They need 7 of the 8 steps before the wall to clear it, so there's one step to spare. After the wall they come back. Each driver gets home on every episode.
- **A mean head averages.** Squared error is smallest at the mean of the labels. At step 8 in the middle of the road, half the recording steers −1 and half +1, so the best single number is 0: straight on. Training on squared error is the same as fitting a bell curve of fixed width, and a bell curve has one peak. With two answers it puts the peak between them.
- **A choice head counts.** Cross-entropy fits how often each value was chosen, so at the fork it learns about 50% left and 50% right. That's a true description of the recording, but the copy still has to act one step at a time.
- **Argmax never really chooses.** Where left and right are tied, the winner is decided by small differences in the fit, and it's the same winner every time the copy sees the same thing. So in each situation it copies one driver and drops the other.
- **Sampling draws afresh every step.** At the fork, each step is a coin flip. If the next observation shows which way the car went, the recording there holds only that side's driver, and the copy carries on. If it doesn't show, the next step is another coin flip.
- **A plan head commits for several steps.** One output per sequence of the next 4 steering values, 3⁴ = 81 of them. A drawn plan picks a side for 4 steps at once, far enough to leave the fork behind. Predicting a chunk of actions at once is the idea behind ACT, and Diffusion Policy draws whole sequences of actions too.
- **Two views.** With the exact view, the copy sees its sideways position as it is. With the rounded view (`coarse`) it sees the position rounded to the nearest 0.5, so one step to the side (0.15) still looks like the middle. The drivers always see exactly. The rounded view stands in for any copy whose observations don't show which plan it's following, like a camera that can't make out small offsets.

## Run it

```bash
uv run pytest rl/behaviour_cloning/test_fork.py rl/behaviour_cloning/test_heads.py rl/behaviour_cloning/test_run_fork.py
uv run python -m rl.behaviour_cloning.run_fork                    # both views, 5 seeds (about three minutes)
uv run python -m rl.behaviour_cloning.run_fork --views coarse     # the rounded view only
uv run python -m rl.behaviour_cloning.run_fork --live             # same, and watch the copies drive in your browser
uv run python -m rl.behaviour_cloning.run_fork --views coarse --seeds 1 --trace mean   # step through the mean head's updates in nnviz (or --trace choice)
uv run python -m rl.behaviour_cloning.expert                      # once, if there's no saved expert yet
uv run python -m rl.behaviour_cloning.run_fork --cartpole         # also the CartPole check (about a minute more)
```

## What happened

The mean head drove into the wall, as averaging predicts. With the rounded view, all 500 of its episodes hit the wall near the middle. The choice head played by argmax got home every time, by copying one driver: with the rounded view, each copy passed on the same side on every episode. Drawing from the same head got only half its episodes home, almost all lost to switching sides at the fork. Drawing four steps at a time brought that back to 86%. The numbers are in `results/fork_run.json`.

| Copy | Exact view: home | Exact view: wall hits | Rounded view: home | Rounded view: wall hits |
|---|---|---|---|---|
| Mean head | 60.4% ± 11.4% | 198 (0 / 0 / 198) | 0.0% | 500 (0 / 0 / 500) |
| Choice head, argmax | 100.0% | 0 | 100.0% | 0 |
| Choice head, sampled | 87.2% ± 1.9% | 64 (7 / 55 / 2) | 49.4% ± 2.7% | 253 (240 / 12 / 1) |
| Plan head, sampled | 86.0% ± 2.1% | 70 (2 / 53 / 15) | 85.6% ± 1.3% | 72 (10 / 54 / 8) |

Home: mean ± 1 standard error over five copies, 100 episodes each. Wall hits: totals over all 500 episodes, split by what happened before the wall (switched sides near the middle / turned back toward the middle from out to the side / neither, too slow). No episode ended off the road or away from home.

**The mean head steers by the average, and the average is the wall.** In the middle of the road at step 8, where both drivers turn, the five mean heads said between −0.07 and +0.08 with the exact view, and between −0.04 and +0.02 with the rounded one. With the rounded view the copy can't see itself drift, so it keeps saying about 0. Its five copies reached the wall a median 0.03 to 0.05 from the middle. With the exact view it did better, and how much better varied a lot from copy to copy, 21 to 94 episodes of 100. A car that drifts a little to one side sees itself there, where the recording's rows belong to that side's driver, who is steering out. So the head steers out a little, which moves the car further, which makes it steer out more. How soon that took hold decided the result. The three copies that started steering by step 8 (median over episodes) got 63 to 94 home; the two that started at steps 9 and 10 got 45 and 21. The training loss shows the averaging too. The 200 rows at step 8, half −1 and half +1 from the same spot, set a floor no single number can beat: 1 per row, 200 / 6,400 = 0.031 over the recording. The exact-view mean heads finished at 0.041 to 0.048.

**Argmax commits by not choosing.** In the middle of the road at step 8, the exact-view choice heads gave left 0.43 to 0.70, right 0.28 to 0.54, and straight 0.01 to 0.04, close to the recording's 50/50. Argmax takes whichever is higher and takes it every time it sees the same thing. With the exact view, the side depended on where the car started: the five copies passed left on 287 and right on 213 of their 500 episodes. With the rounded view every start looks the same, so each copy always went the same way. Four copies passed on the left on all 100 episodes and one on the right on all 100. Every episode got home, but each copy copies only one of the two drivers, and noise in training picked which.

**Sampling switches sides.** With the rounded view, 242 of the 500 sampled episodes switched between left and right near the middle, and 240 of the 253 wall hits came after a switch. A step to the side moves the car 0.15, which still rounds to 0, so the next step is another coin flip, and the paths zigzag around the middle until the road runs out. With the exact view, a step to the side shows, the rows there say keep going, and the copy keeps going: only 8 episodes switched. Its wall hits came from something else, turning back toward the middle too soon (55 of 64), which the gotcha below explains.

**A plan commits for four steps.** Drawing four steps at once took the rounded-view copies from 49.4% to 85.6%, and the episodes that switched sides from 242 to 19. A plan drawn at step 8 is four steps to one side, 0.6, far enough that the rounded view shows the car off the middle, where the rows hold only one driver. The plan head didn't reach argmax's 100% in either view. Most of its wall hits turned back too soon (53 and 54), and 15 and 8 turned out a step late.

**CartPole can't show any of this.** With `--cartpole`, the saved expert (seed 2 here) and the next seed that passes (seed 4) pick different pushes at 48.2% of the steps in five episodes of each. Mixed both ways, they still balanced for all 500 steps on all 20 starts: switching between them at random every step, and pushing with the average of their two pushes, which is no push at all wherever they disagree.

### Gotcha

Sampling pays for every bit of probability the head puts in the wrong place; argmax only pays when the wrong answer wins. Most wall hits of the exact-view sampled copies, and of the plan copies in both views, weren't a choice of side at all. One step before the wall, the copy steered back toward the middle, which the drivers only do after the wall. On the recording's rows at step 15, where the drivers never turn back, the exact-view choice heads gave turning back 9.8% on average (5.2% to 12.8% across copies), and 6.4% with the rounded view. One step later, where the drivers always turn back, they gave it 94%. The network sees the step as one number, step / 32, and doesn't draw a sharp line between "keep going out" at step 15 and "come back" at step 16. Argmax never picks a 10% answer, so its copies never turned back early. A copy that draws from the head draws it about one time in ten, and with one step to spare, one early turn back is a crash. A plan drawn at step 12 covers steps 12 to 15 and can take its last step from the plan the drivers start at step 13, which turns back at step 16. Whether a sharper step input, such as one input per step, removes these early turn backs wasn't measured.

## Watching it

**Live view.** `--live` opens a page in your browser. As each copy finishes training, its four ways of playing drive the same 20 episodes on four roads, one under the other, each episode from the same start with the same wind, next to dashed lines showing what the left and right drivers did from that start. Beside each road is what that head says at the current step: the mean head's number on a line from full left to full right, the choice head's odds for left, straight and right with the one played filled in, and the plan head's four drawn steps with the current one lit. In the rounded view, a hollow ring marks where the copy thinks it is. Buttons switch between the views and between the copies; a row of dots under each road shows how each episode ended, and clicking one plays it. These replays are seeded episode by episode, so they're not the scored episodes, and watching changes nothing in the scores. Like every run, it writes `results/fork_run.json`, so a quick look with `--seeds 1` replaces the five-seed file.

**Stepping through one update.** `--trace mean` or `--trace choice` records seed 0's mean or choice head into `runs/fork_HEAD_VIEW_seed0.jsonl` and opens the [nnviz](../../nnviz/README.md) viewer on it, with the same four stages as [Behaviour cloning](README.md#watching-it). It traces the rounded view unless `--trace-view exact` says otherwise. In the rounded view many rows look exactly alike, so the panel also counts the recorded rows that look exactly like the one being followed, and how they steer. The plan head can't be traced: nnviz draws every output, and it has 81. A traced run writes `fork_run.json` to `runs/`, so it doesn't replace the five-seed file.

![nnviz on the mean head in the rounded view, Backprop stage at epoch 81: at step 8, seen in the middle of the road, the row says left; the head steers −0.029, so the gradient at its output is +1.94, and the 200 rows that look the same average 0](img/trace-fork-mean.png)

*Seed 0's mean head in the rounded view at epoch 81, Backprop. At step 8 with the car seen in the middle, 200 recorded rows look exactly like this one: 100 from the left driver steering left and 100 from the right driver steering right, so their average is 0. This row says left and the head steers −0.029, so the gradient is +1.94, pulling the steering toward −1. The rows that say right pull just as hard the other way. The step that followed moved the steering on this row to −0.022: toward their average of 0, not toward this row's label.*

![nnviz on the choice head at the same step, Backprop stage: probabilities 0.53 left, 0.07 straight and 0.40 right, gradients −0.47, +0.07 and +0.40, next to the look-alikes' shares of 0.5 left and 0.5 right](img/trace-fork-choice.png)

*The choice head at the same step, Backprop. It gives this row 0.53 left, 0.07 straight and 0.40 right, close to how the look-alikes steer: half left, half right. The gradient raises left and lowers the other two; a look-alike that says right does the opposite. Neither side wins, so both stay in the head. Sampling draws from those odds, and argmax has to pick one.*

## How the code fits together

**The data.** The left driver plays 100 episodes from seed 1000 and the right driver 100 from seed 2000, each recorded with `bc.rollout`, and `aggregate` joins them: 200 episodes, 6,400 rows. An observation is the car's sideways position and its step divided by 32. The recorded action is the driver's steering: −1, 0 or +1.

**The copies.** For each view and each of five seeds, three networks train on the whole recording. Each has the DQN's two hidden layers of 64, and trains for 150 passes with Adam (learning rate 0.001, batches of 256):

- **Input:** the observation through the view: as it is, or with the position rounded to the nearest 0.5.
- **Output and target:** mean head, one number against the steering, with squared error. Choice head, three scores against left, straight or right, with cross-entropy. Plan head, 81 scores against the next 4 steering values of the same episode coded as one number (steps past the end count as straight), with cross-entropy.

**The scores.** Each copy plays the same 100 evaluation episodes from seed 30000. The draws for sampling come from their own generator, seeded 40000 plus the copy's seed. An episode that hits the wall is put down to switching sides if its steering changed direction (at least halfway each time) while near the middle, within 0.5; else to turning back, if it ever steered at least halfway toward the middle from 0.5 or further out; else to being too slow.

**The files.**

- `fork.py` holds the task (`Fork`), the two drivers, `drive`, which plays episodes like `bc.rollout` but keeps the exact positions and how each episode ended, and `coarse`, the rounded view.
- `heads.py` codes plans (`plan_targets`, `plan_steers`), trains any of the three heads (`train`), and turns them into players: `mean_policy`, `argmax_policy`, `sample_policy` and `plan_policy`. With a `trace` path, `train` records the mean or choice head's updates for nnviz (`viz.py`), handing its loss to the watcher so it sees each batch's labels.
- `run_fork.py` records the drivers, trains and plays every copy for every view and seed, sorts the wall hits (`switches`, `turned_back`, `cause`), prints a table per view and writes `results/fork_run.json`. `--cartpole` adds the CartPole check, pushing with a fraction of CartPole's usual push (`play_cartpole`). `--live` sends each copy's replays (`live_episodes`, built from `playback`) to `fork_live.html`, served through DQN's `live.py`. `--trace` passes the trace arguments to seed 0's chosen head (`copies`, `run_view`).

## How it's checked

- **The task.** Steering moves the car by exactly 0.15 per unit and the wind is one draw per step whatever the steering, so cars that start alike and steer differently end exactly as far apart as their steering says. Steering is clipped to [−1, 1]. The wall only stands at step 16: a car can cross the middle before it or after it. Leaving the road ends the episode, and the last step ends it home or lost. Seeding works as in any gymnasium environment.
- **The drivers.** Both go straight before step 8 wherever they are, turn out to their side until clear even from the wrong side of the middle, and come back after the wall, but not if the wind has blown them past the middle. Each is the other's mirror image. Each gets home on 200 episodes out of 200, past the wall on its own side.
- **Playing and the view.** `drive` plays exactly the episodes `bc.rollout` records, and the positions it keeps match the recorded observations. `coarse` rounds only the position, halves to even, and leaves its input alone.
- **The heads.** These checks run on small hand-made recordings:
  - Plan codes come back out unchanged for every plan of 1, 2 and 4 steps, pad with straight at the end of an episode, and never read into the next episode.
  - A mean head trained on one situation steered left and right equally often learns 0, and three to one learns −0.5. Its loss settles at the variance of the labels, 1 and 0.75, the floor squared error can't go below.
  - A choice head on the same data learns the two frequencies, and its loss settles at their entropy.
  - A plan head fits the plan codes of a small recording exactly.
  - Training goes through the view: a choice head trained on the rounded view can't tell positions −0.1 and +0.1 apart, where one trained on the exact view can. The same seed trains the same network, and the mean head's loss is `F.mse_loss`.
- **The players.** The mean player clips. Argmax takes the largest score. The sampling player's choices match the softmax over 20,000 draws, and the same generator seed repeats them. The plan player asks the network once every 4 steps and follows the plan in between, whatever the network would now say, and shows the plan it's following.
- **The run script.** Hand-made episodes check how wall hits are sorted, and which side and how many switches are counted. Pushing CartPole with a fraction of its usual push matches doing it by hand. Watching changes nothing: the scores come out the same with and without the live view, and the scored players' draws are untouched by the replays. Every replayed episode of every copy and both drivers starts from the same place.
- **Tracing.** Tracing a head changes neither its losses nor its weights, and a run's scores come out the same with and without it. Retraining a head by hand, batch by batch, every recorded row shows its own label from the batch, not a look-alike's, with that batch's loss before and after the step. The look-alike counts match the recording. The mean head's gradient is twice its error, the choice head's is the softmax minus the label, and only seed 0's chosen head is recorded.
- **In the runs.** Both drivers get home on all 100 evaluation episodes, which is the ceiling.

## Builds on

- [Behaviour cloning](README.md): `rollout` and `Demos`, the recording.
- [DAgger](dagger.md): `aggregate`, which joins two recordings.
- [Fitting Q* with a network](../q_regression/README.md): `make_loader` and `train_epochs`, the loader and training loop.
- [DQN](../dqn/README.md): the network shape, and the experts for the CartPole check.
- [nnviz](../../nnviz/README.md): the viewer behind `--trace`.

## References

- Bishop (1994), *Mixture Density Networks*: a network trained on squared error learns the average of the targets for each input, which fails when one input has several right answers.
- Shafiullah, Cui, Altanzaya and Pinto (2022), *Behavior Transformers: Cloning k modes with one stone*: behaviour cloning with a choice over action bins plus a small correction, to keep several ways of acting apart.
- Zhao, Kumar, Levine and Finn (2023), *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*: ACT, which predicts a chunk of actions at once.
- Chi et al. (2023), *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*: drawing whole action sequences from a diffusion model, so several ways of acting can be represented and one is followed for several steps.
