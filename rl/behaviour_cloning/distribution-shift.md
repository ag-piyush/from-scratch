# Measuring the drift

The copies in [Behaviour cloning](README.md) pick the expert's action 86% of the time on episodes they never trained on, yet most of them fail when they play alone. This page measures why. It lets each copy play, asks the expert what it would have done at every step the copy reached, and shows where and when the two part ways.

## The idea

### Why the two tests disagree

Every row the copy trains on, and every row its accuracy is measured on, comes from a situation the expert's own play led to. When the copy plays, its own choices decide where it goes. One push the expert wouldn't have made puts the cart and pole somewhere slightly unusual, a situation no recording covers. There the copy is guessing, so its next push is more likely to be wrong too, which takes it somewhere stranger still. Mistakes feed on each other. The copy is trained on the expert's situations and tested on its own, and its own actions decide what those are. This is called distribution shift, or compounding errors.

A small example shows the size of the effect. Say the copy gets 10% of steps wrong and an episode lasts 10 steps. If every mistake were corrected straight away, that would cost about 1 step. In the worst case for a copy, where its first mistake ruins every step after it, the chance of having slipped by step t is 1 − 0.9^t, and adding that up over the 10 steps loses about 4.1 steps. Same accuracy, four times the damage, and the gap widens as episodes get longer. Ross and Bagnell (2010) proved the general version: an error rate ε per step on the expert's situations can cost up to about εT² over T steps, against εT if mistakes didn't compound.

### Measuring it

```
copy's own episodes (the copy plays, rollout records it)
   ├── relabel(expert) ──▶ did the expert disagree? (one yes/no per step) ┐
   ├── steps_to_end ─────▶ steps left in the episode ─────────────────────┤
   └── distance_to_data ─▶ distance to the nearest training row ──────────┤
                                                                          ▼
                                                                     rate_by_bin ──▶ how often the expert disagrees, per bin
```

- **Ask the expert about the copy's situations.** `relabel` takes a recording and replaces every action with the one a network would choose in that row's situation. Run on the copy's own episodes with the expert as the network, it gives the expert's answer at every step the copy actually played. Where it differs from what the copy did, the two disagree.
- **Line failures up at their end.** `steps_to_end` counts, for each step, how many steps of its episode come after it. Episodes fail at different times, so "step 300" means something different in each; "10 steps before the end" means the same thing in all of them: just before the pole fell or the cart left the track. Counting from the start would also mix things up another way, because only long episodes reach the late steps, and long episodes are the good ones.
- **Measure how far from the recordings.** `distance_to_data` finds, for each situation, the nearest training row, after dividing every feature by its spread in the training data. Without that, cart position (up to ±2.4) would drown out pole angle (within about ±0.21). A distance of 0 is a situation the copy trained on; a large one is somewhere the expert's recordings never went.
- **Count disagreement per bin.** `rate_by_bin` splits steps into bins by one of those numbers and reports, per bin, how often the expert disagreed and how many steps fell there. An empty bin reports nan, not 0: with no steps there, there's nothing to say.

## Run it

```bash
uv run pytest rl/behaviour_cloning/test_shift.py rl/behaviour_cloning/test_run_shift.py
uv run pytest rl/behaviour_cloning/test_bc.py -k relabel
uv run python -m rl.behaviour_cloning.expert              # once, if there's no saved expert yet
uv run python -m rl.behaviour_cloning.run_shift           # the same copies as run.py, 5 seeds
uv run python -m rl.behaviour_cloning.run_shift --demos 1 # copies of a single episode
```

## What happened

On the expert's own held-out episodes, the expert would have pushed the other way on 13.9% of steps. On the copies' own episodes it would have on 37.4%, between 2.1 and 3.1 times as often for every copy (13.9% ± 0.7% against 37.4% ± 0.8%, mean ± 1 standard error over five copies). These are the same expert and the same five copies as in [Behaviour cloning](README.md#what-happened); the numbers are in `results/shift_run.json`.

| Copy (seed) | Disagreement on the expert's held-out steps | Disagreement on the copy's own steps | Mean return | Episodes that reach 500 |
|---|---|---|---|---|
| 0 | 12.4% | 37.7% | 434.8 | 9 of 20 |
| 1 | 16.5% | 35.0% | 345.6 | 0 of 20 |
| 2 | 12.4% | 38.3% | 393.8 | 3 of 20 |
| 3 | 14.6% | 36.1% | 341.0 | 0 of 20 |
| 4 | 13.6% | 40.0% | 398.0 | 8 of 20 |

The shift is real, but it doesn't look like the copies wandering off and then guessing at random. Three things show it.

**Disagreement doesn't climb toward the failure.** In the 80 episodes that failed, it's already about twice the expert-state rate early on, rises to about 40% over the last 200 steps, and stays there. The 20 episodes that lasted all 500 steps disagree as much or more over their last 200 steps.

| Steps left in the episode | Episodes that failed | Episodes that reached 500 |
|---|---|---|
| 0–9 | 37.0% of 800 steps | 46.5% of 200 steps |
| 10–24 | 47.4% of 1,200 | 46.3% of 300 |
| 25–49 | 39.5% of 2,000 | 44.8% of 500 |
| 50–99 | 40.0% of 4,000 | 48.3% of 1,000 |
| 100–199 | 43.0% of 8,000 | 48.4% of 2,000 |
| 200–499 | 29.5% of 12,264 | 35.6% of 6,000 |

**Most of the gap is close to the recordings.** The copies do go where the expert's recordings never went: 3.5% of their steps are more than 2 standard deviations from every training row, and none of the expert's held-out steps are. But within 1 standard deviation, where nearly all steps of both kinds fall, the expert disagrees with the copy on 37.1% of the copy's steps and 14.0% of its own. Distance to the nearest training row, with all four features weighed alike, misses most of what makes the copy's situations different.

| Distance to the nearest training row | Expert's held-out steps | Copy's own steps |
|---|---|---|
| under 1 standard deviation | 14.0% of 12,325 | 37.1% of 35,376 |
| 1 to 2 | 6.3% of 175 | 45.3% of 1,538 |
| 2 or more | none | 38.4% of 1,350 |

**Disagreeing more doesn't mean playing worse.** The two copies that disagree least on their own steps, 1 and 3, are the two that play worst, and copy 4, which disagrees most, is one of the best. With five copies that's only a hint, but it points the same way as the 500-step episodes.

### Gotcha

A disagreement isn't a mistake. In many CartPole states both pushes are fine: with the pole upright and the cart near the middle, either push can be corrected on the next step. There the expert's two Q-values are nearly equal, so which one it picks is close to a coin flip, and the copy picking the other one costs nothing. Those steps still count as disagreements. That's how a copy that balances for all 500 steps can disagree with the expert on almost half its late steps. Counting disagreements shows that the copy's situations differ from the expert's, but it can't tell a harmful push from a harmless one. Weighing each disagreement by how much worse the copy's push is in the expert's eyes, the gap between the expert's two Q-values, would separate them.

## Watching it

The live view in [Behaviour cloning](README.md#watching-it) already shows this for one episode per copy: as the copy plays, the expert is asked at every step what it would have done, and a strip marks each step where the answers differ. `run_shift.py` does the same over every evaluation episode and every copy, and counts.

## How the code fits together

**What's measured, per copy.**

- **On the expert's held-out episodes:** at every step, does the copy's top action differ from the expert's? This is one minus the held-out accuracy that `run.py` reports.
- **On the copy's own episodes:** the copy plays 20 greedy episodes from the same starting positions `run.py` uses, and at every step it reached, the expert is asked what it would have done. A step counts as a disagreement when the answers differ.
- **Two breakdowns,** pooled over all copies: the copy's own steps by steps left in the episode, separately for episodes that failed (pole down or cart off the track before 500) and episodes that lasted all 500 steps; and both sets of steps by distance to the nearest training row, in bins of under 1, 1 to 2, and 2 or more training standard deviations.

**The files.**

- `bc.py` has `relabel`, next to the recording tools it works with.
- `shift.py` holds `steps_to_end`, `distance_to_data` and `rate_by_bin`.
- `run_shift.py` trains the same copies as `run.py` (same recordings, split and seeds), measures each one with `measure`, prints the overall rates and the two tables, and writes `results/shift_run.json`.

## How it's checked

- **Asking the expert.** `relabel` changes only the actions, leaves the recording it was given untouched, records nothing for autograd, and gives back exactly the actions a network played when asked about its own CartPole episodes.
- **Steps left.** `steps_to_end` is checked on hand-built episode layouts, including one-step episodes, one long episode, and episodes numbered out of order.
- **Distance.** `distance_to_data` is checked on hand-worked examples, one for each way to get the scaling wrong (no scaling, scaling only one side, multiplying instead of dividing, the wrong feature), that it's Euclidean and to the nearest row, that it leaves its inputs alone, and against a brute-force distance table at CartPole's size.
- **Bins.** `rate_by_bin` puts a value on an edge into the upper bin, leaves out values outside every bin, takes `inf` as an open top edge, and reports an empty bin as nan with a count of 0.
- **The run script.** An expert measured against itself never disagrees; on held-out rows the disagreement is exactly one minus `accuracy`; and on the copy's own episodes, every per-step number lines up with a replay of the same episodes.

## Builds on

- [Behaviour cloning](README.md): the expert, its recordings, the split by episode, and the copies.

## References

- Ross and Bagnell (2010), *Efficient Reductions for Imitation Learning*: why a copy's mistakes compound, and the εT² bound.