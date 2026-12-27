# Mixed-quality recordings: copying when not every driver is good

Everything else in this folder copies one driver, the expert, so every label is a good push. Real recordings are rarely like that. A log holds whatever was driving at the time: people of different skill, older versions of a controller, an agent's episodes from while it was still learning. Behaviour cloning has no idea who drove a row. It learns which push the recording made most often in each kind of situation, so mixing in a worse driver changes what it copies. This page measures how much, and tries the simplest fix: train only on the best episodes.

## The idea

```
expert's episodes ──────┐
                        ├─ aggregate ─▶ mix ─ best_episodes(f) ─▶ best episodes, at least f of the rows ─ train_bc ─▶ copy
weak driver's episodes ─┘                     (f = 1 keeps every row: plain behaviour cloning)
```

- **Behaviour cloning holds a vote.** Cross-entropy fits how often each push appears in each kind of situation, and the copy plays the more frequent one. Where the expert's rows outnumber the weak driver's, the copy pushes like the expert. Where the weak driver's rows outnumber the expert's, it pushes like the weak driver. In situations only the weak driver ever reached, there's nobody else to copy. So the result is a patchwork of the two drivers, not an average of their scores.
- **Random slips wash out, habits don't.** If the bad rows came from an expert that sometimes pushed at random, the expert would still win the vote in every situation. What gets copied is a weak driver's systematic choices. Both weak drivers here are systematic and each looks at one number: `lean_driver` pushes toward the side the pole leans, and `swing_driver` toward the side it's turning.
- **Every episode comes with a grade.** A recording from a reinforcement learning environment keeps its rewards, so every episode has a return. Filtered behaviour cloning ranks the episodes by return, takes the best ones until they hold a chosen share of the rows (`best_episodes`), and trains on those alone. Taking every row is plain behaviour cloning. The Decision Transformer paper (Chen et al., 2021) ran this as "percentile behaviour cloning", %BC.
- **Filtering has costs.** It throws data away, so the copy trains on fewer rows and has no labels at all in the situations only the dropped episodes reached. A return also grades a whole episode, so a good push inside a bad episode goes too. Keep too little and the copy has too few rows. Keep too much and the weak driver gets back in. Picking the share needs trial runs in the environment, which a truly offline setting doesn't allow.

There are two other ways to use the grade, not built here:

- **Condition on it instead of dropping.** Give the network the return still to come as an extra input, train on every row, and at test time ask for a high one. That's the idea behind the Decision Transformer.
- **Grade each push, not each episode.** Weight every row by how much better its push was than what usually happens from that situation, the advantage A(s, a) = Q(s, a) − V(s). A good push in a bad episode then still counts, and good pieces of different episodes can be joined. That's how implicit Q-learning (IQL) gets its policy, after first learning Q and V from the recording.

## Run it

```bash
uv run pytest rl/behaviour_cloning/test_mixed.py rl/behaviour_cloning/test_run_mixed.py
uv run python -m rl.behaviour_cloning.expert                       # once, if there's no saved expert yet
uv run python -m rl.behaviour_cloning.run_mixed                    # both weak drivers, 5 seeds
uv run python -m rl.behaviour_cloning.run_mixed --drivers swing    # one weak driver
uv run python -m rl.behaviour_cloning.run_mixed --weak 0,1,2,4,8   # more mixes
uv run python -m rl.behaviour_cloning.run_mixed --drivers lean --weak 1 --keep 1 --seeds 1 --trace   # step through one copy's updates in nnviz
```

## What happened

A weak driver did far more damage than its share of the rows suggests, and how much depended on the driver. With half its rows from the lean driver, plain behaviour cloning didn't land halfway between the two drivers. Its copies played like the lean driver: 45.3 steps on average, against the lean driver's own 42.3 and 382.6 for copies of the expert alone. With half from the swing driver, the copies landed near the swing driver, at 223.4 against its 204.4. Keeping only the best episodes brought the copies back to the expert-only level once the weak episodes were gone, but not above it. The expert and its 5 training episodes are the same as in [Behaviour cloning](README.md#what-happened); the numbers are in `results/mixed_run.json`.

![Two charts. Left: return against the weak driver's share of the training rows, for copies that all hold the expert's 5 episodes. The lean driver's line falls from 383 at 0% to 248 at 20% and 45 at 50%, then stays at the lean driver's own 42. The swing driver's line stays near 365 up to 25%, then drops to 223 at 50% and 207 at 80%, next to the swing driver's own 204. Right: every evaluation episode's return for copies with no lean rows, 3%, 20% and 50% lean rows. With none, all 100 episodes last 284 steps or more. At 3%, 7 end before step 100. At 20%, the episodes split into two groups, 51 ending before step 100 and most of the rest lasting 300 or more. At 50%, all 100 end before step 100](img/mixed.png)

*Mean over five copies; bars are ± 1 standard error. Left: every point holds all 2,500 of the expert's rows, from plain or filtered behaviour cloning. Right: 20 evaluation episodes for each of the five copies.*

**Lean driver** (42.3 steps on its own):

| Weak rows | Every row (plain) | Best 50% of the rows | Best 25% | Best 10% |
|---|---|---|---|---|
| None | 382.6 ± 15.7 (2,500 rows, all expert) | 376.1 ± 29.9 (1,500, all expert) | 364.9 ± 28.0 (1,000, all expert) | 276.3 ± 28.8 (500, all expert) |
| As many as the expert's | 45.3 ± 2.5 (5,025, 50% expert) | 404.1 ± 12.2 (2,568, 97%) | 376.1 ± 29.9 (1,500, 100%) | 364.9 ± 28.0 (1,000, 100%) |
| Four times the expert's | 42.8 ± 0.7 (12,509, 20%) | 51.2 ± 3.1 (6,262, 40%) | 247.9 ± 28.1 (3,143, 80%) | 376.1 ± 29.9 (1,500, 100%) |

**Swing driver** (204.4 steps on its own):

| Weak rows | Every row (plain) | Best 50% of the rows | Best 25% | Best 10% |
|---|---|---|---|---|
| None | 382.6 ± 15.7 (2,500 rows, all expert) | 376.1 ± 29.9 (1,500, all expert) | 364.9 ± 28.0 (1,000, all expert) | 276.3 ± 28.8 (500, all expert) |
| As many as the expert's | 223.4 ± 11.5 (5,117, 49% expert) | 366.4 ± 21.2 (2,791, 90%) | 376.1 ± 29.9 (1,500, 100%) | 364.9 ± 28.0 (1,000, 100%) |
| Four times the expert's | 207.3 ± 3.1 (12,717, 20%) | 242.8 ± 9.4 (6,469, 39%) | 363.3 ± 23.3 (3,316, 75%) | 376.1 ± 29.9 (1,500, 100%) |

Each cell is the mean return ± 1 standard error over five copies, then the rows trained on and the share of them from the expert. Cells that keep the same expert episodes and nothing else train exactly the same copies, so their numbers repeat.

**The lean driver takes over.** With half the rows from the lean driver, all 100 evaluation episodes ended before step 100. On 59 of them the copy lasted exactly as many steps as the lean driver itself does from the same start, and on 85 of them with four times as many lean rows. The copy isn't a blend of the two drivers: from most starts, it plays the lean driver's episode. With a fifth of the rows from the lean driver (four times the rows, best 25% kept), the episodes split in two: 51 of 100 ended before step 100, and most of the rest lasted 300 steps or more. Even one lean episode, 68 rows or 3% of the data, put 7 early collapses into 100 episodes, the shortest 40 steps, where the expert-only copies never ended before step 284. Their mean isn't lower (404.1 against 382.6) only because more of their other episodes reached 500 (40 against 20).

**The swing driver pulls the copies toward itself, more gently.** With half the rows from the swing driver, the copies scored 223.4. With four times as many, they scored 207.3, and on 51 of 100 episodes they lasted exactly as long as the swing driver itself. With a quarter of the rows from the swing driver, the copies still reached 363.3, close to the expert-only 382.6. A fifth of the rows from the lean driver had cut that to 247.9.

**Filtering works once the weak episodes are out, and costs data past that.** Every mix filtered down to expert episodes alone came back to the expert-only range: 364.9 to 376.1, with 2 or 3 of them. None clearly beat the copies trained on all 5 expert episodes. The best, 404.1, kept all 5 plus one lean episode, and the gap is inside the noise. Keeping too little loses data even with no weak driver at all: the single best expert episode gives 276.3. The share that works depends on the mix: with the lean driver, half the rows at the expert's size, a tenth at four times. Finding it took scoring every option in the environment, which a fixed recording with no environment to try doesn't allow.

**Held-out accuracy can't see any of this.** Every copy that held all 5 expert episodes picked the expert's action on 84% to 87% of the expert's held-out steps, whether it lasted 382.6 steps or 42.8. Those steps are the expert's own situations, pole upright and cart near the middle, where the expert's rows outnumber the weak driver's. As in [Behaviour cloning](README.md#what-happened), matching the expert on its own situations says little about how a copy plays.

### Gotcha

The share of the rows hides where the rows sit. Every episode starts with the pole upright near the middle, so every episode adds an opening, however long it lasts. Matching the expert's 2,500 rows takes the lean driver 59 episodes, so in the opening its rows outnumber the expert's, which come from only 5 starts. The rest of its rows sit in the leaning, falling situations that follow, which the expert's episodes rarely visit. That plausibly explains the results above. The copies still match the expert on the expert's own steps, yet replay the lean driver's whole episode from the start. At 80% expert rows, almost every episode goes one of two ways: lost in the opening like the lean driver, or past it and on like the expert. The swing driver needs only 13 episodes for the same rows, and its 200-step episodes spread them out, so it gets far fewer openings. This wasn't measured directly. A check would compare each copy's pushes with each driver's over the first steps of its episodes.

## Watching it

`--trace` records seed 0's copy in the first mix that holds a weak driver's rows into `runs/bc_mixed_seed0.jsonl`. It opens the [nnviz](../../nnviz/README.md) viewer on it, with the same four stages as [Behaviour cloning](README.md#watching-it). Pick the mix with `--drivers`, `--weak` and `--keep`, as in the command above. The panel says who drove the row being followed; each driver's rows are labelled with its own pushes.

![nnviz on a copy trained on the expert and the lean driver, half the rows each, Loss stage at epoch 17: on a lean driver's row the copy gives the label, left, a probability of 1 to five digits, and the row's loss is under one millionth, against a batch mean of 0.224](img/trace-mixed.png)

*The expert and the lean driver, half the rows each, plain behaviour cloning: seed 0's copy at epoch 17, Loss. On this lean-driver row the copy already gives the lean driver's push a probability of 1 to five digits, so the row's loss is under 10⁻⁶, against a batch mean of 0.224. In the run shown here, the trained copy gives the label a mean probability of 0.98 on the lean driver's rows and 0.88 on the expert's, and picks it on 98.8% of the lean rows against 92.6% of the expert's. It fits the lean driver's one-number rule more closely than the expert's pushes.*

## How the code fits together

**The data.** The expert's part is `run.py`'s recording: the same 5 training episodes and the same 5 held-out episodes. Each weak driver plays its own episodes from seed 5000 on. A mix is the expert's 5 episodes followed by the weak driver's first episodes, as many as it takes for the weak rows to reach a multiple of the expert's 2,500. The default multiples are 0 (the expert alone), 1 (about half the rows each) and 4 (the expert holds a fifth of the rows). A weak driver's bigger mix starts with the same episodes as its smaller one.

**The comparison.** Every mix is trained on four ways: every row (plain behaviour cloning), and the best episodes holding at least 50%, 25% and 10% of the rows (filtered behaviour cloning). Each is trained with five seeds, using the same network and settings as `run.py`.

**The scores.** Each copy is scored by its mean return over the 20 evaluation episodes and its accuracy on the expert's held-out episodes. The table also shows how many rows each copy trained on and what share of them came from the expert. That share is counted by running the same filter over a single column that marks who drove each row.

**The files.**

- `mixed.py` holds the two weak drivers and `best_episodes`.
- `run_mixed.py` records each weak driver (`record_rows`), cuts each mix in whole episodes (`first_rows`), filters it and counts the expert's rows (`filtered`), trains and scores every copy, prints one table per weak driver, and writes `results/mixed_run.json`. `who_drove` says who drove each episode of a filtered mix, for `--trace`.

## How it's checked

- **The drivers.** Each one pushes the right way whether the pole leans or turns left or right, even when every other number in the observation points the other way. Each pushes left at exactly zero and returns a plain int. On CartPole, every action it recorded is its own choice for that observation. The lean driver drops the pole within about 25 to 70 steps; the swing driver lasts about 140 to 290.
- **Keeping the best episodes.** These checks run on small hand-made recordings:
  - Episodes are ranked by return, not by length.
  - Equal returns go to the earlier episode, including among many episodes. Some sorts only keep equal values in order in short lists.
  - The stop counts rows, not episodes, and an episode that reaches the target exactly ends the taking. At least one episode is always taken.
  - The kept episodes come back in play order, renumbered, with their rows unchanged at any width and their types kept. The input is left alone.
  - A share outside (0, 1], including NaN, is refused, and so is an empty recording.

  On CartPole, a mix of short and long episodes, filtered to the long episodes' share of the rows, gives back exactly the long episodes.
- **The run script.** Recording a number of rows is one rollout, cut after the first episode that reaches it. Taking the first rows takes the fewest whole episodes, and refuses to take more rows than there are. Filtering a mix keeps the same rows as `best_episodes` and counts the expert's rows correctly. `who_drove` gives one name per episode of the filtered mix, and the episodes it names as the expert's hold exactly the expert rows that `filtered` counts.
- **In the runs.** With no weak rows, plain behaviour cloning trains `run.py`'s copies, so its number matches [Behaviour cloning](README.md#what-happened). Each weak driver's own return and the expert's are printed beside the tables.

## Builds on

- [Behaviour cloning](README.md): the expert, its recording, training a copy and scoring it.
- [DAgger](dagger.md): `aggregate`, which joins recordings and renumbers the episodes, and `first_episodes`.

## References

- Chen et al. (2021), *Decision Transformer: Reinforcement Learning via Sequence Modeling*: percentile behaviour cloning (%BC), which trains only on the best episodes by return, and conditioning on the return still to come.
- Fu et al. (2020), *D4RL: Datasets for Deep Data-Driven Reinforcement Learning*: offline datasets made from mixed sources, such as a medium-quality policy mixed with an expert, or an agent's whole replay buffer.
- Kostrikov, Nair and Levine (2021), *Offline Reinforcement Learning with Implicit Q-Learning*: a policy taken from the recording by advantage-weighted behaviour cloning.
