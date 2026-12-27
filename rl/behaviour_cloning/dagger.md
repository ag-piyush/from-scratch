# DAgger: asking the expert where the copy goes

[Measuring the drift](distribution-shift.md) found the problem. A copy trained only on the expert's situations ends up, when it plays, in situations of its own, and there the expert would have acted differently far more often. More recordings of the expert don't reach those situations, because the expert never gets itself into them. DAgger (Dataset Aggregation) collects labels exactly there. It lets the copy play, asks the expert what it would have done at every step the copy reached, and trains the next copy on those answers as well.

## The idea

```
expert's episodes ────────────────────┐
                                      ▼
                        every labelled step so far ──fit──▶ copy
                                      ▲                      │
                                  aggregate               rollout (the copy plays)
                                      │                      │
         the expert's answer at every step ◀──relabel(expert)┘
```

- **Start as behaviour cloning.** Round 0 trains a copy on the expert's own episodes, exactly as in [Behaviour cloning](README.md).
- **Let the copy play.** Each round, the latest copy plays a few episodes on its own. Its choices decide where it goes, mistakes included, so these are the situations it will actually meet.
- **Ask, don't hand over the controls.** At every step the copy reached, the expert is asked what it would have done (`relabel`). The copy's action is the one played; the expert's answer becomes the label. If the expert drove instead, the recording would show the expert's situations again, which behaviour cloning already has.
- **Keep everything.** The new steps join every step labelled so far (`aggregate`), and a fresh copy trains on the lot. Training on the new steps alone would teach the copy the places it drifted to and lose the expert's own path, where every episode starts.
- **Repeat.** The new copy plays differently, so it drifts somewhere new, and the next round labels that. Over the rounds the data fills in around the places copies actually go.

Ross, Gordon and Bagnell (2011) showed what this buys. Because the copy trains on situations its own play produces, the damage from a per-step error rate grows in step with the episode's length T, not with T² as it can for behaviour cloning, where mistakes compound. The price is paid by the expert: it has to answer on demand, round after round, for any situation, including ones it would never get itself into. A saved network can do that. A person labelling recordings afterwards finds it hard. A fixed dataset with nobody to ask can't do it at all, and that's the setting offline reinforcement learning works in.

The paper also lets the expert drive some of the time in early rounds. Here the copy drives every round after round 0, a choice the paper reports works well.

## Run it

```bash
uv run pytest rl/behaviour_cloning/test_dagger.py rl/behaviour_cloning/test_run_dagger.py
uv run python -m rl.behaviour_cloning.expert                             # once, if there's no saved expert yet
uv run python -m rl.behaviour_cloning.run_dagger                         # 5 expert episodes, then 5 rounds of 2
uv run python -m rl.behaviour_cloning.run_dagger --demos 1               # start from a single expert episode
uv run python -m rl.behaviour_cloning.run_dagger --rounds 8 --episodes 1 # more, smaller rounds
uv run python -m rl.behaviour_cloning.run_dagger --seeds 1 --trace       # step through the last copy's training updates in nnviz
```

## What happened

Asking the expert about the copy's own steps worked. Giving the copy more of the expert's own episodes barely did. After five rounds, DAgger's copies last 496.9 steps on average and 87 of their 100 evaluation episodes reach 500. The copies given three times as many expert episodes last 405.2, and only 8 of their 100 reach 500, fewer than the 20 they started with. These are the same expert and the same starting copies as in [Behaviour cloning](README.md#what-happened); the numbers are in `results/dagger_run.json`.

![Two charts over five rounds. Return: DAgger climbs from 383 to 478 after one round and ends at 497, close to the expert's 500, while the copies given more expert episodes wander between 405 and 445 and end at 405. How often the expert would have pushed the other way on the copy's own steps: DAgger falls from 37% to 12%, below the 14% the expert disagrees on its own held-out steps, while the more-demos copies level off around 27%](img/dagger.png)

*Mean over five copies; the band is ± 1 standard error. The dashed line on the right is how often the expert disagreed with the round-0 copies on the expert's own held-out steps.*

| Round | DAgger labels | DAgger return | DAgger disagreement on its own steps | DAgger held-out accuracy | More demos labels | More demos return | More demos disagreement on its own steps | More demos held-out accuracy |
|---|---|---|---|---|---|---|---|---|
| 0 | 2,500 | 382.6 ± 15.7 | 37.4% | 86.1% | 2,500 | 382.6 ± 15.7 | 37.4% | 86.1% |
| 1 | 3,295 | 478.2 ± 11.4 | 26.6% | 86.4% | 3,500 | 422.6 ± 25.0 | 35.0% | 87.8% |
| 2 | 4,247 | 482.3 ± 6.3 | 22.9% | 87.8% | 4,500 | 445.2 ± 13.3 | 29.8% | 89.4% |
| 3 | 5,224 | 486.7 ± 7.2 | 20.5% | 88.6% | 5,500 | 417.1 ± 31.6 | 28.0% | 89.8% |
| 4 | 6,191 | 496.5 ± 2.7 | 13.6% | 91.0% | 6,500 | 412.8 ± 20.0 | 28.9% | 89.9% |
| 5 | 7,184 | 496.9 ± 2.7 | 11.9% | 91.1% | 7,500 | 405.2 ± 12.5 | 27.1% | 90.7% |

Labels are the rows each copy trained on, averaged over the five seeds. Returns are mean ± 1 standard error over the five copies.

**One round of asking beats three times the expert's data.** DAgger's first round added about 800 labelled steps, from two of the copy's own episodes, and lifted the return from 383 to 478. The more-demos copies got 1,000 new labels from two expert episodes and reached 423. After five rounds and 5,000 new labels they're at 405, no better than after one. The expert's extra episodes show it the same kind of situations again, pole upright and cart near the middle, not the ones the copy drifts into.

**The gap between the two tests closes.** At round 0 the expert would have pushed the other way on 37.4% of the copy's own steps and 13.9% of its own held-out steps, a gap of 23.5 points ([Measuring the drift](distribution-shift.md#what-happened)). After five rounds of DAgger it's 11.9% against 8.9%; with more demos, 27.1% against 9.3%. Once the copy's own situations are in its training data, playing alone stops being a test on unfamiliar ground.

**Held-out accuracy can't tell them apart.** Both end near 91% (91.1% for DAgger, 90.7% for more demos), although the more-demos copies trained on three times as many of the expert's own steps. As in [Behaviour cloning](README.md#what-happened), matching the expert on its own situations says little about how a copy plays.

### Gotcha

More of the expert's episodes can make a copy worse. Seed 0's copy lasted 435 steps on 5 expert episodes and 381 on 15. Over rounds 1 to 5, 21 of the more-demos copies' 500 evaluation episodes ended within 37 steps, the pole falling almost at once, 7 of them from the same starting position. No DAgger copy, round 0 included, ever ended an episode before step 284. Behaviour cloning promises nothing about the situations the copy reaches, because none of its data comes from there, and each retrain can land somewhere new. DAgger's copies settle down instead (± 2.7 against ± 12.5 at round 5), plausibly because every round adds labels exactly where the newest copy goes.

## Watching it

`--trace` records seed 0's last DAgger copy, the one trained on the expert's 5 episodes and every round's labelled steps, into `runs/bc_dagger_seed0.jsonl`. It opens the [nnviz](../../nnviz/README.md) viewer on it, with the same four stages as [Behaviour cloning](README.md#watching-it). The panel says who played the row being followed, the expert or a copy in some round. The expert labelled every row.

![nnviz on the last DAgger copy, Batch stage at epoch 17: a row from a copy's own episode in round 1, step 228 of 377, with the cart 1.44 right of centre, labelled right by the expert](img/trace-dagger.png)

*Seed 0's last copy at epoch 17, Batch. This row comes from a copy's own episode in round 1 (played by the round-0 copy), at step 228 of an episode that ended at 377, with the cart 1.44 right of centre. In the run shown here, the expert's own 5 episodes never take the cart past 1.23, so behaviour cloning had no row like this. The copies' episodes reached 2.40, the edge of the track. DAgger has the expert's answer here (right), and by this epoch the copy agrees.*

## How the code fits together

**The comparison.** DAgger is run next to the obvious alternative: give behaviour cloning more of the expert's episodes. Both start from the same copies as `run.py` (the same 5 expert episodes, the same held-out split, the same seeds), so their round 0 is the copy from [Behaviour cloning](README.md#what-happened). In each round, each method gets the same number of new episodes:

- **DAgger:** the latest copy plays them, and the expert labels every step.
- **More expert demos:** the expert plays them itself. That's ordinary behaviour cloning with a bigger recording.

Every step the expert answers for is one label. An expert episode always lasts 500 steps, while a copy's episode can end sooner, so in any round DAgger has at most as many labels as the more-demos copy, and often fewer.

**The scores.** Every copy, from both methods and every round, is scored on the same 20 evaluation episodes:

- **Return:** how long it keeps the pole up, at most 500.
- **Disagreement on its own steps:** how often the expert would have pushed the other way at a step the copy reached, as in [Measuring the drift](distribution-shift.md).
- **Held-out accuracy:** how often it picks the expert's action on the expert's held-out episodes, as in [Behaviour cloning](README.md).

**The files.**

- `dagger.py` holds `aggregate`, which joins two recordings and renumbers the second one's episodes to follow the first's, and `dagger`, the loop, which returns every round's copy along with the data it trained on (`Round`).
- `run_dagger.py` builds the starting data exactly as `run.py` does, runs `dagger` and the more-demos copies for each seed, scores every copy with `score`, prints one table row per round, and writes `results/dagger_run.json`. `dagger_who` says who played and who labelled each episode, for `--trace`.

## How it's checked

- **Joining recordings.** `aggregate` keeps the old rows first, renumbers the new episodes by the old recording's episode count (not its row count), joins the returns in order, leaves both inputs alone, and works onto an empty recording.
- **The loop.** These checks run on a scripted environment whose observations say which episode and step they come from, with stand-in copies that always push the same way and an expert that follows a simple rule. Round 0 trains on the expert's episodes alone. Each round's data starts with the previous round's, row for row. The new rows are exactly the steps the latest copy played, labelled with the expert's rule. The environment only ever receives the copy's actions. Each round's first reset gets its own seed. The expert's weights never change, and nothing it computes is recorded for autograd. Zero rounds never touches the environment.
- **On CartPole.** With real training, the data grows every round, every label is the expert's, and the same seed gives the same data.
- **The run script.** `score` matches a replay of the copy's own episodes, and an expert scored against itself never disagrees. `dagger_who` gives one entry per episode of the last round's data: the expert's episodes, then each round's copy episodes, all labelled by the expert.
- **In the runs.** Round 0 is the same copies as `run.py`, so its numbers match [Behaviour cloning](README.md#what-happened). The expert's own return on the evaluation episodes is the ceiling.

## Builds on

- [Behaviour cloning](README.md): the expert, its recordings, the split by episode, training a copy and scoring it.
- [Measuring the drift](distribution-shift.md): `relabel`, and disagreement on the copy's own steps.

## References

- Ross, Gordon and Bagnell (2011), *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*: DAgger, and why training on the copy's own situations turns the T² into T.
