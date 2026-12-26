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
```

## How the code fits together

**The data.** The expert's part is `run.py`'s recording: the same 5 training episodes and the same 5 held-out episodes. Each weak driver plays its own episodes from seed 5000 on. A mix is the expert's 5 episodes followed by the weak driver's first episodes, as many as it takes for the weak rows to reach a multiple of the expert's 2,500. The default multiples are 0 (the expert alone), 1 (about half the rows each) and 4 (the expert holds a fifth of the rows). A weak driver's bigger mix starts with the same episodes as its smaller one.

**The comparison.** Every mix is trained on four ways: every row (plain behaviour cloning), and the best episodes holding at least 50%, 25% and 10% of the rows (filtered behaviour cloning). Each is trained with five seeds, using the same network and settings as `run.py`.

**The scores.** Each copy is scored by its mean return over the 20 evaluation episodes and its accuracy on the expert's held-out episodes. The table also shows how many rows each copy trained on and what share of them came from the expert. That share is counted by running the same filter over a single column that marks who drove each row.

**The files.**

- `mixed.py` holds the two weak drivers and `best_episodes`.
- `run_mixed.py` records each weak driver (`record_rows`), cuts each mix in whole episodes (`first_rows`), filters it and counts the expert's rows (`filtered`), trains and scores every copy, prints one table per weak driver, and writes `results/mixed_run.json`.

## How it's checked

- **The drivers.** Each one pushes the right way whether the pole leans or turns left or right, even when every other number in the observation points the other way. Each pushes left at exactly zero and returns a plain int. On CartPole, every action it recorded is its own choice for that observation. The lean driver drops the pole within about 25 to 70 steps; the swing driver lasts about 140 to 290.
- **Keeping the best episodes.** These checks run on small hand-made recordings:
  - Episodes are ranked by return, not by length.
  - Equal returns go to the earlier episode, including among many episodes. Some sorts only keep equal values in order in short lists.
  - The stop counts rows, not episodes, and an episode that reaches the target exactly ends the taking. At least one episode is always taken.
  - The kept episodes come back in play order, renumbered, with their rows unchanged at any width and their types kept. The input is left alone.
  - A share outside (0, 1], including NaN, is refused, and so is an empty recording.

  On CartPole, a mix of short and long episodes, filtered to the long episodes' share of the rows, gives back exactly the long episodes.
- **The run script.** Recording a number of rows is one rollout, cut after the first episode that reaches it. Taking the first rows takes the fewest whole episodes, and refuses to take more rows than there are. Filtering a mix keeps the same rows as `best_episodes` and counts the expert's rows correctly.
- **In the runs.** With no weak rows, plain behaviour cloning trains `run.py`'s copies, so its number matches [Behaviour cloning](README.md#what-happened). Each weak driver's own return and the expert's are printed beside the tables.

## Builds on

- [Behaviour cloning](README.md): the expert, its recording, training a copy and scoring it.
- [DAgger](dagger.md): `aggregate`, which joins recordings and renumbers the episodes, and `first_episodes`.

## References

- Chen et al. (2021), *Decision Transformer: Reinforcement Learning via Sequence Modeling*: percentile behaviour cloning (%BC), which trains only on the best episodes by return, and conditioning on the return still to come.
- Fu et al. (2020), *D4RL: Datasets for Deep Data-Driven Reinforcement Learning*: offline datasets made from mixed sources, such as a medium-quality policy mixed with an expert, or an agent's whole replay buffer.
- Kostrikov, Nair and Levine (2021), *Offline Reinforcement Learning with Implicit Q-Learning*: a policy taken from the recording by advantage-weighted behaviour cloning.
