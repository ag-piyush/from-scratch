# Tabular policy evaluation

**What it is:** exact and sampled policy evaluation for small MDPs stored as arrays (`p[s, a, s']`, `R[s, a]`). `policy_eval_linear` builds the policy's reward vector and transition matrix and solves (I − γ·P_π)·v = r_π. `mc_returns` estimates the same v by averaging returns from rollouts cut after a horizon H, which `horizon_for_tolerance` picks from a worst-case bound on what the cut can cost. Policy iteration, value iteration and TD(0), below, build on it.

**Checked against:** Sutton & Barto's Figure 3.2 (5×5 gridworld, random policy, γ = 0.9), to the book's printed precision and to 1e-4; hand-solved values for a 3-state MDP (stay / go / exit, with and without a leaky exit); the Bellman equation itself for a random policy; and Monte Carlo against the linear solve within 4 standard errors plus the cut's bound.

```bash
uv run pytest rl/tabular
```

**Result:** 56/56 pass. Linear solve vs Figure 3.2: max abs diff 0.050 (the book's rounding). Monte Carlo at the top-left cell: 3.30 ± 0.08 (N = 3000, H = 100) vs exact 3.309. Single returns have std 4.14, so a standard error of 0.1 needs ~1,700 episodes (~6,900 to land within ±0.1 at ~95%, i.e. 2 standard errors), and the cut at H = 100 costs at most 0.003. Prediction vs outcome: I guessed a neighbour of A would be the highest-value cell, thinking the +10 is paid on entering A. It's A itself (8.79), because R[s, a] pays for acting in s. It's below 10 because every action from A jumps to A′ on the bottom wall, where v = −1.35.

**Gotcha:** I dropped γ from `I − γ·P_π`, which solves the γ = 1 case. Every row of P_π sums to 1, so (I − P_π)·**1** = 0 and the matrix is singular. numpy raised `LinAlgError` on the tiny MDP, where the absorbing state's row is exactly zero, but on the gridworld it quietly returned values around −5.9 × 10¹⁴, because rounding hides the zero pivot. The Bellman-residual test caught it: a solve that runs without an error isn't proof it's right.

**References:** Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (2018), §3.5–3.6 and Example 3.5 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)); §5.1 for Monte Carlo prediction.

## Bellman operators

**What it is:** the three Bellman operators as array functions. `q_from_v` does one step of lookahead from any value vector v, `T_pi` averages that lookahead under a policy, and `T_star` takes the best action. Policy evaluation, policy iteration and value iteration are repeated applications of these.

**Checked against:** hand-computed q, T_π v and T\* v on the 3-state MDP (leaky exit, v = [1, 2, 3]); v_π from `policy_eval_linear` (Figure 3.2) and v\* (Figure 3.5) as fixed points; the matrix form T_π v = r_π + γ·P_π v; one-hot probes on a random MDP with S = A, so swapped axes can't hide behind matching shapes; monotonicity; and a contraction check over 2,000 random pairs per operator and γ.

```bash
uv run pytest rl/tabular/test_operators.py
uv run pytest rl/tabular/test_operators.py -k contraction -s
```

**Result:** 40/40 pass (96/96 for the folder). The contraction check's worst ratio is exactly γ for both operators at every γ: 0.5000, 0.9000, 0.9900. Expected before the run: the bound is γ, because a probability-weighted average of v − w can't exceed its largest entry, and random pairs hit it exactly because of A. Every action from A lands on A′, so (Tv − Tw)(A) = γ·(v − w)(A′) with no averaging, and whenever |v − w| peaks at A′ or B′ the ratio is γ (164 of 2,000 pairs for T_π, close to the 2/25 expected). T\* hits it more often (227 pairs) because it copies a single successor wherever v and w choose the same move, while T_π averages over up to four neighbours: away from A and B its worst ratio is 0.816.

**Gotcha:** my first `q_from_v` looped `p[s] * v[s]` over s, using s for both the current state (the first axis of `p`) and the next state (the index of `v`). That sums down the columns of each P_a, giving vᵀP_a, the v-weighted flow *into* each state, not the lookahead P_a·v, and its shape is (A, S): a broadcast error on the gridworld, but an S = A MDP runs it without complaint. The fix is `R + gamma * (p @ v)`: with a 3-D array on the left, `@` sums over the last axis, which is s′. Second slip, in `T_pi`: `q.transpose(-2, -1)` is PyTorch's swap-two-dims call, but NumPy's `transpose(*axes)` takes a full ordering of the axes, so on a 2-D array it does nothing.

**References:** Sutton & Barto, 2nd ed. (2018), §3.6 (v*, Figure 3.5) and §4.1–4.4 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)).

## Iterative policy evaluation and policy iteration
 
**What it is:** dynamic programming on the same arrays. `policy_eval_iterative` sweeps T_π until a sweep's largest change drops below tol, either two-array (each sweep is one application of T_π) or in-place (each state reads values already updated in the same sweep). `greedy_policy` turns q into a one-hot policy and keeps the current action unless another beats it by more than tol. `policy_iteration` alternates exact evaluation with that greedy step until the policy stops changing. Value iteration, below, lives in the same file.
 
**Checked against:** sweep counts on the 3-state MDP worked out by hand (two-array vs in-place, and the order states are visited in); the stopping bound γ/(1 − γ)·tol against `policy_eval_linear`, on Figure 3.2 and a random MDP; the policy improvement theorem on random deterministic policies; v\* from Figure 3.5; and brute force over all 81 deterministic policies of a random 4-state, 3-action MDP.
 
```bash
uv run pytest rl/tabular/test_dp.py
uv run pytest rl/tabular/test_dp.py -k "sweep_counts or policy_iteration_gridworld" -s
```
 
**Result:** 52/52 pass (148/148 for the folder). Figure 3.2 at tol = 1e-8: two-array takes 134 sweeps and in-place 94, with errors against the linear solve of 8.3e-8 (0.92 × the bound γ/(1 − γ)·tol = 9e-8) and 4.2e-8 (0.47 ×). The two-array error sits near the bound because the error that survives longest is a constant shift: rows of P_π sum to 1, so averaging leaves it alone and it shrinks by exactly γ per sweep, like a self-loop. Policy iteration from "always north" reaches Figure 3.5's v\* in 3 evaluations, out of 4²⁵ ≈ 10¹⁵ deterministic policies. On the tiny MDP, π_go reports 3 sweeps although v is exact after 2: the last sweep only confirms. π_stay at tol = 1e-6 stops after 133 sweeps with V(A) 8.2e-6 short of 10, about 8 × tol, because tol limits the last change, not the error. Bound vs outcome: contraction from Δ₁ = 10 allows up to 198 sweeps on Figure 3.2. The run needed 134, because the slowly shrinking part of the error starts much smaller than 10.
 
**Gotcha:** my first `policy_eval_iterative` called `ops.T_pi(p, R, pi, gamma, v)`, swapping v and γ. Inside `q_from_v`, `p @ v` became `p @ 0.9`, and `@` refuses a 0-d operand (`ValueError: matmul: Input operand 1 does not have enough dimensions`). That was lucky: with `*` instead of `@`, the swap would have broadcast silently. Passing `gamma=gamma` by keyword rules it out. I had also left out the `raise` after the loop, so running out of sweeps returned `None`. The max-sweeps test caught it.
 
**References:** Sutton & Barto, 2nd ed. (2018), §4.1–4.3 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)).

## Value iteration
 
**What it is:** `value_iteration` sweeps T\* until a sweep's largest change drops below tol, two-array or in-place like `policy_eval_iterative`, then returns the policy that is greedy in the final v. It is policy iteration with every evaluation cut to one sweep: improving greedily and then sweeping once with that policy is exactly one application of T\*.
 
**Checked against:** one sweep against T\*(v0) and against one step of truncated policy iteration; the 19 Nov hand table on the 3-state MDP (V(A) = 1, 9, 9.1, 9.19, 9.271, with the greedy action going wrong after sweep 1); the stopping bound γ/(1 − γ)·tol against v\* on Figure 3.5 and a random MDP (two-array, in-place, shuffled order); and brute force over all 81 deterministic policies of random 4-state, 3-action MDPs.
 
```bash
uv run pytest rl/tabular/test_value_iteration.py
uv run pytest rl/tabular/test_value_iteration.py -k sweep_counts -s
```
 
**Result:** 32/32 pass (180/180 for the folder). From v0 = 0, the tiny MDP takes 113 sweeps at tol = 1e-6 and stops with V(A) 8.3e-6 short of 10. That's 20 fewer than evaluating π_stay (133), because sweep 2 picks go and jumps V(A) to 9 instead of 1.9: a head start of 8.1×, worth ln 8.1 / ln(1/0.9) ≈ 20 sweeps. On the gridworld at tol = 1e-8, two-array takes 198 sweeps and in-place (index order) 42, with errors against v\* of 2.1e-8 (0.24 × the bound γ/(1 − γ)·tol = 9e-8) and 9.2e-9 (0.10 ×). Policy iteration needs only 3 evaluations, but each one is a 25 × 25 linear solve. The two-array count lands exactly on the contraction bound, unlike the 134 sweeps for the random policy. The best plans loop through A (A → A′ → three moves north → A) on deterministic moves, so nothing averages the change away: the +10 arrives at step k with weight exactly 0.9^(k−1), and the change in sweep k is exactly 10 · 0.9^(k−1). In index order, a single in-place sweep carries the update around that whole 5-step loop, because each cell on the way back up reads the cell above it, which was already updated in that sweep. So the change shrinks by about γ⁵ ≈ 0.59 per sweep: 198 / 5 ≈ 40.
 
**Gotcha:** the greedy policy isn't a safe stopping signal in value iteration. On the tiny MDP, after sweep 1 V(A) = 1 is still a big underestimate, so the greedy action at A flips to go (worth 9) before settling back on stay (worth 10). In policy iteration, a stable policy proves optimality because v is that policy's exact value. Here v is only partly converged, so the policy can get worse between sweeps, and a policy that looks stable can still be wrong. So the loop stops on the value change, and the policy is built once, from the final v.
 
**References:** Sutton & Barto, 2nd ed. (2018), §4.4 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)).

## TD(0) vs constant-α Monte Carlo
 
**What it is:** model-free prediction, learning V from sampled episodes with no access to `p` or `R`. `td0_update` moves V(s) toward r + γ·V(s′) after every step (online, bootstrapping from its own estimate). `mc_update` waits for the episode to end and moves V(s) toward the actual return G (every-visit, constant α). `random_walk.py` is the 5-state random walk from Sutton & Barto Example 6.2, and `learning_curve` tracks the RMS error against its exact values, episode by episode.
 
**Checked against:** hand-worked episodes (C → D → E → exit right: TD moves only E, MC moves C, D and E to 0.55; an online-ordering case where a later step reads a value changed earlier in the same episode; a γ = 0.9 chain with a reward on every step); every-visit updates on a repeated state; the walk's exit probability and mean episode length against the fair-coin values (9 steps for n = 5, 100 for n = 19); the exact values against the Bellman equation; and each learning curve against a replay of the same episodes through the update functions.
 
```bash
uv run pytest rl/tabular/test_td.py
uv run pytest rl/tabular/test_td.py -k report -s
```
 
**Result:** 33/33 pass (213/213 for the folder). Mean RMS error over A–E across 100 paired runs (in run r, every setting sees the same episodes), with v starting at 0.5:
 
| Setting | Episode 10 | Episode 100 (± SE) |
|---|---|---|
| TD(0), α = 0.05 | 0.175 | 0.037 ± 0.002 |
| TD(0), α = 0.1 | 0.129 | 0.057 ± 0.002 |
| TD(0), α = 0.15 | 0.096 | 0.071 ± 0.003 |
| MC, α = 0.01 | 0.214 | 0.098 ± 0.002 |
| MC, α = 0.02 | 0.199 | 0.082 ± 0.004 |
| MC, α = 0.03 | 0.190 | 0.092 ± 0.005 |
| MC, α = 0.04 | 0.184 | 0.104 ± 0.005 |
 
Every TD(0) setting is below every MC setting at every checkpoint from episode 1 on. At episode 100, even TD's smallest step size beats MC's largest: 0.037 vs 0.104, about 12 standard errors apart. With constant α the error levels off instead of reaching 0: TD(0) at α = 0.1 sits at 0.05–0.06 from episode 25, and MC at α = 0.04 at about 0.10 from episode 50. A larger α learns faster early and settles higher. TD(0) at α = 0.15 dips to 0.055 at episode 25, then rises back to about 0.07. Prediction vs outcome: both predictions (true values i/6 for A–E; TD lower early and late; constant α levels off) were answered on request, and the run matched them.
 
**Gotcha:** `learning_curve` started from `np.full(n_states + 2, v_init)`, which put 0.5 in both terminal entries too. At first nothing looked wrong: `rms_error` skips the terminals, so the starting error was right, and the MC replay test passed, because MC's target is built from rewards alone and never reads v. TD(0) does read it. On the last step its target is r + V(terminal), so exiting left was worth 0.5 instead of 0, and exiting right 1.5 instead of 1. TD then learns a line shifted up by 0.5 everywhere, and its error climbs toward 0.5 instead of falling. The TD replay test and the report caught it. A terminal state's value has to be 0 because nothing comes after it; the +1 belongs to the reward for stepping onto the right end. An earlier slip: `v.copy()` in both updates kept an int array's dtype, so adding 0.5 to an entry was silently truncated to 0.
 
**References:** Sutton & Barto, 2nd ed. (2018), §6.1–6.2 and Example 6.2 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)).

## SARSA vs Q-learning vs Expected Sarsa (Cliff Walking)
 
**What it is:** model-free control. Without `p` there is no `q_from_v`, so these methods learn Q(s, a) directly from experience and act ε-greedily on it. All three take the same step, Q(s, a) += α·(target − Q(s, a)), and differ only in the target: SARSA uses r + γ·Q(s′, a′) with the action a′ it will actually take next, Q-learning uses r + γ·max Q(s′, ·), and Expected Sarsa uses r + γ times the ε-greedy average of Q(s′, ·). `cliff_walking.py` is the 4 × 12 grid from Sutton & Barto Example 6.6.
 
**Checked against:** hand-worked targets on one row of Q; a scripted three-step episode (a wall bump, then a step whose next action is exploratory) worked by hand for all three methods, including the order in which the next action is chosen; the step into G never bootstrapping from G's row; every transition of the grid against the rules; ε-greedy frequencies, ties included, within 4.5 standard errors; Expected Sarsa as SARSA's target averaged over a′, and as Q-learning at ε = 0; training against a replay of the same episodes.
 
```bash
uv run pytest rl/tabular/test_td_control.py
uv run pytest rl/tabular/test_td_control.py -k report -s
```
 
**Result:** 62/62 pass (275/275 for the folder). Mean return per training episode (ε-greedy exploration included) over 50 runs of 500 episodes, α = 0.5, ε = 0.1, Q starting at 0:
 
| Method | Episodes 1–10 | 11–50 | 51–100 | 101–500 (± SE) |
|---|---|---|---|---|
| SARSA | −329.2 | −54.0 | −31.7 | −27.1 ± 0.4 |
| Q-learning | −325.2 | −63.5 | −51.3 | −49.6 ± 0.5 |
| Expected Sarsa | −288.3 | −44.2 | −22.9 | −20.9 ± 0.1 |
 
Greedy path after training (ε = 0): Q-learning 13 steps in all 50 runs, along the row just above the cliff; Expected Sarsa 15 steps in all 50, one row higher; SARSA 17 steps (the top row) in 40, 19 in 1, and no G within 100 steps in 9. Q-learning learns the best greedy path but earns the least while training: its target assumes greedy play next, yet it keeps exploring along the edge, where a random step down (ε/4 = 2.5% per step, over 10 cells) costs about 0.29 falls, roughly −31, per episode. SARSA and Expected Sarsa learn the values of the ε-greedy policy itself, exploration included, so they walk a row where a random "down" is harmless. Expected Sarsa averages over a′ instead of sampling it: the best return at every stage, with a quarter of SARSA's spread. SARSA's sampled a′ with α = 0.5 keeps its Q noisy, which likely explains both its extra row (a recent −100 sample weighs heavily, as with constant-α MC in the random-walk experiment above) and its 9 broken greedy paths (a wall bump on the top row, or two cells pointing at each other, becomes a loop that ε-greedy escapes by chance but ε = 0 never does). Prediction vs outcome: both predictions were worked on request and matched: Q-learning −45 to −50 (got −49.6), SARSA −20 to −30 (−27.1), Expected Sarsa a bit above SARSA (−20.9); paths 13 steps vs a row or two higher.
 
**Gotcha:** my cliff check was `START <= s_next < GOAL`, which counts S (36) itself as a cliff cell. Every move that lands on S paid −100: a wall bump at S (west or south) and the ordinary move south from 24. The hand-written step cases and the every-transition test caught it; the cliff is 37–46, so the lower bound has to be strict. Also worth knowing: ε-greedy through `np.argmax` breaks ties to the first action, and with Q starting at 0 every new state is a four-way tie, so each would go north 92.5% of the time instead of 25%. Splitting 1 − ε over all tied actions fixes it.
 
**References:** Sutton & Barto, 2nd ed. (2018), §6.4–6.7 and Example 6.6 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)).
