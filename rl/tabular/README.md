# Tabular policy evaluation

**What it is:** exact and sampled policy evaluation for small MDPs stored as arrays (`p[s, a, s']`, `R[s, a]`). `policy_eval_linear` builds the policy's reward vector and transition matrix and solves (I − γ·P_π)·v = r_π. `mc_returns` estimates the same v by averaging returns from rollouts cut after a horizon H, which `horizon_for_tolerance` picks from a worst-case bound on what the cut can cost. Policy iteration and value iteration (#8) and TD(0) (#9) will build on this folder.

**Checked against:** Sutton & Barto's Figure 3.2 (5×5 gridworld, random policy, γ = 0.9), to the book's printed precision and to 1e-4; hand-solved values for a 3-state MDP (stay / go / exit, with and without a leaky exit); the Bellman equation itself for a random policy; and Monte Carlo against the linear solve within 4 standard errors plus the cut's bound.

```bash
uv run pytest rl/tabular
```

**Result:** 56/56 pass. Linear solve vs Figure 3.2: max abs diff 0.050 (the book's rounding). Monte Carlo at the top-left cell: 3.30 ± 0.08 (N = 3000, H = 100) vs exact 3.309. Single returns have std 4.14, so a standard error of 0.1 needs ~1,700 episodes (~6,900 to land within ±0.1 at ~95%, i.e. 2 standard errors), and the cut at H = 100 costs at most 0.003. Prediction vs outcome: I guessed a neighbour of A would be the highest-value cell, thinking the +10 is paid on entering A. It's A itself (8.79), because R[s, a] pays for acting in s. It's below 10 because every action from A jumps to A′ on the bottom wall, where v = −1.35.

**Gotcha:** I dropped γ from `I − γ·P_π`, which solves the γ = 1 case. Every row of P_π sums to 1, so (I − P_π)·**1** = 0 and the matrix is singular. numpy raised `LinAlgError` on the tiny MDP, where the absorbing state's row is exactly zero, but on the gridworld it quietly returned values around −5.9 × 10¹⁴, because rounding hides the zero pivot. The Bellman-residual test caught it: a solve that runs without an error isn't proof it's right.

**References:** Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (2018), §3.5–3.6 and Example 3.5 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)); §5.1 for Monte Carlo prediction.

## Bellman operators

**What it is:** the three Bellman operators as array functions. `q_from_v` does one step of lookahead from any value vector v, `T_pi` averages that lookahead under a policy, and `T_star` takes the best action. Policy evaluation, policy iteration and value iteration (M3–M4) are repeated applications of these.

**Checked against:** hand-computed q, T_π v and T\* v on the 3-state MDP (leaky exit, v = [1, 2, 3]); v_π from `policy_eval_linear` (Figure 3.2) and v\* (Figure 3.5) as fixed points; the matrix form T_π v = r_π + γ·P_π v; one-hot probes on a random MDP with S = A, so swapped axes can't hide behind matching shapes; monotonicity; and a contraction check over 2,000 random pairs per operator and γ.

```bash
uv run pytest rl/tabular/test_operators.py
uv run pytest rl/tabular/test_operators.py -k contraction -s
```

**Result:** 40/40 pass (96/96 for the folder). The contraction check's worst ratio is exactly γ for both operators at every γ: 0.5000, 0.9000, 0.9900. Expected before the run: the bound is γ, because a probability-weighted average of v − w can't exceed its largest entry, and random pairs hit it exactly because of A. Every action from A lands on A′, so (Tv − Tw)(A) = γ·(v − w)(A′) with no averaging, and whenever |v − w| peaks at A′ or B′ the ratio is γ (164 of 2,000 pairs for T_π, close to the 2/25 expected). T\* hits it more often (227 pairs) because it copies a single successor wherever v and w choose the same move, while T_π averages over up to four neighbours: away from A and B its worst ratio is 0.816.

**Gotcha:** my first `q_from_v` looped `p[s] * v[s]` over s, using s for both the current state (the first axis of `p`) and the next state (the index of `v`). That sums down the columns of each P_a, giving vᵀP_a, the v-weighted flow *into* each state, not the lookahead P_a·v, and its shape is (A, S): a broadcast error on the gridworld, but an S = A MDP runs it without complaint. The fix is `R + gamma * (p @ v)`: with a 3-D array on the left, `@` sums over the last axis, which is s′. Second slip, in `T_pi`: `q.transpose(-2, -1)` is PyTorch's swap-two-dims call, but NumPy's `transpose(*axes)` takes a full ordering of the axes, so on a 2-D array it does nothing.

**References:** Sutton & Barto, 2nd ed. (2018), §3.6 (v*, Figure 3.5) and §4.1–4.4 ([PDF](http://incompleteideas.net/book/RLbook2020.pdf)).

## Iterative policy evaluation and policy iteration
 
**What it is:** dynamic programming on the same arrays. `policy_eval_iterative` sweeps T_π until a sweep's largest change drops below tol, either two-array (each sweep is one application of T_π) or in-place (each state reads values already updated in the same sweep). `greedy_policy` turns q into a one-hot policy and keeps the current action unless another beats it by more than tol. `policy_iteration` alternates exact evaluation with that greedy step until the policy stops changing. Value iteration (M4) comes next in this file.
 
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
 