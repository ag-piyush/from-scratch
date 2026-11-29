"""Tests for value iteration (study topic #8, M4), written before the implementation.

Add value_iteration to rl/tabular/dp.py (below policy_iteration) until these pass:

    uv run pytest rl/tabular/test_value_iteration.py

Done when: the sweep counts match what you wrote down (or you can say why they don't), v lands
within its stopping bound of v*, and the policy it returns is optimal (Figure 3.5, and brute force
over every deterministic policy of small random MDPs).

Write these down BEFORE you write any code (a line or two each)
---------------------------------------------------------------
v0 = 0. A sweep updates every state once. value_iteration stops after the first sweep whose
largest change is below tol and reports how many sweeps it ran, counting that one: the same rule
as policy_eval_iterative.

1. Tiny MDP, gamma = 0.9, tol = 1e-6. In block 11, evaluating pi_stay from v0 = 0 took 133
   sweeps. Does value iteration take more, fewer or the same? Roughly how many, and why?
2. Gridworld, gamma = 0.9, tol = 1e-8.
   (a) Two-array. Block 11's bound allows at most 198 sweeps (change <= 10 in sweep 1, shrinking
       by at least gamma per sweep), and evaluating the random policy took 134. Where does value
       iteration land?
   (b) In-place, states in index order (row 0, the top row, first): about the same, a bit
       fewer, or far fewer than (a)?
   Then run:  uv run pytest rl/tabular/test_value_iteration.py -k sweep_counts -s

The contract the tests rely on
------------------------------
Same arrays as dp.py: p[s, a, s'], R[s, a], pi[s, a] (one-hot when deterministic), v[s].

value_iteration(p, R, gamma, tol, in_place=False, order=None, v0=None,
                max_sweeps=100_000) -> (pi, v, n_sweeps)
    Start from v0 (zeros if None). Sweep until a sweep's largest change is < tol (tol > 0).
    - Two-array (in_place=False): each sweep is one application of T_star. `order` is ignored.
    - In-place (in_place=True): update v[s] one state at a time, visiting states in `order`
      (default 0, 1, ..., S-1). A state updated later in a sweep reads the values already
      updated earlier in that same sweep.
    Then pi = greedy_policy(q_from_v(p, R, v, gamma)), built from the FINAL v, with no
    pi_current (ties go to the first action).
    pi: float (S, A), one-hot. v: float (S,). n_sweeps: Python int, the number of sweeps run,
    including the one that stopped it. Leave every input unchanged, v0 included. Raise
    RuntimeError if max_sweeps sweeps run without getting below tol.

Suggested order, top to bottom:
    uv run pytest rl/tabular/test_value_iteration.py -k one_sweep
    uv run pytest rl/tabular/test_value_iteration.py
"""

import itertools

import numpy as np
import pytest

import rl.tabular.dp as dp
import rl.tabular.gridworld as gw
import rl.tabular.operators as ops
import rl.tabular.prediction as pred

# S&B Figure 3.5 (final 2nd edition), middle panel: v* for the gridworld, gamma = 0.9,
# as printed (one decimal), and the same v* to more decimals.
FIG_3_5 = np.array([
    [22.0, 24.4, 22.0, 19.4, 17.5],
    [19.8, 22.0, 19.8, 17.8, 16.0],
    [17.8, 19.8, 17.8, 16.0, 14.4],
    [16.0, 17.8, 16.0, 14.4, 13.0],
    [14.4, 16.0, 14.4, 13.0, 11.7],
])
V_STAR_GRID = np.array([
    [21.97749, 24.41943, 21.97749, 19.41943, 17.47749],
    [19.77974, 21.97749, 19.77974, 17.80176, 16.02159],
    [17.80176, 19.77974, 17.80176, 16.02159, 14.41943],
    [16.02159, 17.80176, 16.02159, 14.41943, 12.97749],
    [14.41943, 16.02159, 14.41943, 12.97749, 11.67974],
])


def one_hot(actions, n_actions):
    return np.eye(n_actions)[np.asarray(actions)]


def actions_of(pi):
    return pi.argmax(axis=1)


# The tiny MDP again (same as test_dp.py), so these tests don't depend on that file.
# States: 0 = A, 1 = B, 2 = T (absorbing, reward 0). Two action slots everywhere:
#   A: 0 = stay (+1, back to A), 1 = go (0, to B)
#   B: both slots are exit (+10, to T)
#   T: both slots stay in T with reward 0
def tiny_mdp():
    p = np.zeros((3, 2, 3))
    R = np.zeros((3, 2))
    p[0, 0, 0] = 1.0
    R[0, 0] = 1.0
    p[0, 1, 1] = 1.0
    for a in range(2):
        p[1, a, 2] = 1.0
        R[1, a] = 10.0
        p[2, a, 2] = 1.0
    return p, R


def random_mdp(n_states, n_actions, seed):
    """Stochastic transitions and random rewards: nothing special to hide a bug behind."""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(n_states), size=(n_states, n_actions))
    R = rng.normal(0.0, 1.0, size=(n_states, n_actions))
    return p, R


def all_deterministic_values(p, R, gamma):
    """v_pi for every deterministic policy, one row each. Their elementwise max is v*."""
    S, A = R.shape
    return np.array([
        pred.policy_eval_linear(p, R, one_hot(actions, A), gamma)
        for actions in itertools.product(range(A), repeat=S)
    ])


def v_star_gridworld():
    """v* to machine precision: the greedy policy in V_STAR_GRID, evaluated exactly."""
    p, R = gw.make_gridworld()
    q = ops.q_from_v(p, R, V_STAR_GRID.ravel(), 0.9)
    v = pred.policy_eval_linear(p, R, one_hot(q.argmax(axis=1), 4), 0.9)
    assert np.abs(ops.T_star(p, R, v, 0.9) - v).max() < 1e-10
    return v


# ---------------------------------------------------------------------------
# 1. One sweep
# ---------------------------------------------------------------------------
def test_value_iteration_returns_a_policy_a_vector_and_an_int():
    p, R = gw.make_gridworld()
    pi, v, n = dp.value_iteration(p, R, 0.9, 1e-6)
    assert pi.shape == (25, 4)
    assert np.issubdtype(pi.dtype, np.floating)
    assert set(np.unique(pi)) <= {0.0, 1.0}
    np.testing.assert_array_equal(pi.sum(axis=1), np.ones(25))
    assert v.shape == (25,)
    assert np.issubdtype(v.dtype, np.floating)
    assert isinstance(n, int)


def test_value_iteration_one_sweep_is_T_star_and_one_step_of_truncated_pi():
    # A huge tol stops after one sweep. Two-array: that sweep is T_star(v0), which is the
    # block-12 identity: improve greedily, then ONE sweep of T_pi for that greedy policy.
    p, R = random_mdp(5, 3, seed=1)
    v0 = np.random.default_rng(2).normal(0.0, 10.0, size=5)
    pi, v, n = dp.value_iteration(p, R, 0.9, tol=1e9, v0=v0)
    assert n == 1
    np.testing.assert_allclose(v, ops.T_star(p, R, v0, 0.9), atol=1e-12)
    pi_greedy = one_hot(ops.q_from_v(p, R, v0, 0.9).argmax(axis=1), 3)
    np.testing.assert_allclose(v, ops.T_pi(p, R, pi_greedy, v0, 0.9), atol=1e-12)


@pytest.mark.parametrize(
    "in_place, order, expected",
    [
        (False, None, [1.0, 10.0, 0.0]),
        (False, [2, 1, 0], [1.0, 10.0, 0.0]),  # two-array ignores order
        (True, None, [1.0, 10.0, 0.0]),        # A is updated before B, so it still reads B = 0
        (True, [2, 1, 0], [9.0, 10.0, 0.0]),   # B first, then A reads the new B and picks go
    ],
)
def test_value_iteration_one_sweep_tiny(in_place, order, expected):
    p, R = tiny_mdp()
    _, v, n = dp.value_iteration(p, R, 0.9, tol=1e9, in_place=in_place, order=order)
    assert n == 1
    np.testing.assert_allclose(v, expected, atol=1e-12)


def test_value_iteration_one_sweep_at_a_time_reproduces_the_19_nov_table():
    # Your value-iteration table from 19 Nov, one sweep per call. From v0 = 0, V_k(A) is the
    # best k-step return. The greedy action after sweep 1 is go: worse than the optimal stay,
    # because V(A) = 1 is still a big underestimate.
    p, R = tiny_mdp()
    expected_v_a = [1.0, 9.0, 9.1, 9.19, 9.271]
    expected_action_at_a = [1, 0, 0, 0, 0]
    v = np.zeros(3)
    for k in range(5):
        pi, v, n = dp.value_iteration(p, R, 0.9, tol=1e9, v0=v)
        assert n == 1
        assert v[0] == pytest.approx(expected_v_a[k], abs=1e-12), f"sweep {k + 1}"
        assert actions_of(pi)[0] == expected_action_at_a[k], f"greedy action after sweep {k + 1}"


@pytest.mark.parametrize("seed", range(3))
def test_value_iteration_returns_the_policy_greedy_in_its_final_v(seed):
    p, R = random_mdp(6, 4, seed=10 + seed)
    pi, v, _ = dp.value_iteration(p, R, 0.9, 1e-3)
    np.testing.assert_array_equal(pi, dp.greedy_policy(ops.q_from_v(p, R, v, 0.9)))


# ---------------------------------------------------------------------------
# 2. Sweep counts (predictions 1 and 2)
# ---------------------------------------------------------------------------
def test_value_iteration_tiny_sweep_counts():
    # Prediction 1. Run with -s to see the count and the gap.
    p, R = tiny_mdp()
    tol, gamma = 1e-6, 0.9
    pi, v, n = dp.value_iteration(p, R, gamma, tol)
    gap = 10.0 - v[0]
    print(f"\ntiny MDP: {n} sweeps, V(A) {gap:.2e} short of 10")
    np.testing.assert_array_equal(actions_of(pi), [0, 0, 0])
    assert tol < gap <= gamma / (1.0 - gamma) * tol
    assert n == 113, f"ran {n} sweeps; check your prediction before reading the expected count"


def test_value_iteration_gridworld_sweep_counts():
    # Prediction 2. Run with -s to see the counts and how close each error comes to its bound.
    p, R = gw.make_gridworld()
    gamma, tol = 0.9, 1e-8
    v_star = v_star_gridworld()
    bound = gamma / (1.0 - gamma) * tol
    counts = {}
    for in_place in (False, True):
        _, v, n = dp.value_iteration(p, R, gamma, tol, in_place=in_place)
        err = np.abs(v - v_star).max()
        name = "in-place" if in_place else "two-array"
        print(f"\n{name:>9}: {n} sweeps, error {err:.2e} = {err / bound:.2f} x the bound {bound:.0e}")
        assert err <= bound + 1e-12
        counts[name] = n
    _, _, n_evals = dp.policy_iteration(p, R, gamma)
    print(f"policy iteration: {n_evals} evaluations (each one a linear solve)")
    assert counts["two-array"] == 198, "check your prediction before reading the expected count"
    assert counts["in-place"] == 42, "check your prediction before reading the expected count"


# ---------------------------------------------------------------------------
# 3. Right answers
# ---------------------------------------------------------------------------
def test_value_iteration_gridworld_reproduces_figure_3_5():
    p, R = gw.make_gridworld()
    pi, v, _ = dp.value_iteration(p, R, 0.9, 1e-8)
    np.testing.assert_allclose(v, V_STAR_GRID.ravel(), atol=1e-4)
    np.testing.assert_allclose(v, FIG_3_5.ravel(), atol=0.05)
    # The policy it returns is optimal: evaluated exactly, it is worth v*.
    np.testing.assert_allclose(pred.policy_eval_linear(p, R, pi, 0.9), v_star_gridworld(), atol=1e-9)


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
@pytest.mark.parametrize("mode", ["two-array", "in-place", "in-place, shuffled"])
def test_value_iteration_lands_within_its_bound_of_v_star(mode, gamma):
    p, R = random_mdp(5, 3, seed=20)
    v_star = all_deterministic_values(p, R, gamma).max(axis=0)
    order = np.random.default_rng(21).permutation(5) if mode == "in-place, shuffled" else None
    tol = 1e-8
    _, v, _ = dp.value_iteration(p, R, gamma, tol, in_place=(mode != "two-array"), order=order)
    assert np.abs(v - v_star).max() <= gamma / (1.0 - gamma) * tol + 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_value_iteration_finds_a_policy_as_good_as_every_deterministic_policy(seed):
    # S = 4, A = 3: only 3^4 = 81 deterministic policies, so check them all.
    p, R = random_mdp(4, 3, seed=300 + seed)
    gamma = 0.9
    all_values = all_deterministic_values(p, R, gamma)
    pi, v, _ = dp.value_iteration(p, R, gamma, 1e-10)
    v_pi = pred.policy_eval_linear(p, R, pi, gamma)
    assert (v_pi >= all_values - 1e-9).all()
    np.testing.assert_allclose(v, all_values.max(axis=0), atol=1e-8)


@pytest.mark.parametrize("in_place", [False, True])
def test_value_iteration_starting_at_v_star_takes_one_sweep(in_place):
    p, R = gw.make_gridworld()
    v_star = v_star_gridworld()
    _, v, n = dp.value_iteration(p, R, 0.9, 1e-10, in_place=in_place, v0=v_star)
    assert n == 1
    np.testing.assert_allclose(v, v_star, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. Contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("in_place", [False, True])
def test_value_iteration_does_not_modify_its_inputs(in_place):
    p, R = random_mdp(4, 3, seed=7)
    rng = np.random.default_rng(8)
    v0 = rng.normal(size=4)
    order = rng.permutation(4)
    copies = [x.copy() for x in (p, R, v0, order)]
    dp.value_iteration(p, R, 0.9, 1e-8, in_place=in_place, order=order, v0=v0)
    for original, copy in zip((p, R, v0, order), copies):
        np.testing.assert_array_equal(original, copy)


def test_value_iteration_raises_when_it_runs_out_of_sweeps():
    p, R = gw.make_gridworld()
    # With enough sweeps it converges (and an unfinished NotImplementedError body can't pass).
    dp.value_iteration(p, R, 0.99, 1e-12, max_sweeps=10_000)
    with pytest.raises(RuntimeError):
        dp.value_iteration(p, R, 0.99, 1e-12, max_sweeps=5)
