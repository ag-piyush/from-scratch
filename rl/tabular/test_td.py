"""Tests for TD(0) vs constant-alpha Monte Carlo prediction (study topic #9), written before the
implementation.

Fill in the two stub files in rl/tabular/ until these pass:
    random_walk.py   episode, true_values
    td.py            td0_update, mc_update, rms_error, learning_curve

    uv run pytest rl/tabular/test_td.py

Done when: both updates match the hand-worked episodes, the walk passes its statistical checks,
and you've compared the learning curves with what you wrote down (or can say why they differ).

The random walk (S&B Example 6.2)
---------------------------------
States 0, 1, ..., n + 1, with n = 5 by default: 1..5 are A..E, and 0 and 6 are terminal. Every
episode starts in the centre, state (n + 1) // 2 (C = 3 when n = 5). Each step moves left or
right with probability 1/2. Stepping onto n + 1 (exiting right) pays +1; every other step pays
0. gamma = 1. v is indexed by state and has length n + 2, with v[0] = v[n + 1] = 0 always.

Write these down BEFORE you write any code (a line or two each)
---------------------------------------------------------------
1. True values. What is V(C), without any algebra, and why? Then V(A)..V(E): why do they rise
   in a straight line from left to right?
2. Learning curves (block 15). v starts at 0.5 on A..E. 100 runs (seeds) of 100 episodes each,
   RMS error over A..E after every episode, averaged over the runs. In each run, TD(0) and MC
   see exactly the same episodes.
   (a) TD(0) with alpha = 0.1 vs constant-alpha MC with alpha = 0.02: which has the lower error
       early (after 10 episodes), and which late (after 100)? Why?
   (b) With alpha held constant, does the error keep falling toward 0, or level off? What does
       a larger alpha change, early and late?
   Then run:  uv run pytest rl/tabular/test_td.py -k report -s

The contract the tests rely on
------------------------------
random_walk.episode(rng, n_states=5) -> (states, rewards)
    states: int array (T + 1,). states[0] = (n_states + 1) // 2. states[-1] is 0 or
        n_states + 1, and every state before it is in 1..n_states. Each step is +1 or -1 with
        probability 1/2.
    rewards: float array (T,). rewards[t] is the reward for the step states[t] -> states[t + 1]:
        1.0 if states[t + 1] == n_states + 1, else 0.0.
    All randomness comes from `rng` (a np.random.Generator); no global seeding.

random_walk.true_values(n_states=5) -> v
    float array (n_states + 2,): the exact V of the walk, with v[0] = v[n_states + 1] = 0.

td.td0_update(v, states, rewards, alpha, gamma) -> new v
    One episode of online TD(0). For t = 0, 1, ..., T - 1, in that order:
        v[s_t] += alpha * (r_t + gamma * v[s_{t+1}] - v[s_t]),   s_t = states[t], r_t = rewards[t]
    Each update sees v as already changed by the earlier steps of the same episode. The last
    state is terminal: it is never updated, and its v is 0.

td.mc_update(v, states, rewards, alpha, gamma) -> new v
    One episode of every-visit constant-alpha MC, applied after the episode ends. For every t:
        v[s_t] += alpha * (G_t - v[s_t]),   G_t = r_t + gamma * r_{t+1} + ... + gamma**(T-1-t) * r_{T-1}
    A state visited twice is updated twice. Apply the updates in time order, t = 0 first. (The
    order only matters when a state repeats with different returns; no test depends on it.)

Both updates: v may be a list or an array, ints included; states and rewards may be lists or
arrays. Return a new float array the shape of v, and leave every input unchanged.

td.rms_error(v, v_true) -> float
    The square root of the mean of (v - v_true)**2 over the non-terminal states 1..n only.

td.learning_curve(method, alpha, n_episodes, rng, n_states=5, v_init=0.5) -> errors
    method is "td0" or "mc"; anything else raises ValueError. Start from v = v_init on states
    1..n_states and 0 on both terminals. For each of n_episodes episodes: draw it with
    random_walk.episode(rng, n_states), apply the method's update with gamma = 1, and record
    rms_error against true_values(n_states).
    errors: float array (n_episodes + 1,); errors[0] is the error before any episode.
    Use rng only through random_walk.episode, so one seed gives TD(0) and MC the same episodes.

Suggested order, top to bottom:
    uv run pytest rl/tabular/test_td.py -k walk
    uv run pytest rl/tabular/test_td.py -k update
    uv run pytest rl/tabular/test_td.py -k "rms or learning_curve"
    uv run pytest rl/tabular/test_td.py -k report -s
"""

import numpy as np
import pytest

import rl.tabular.random_walk as rw
import rl.tabular.td as td


def start_values(n_states=5, v_init=0.5):
    """v = v_init on states 1..n, 0 on both terminals."""
    v = np.full(n_states + 2, float(v_init))
    v[0] = v[-1] = 0.0
    return v


def many_episodes(n_states, n_episodes, seed):
    rng = np.random.default_rng(seed)
    return [rw.episode(rng, n_states) for _ in range(n_episodes)]


# ---------------------------------------------------------------------------
# 1. The random walk
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_states", [5, 19])
def test_walk_episode_structure(n_states):
    for states, rewards in many_episodes(n_states, 200, seed=1):
        states, rewards = np.asarray(states), np.asarray(rewards)
        assert len(rewards) == len(states) - 1
        assert states[0] == (n_states + 1) // 2
        assert states[-1] in (0, n_states + 1)
        assert ((states[:-1] >= 1) & (states[:-1] <= n_states)).all()  # only the last is terminal
        assert set(np.diff(states).tolist()) <= {-1, 1}
        np.testing.assert_array_equal(rewards, (states[1:] == n_states + 1).astype(float))


def test_walk_episode_uses_only_the_rng_you_pass():
    np.random.seed(0)
    a = many_episodes(5, 20, seed=42)
    np.random.seed(1)
    b = many_episodes(5, 20, seed=42)
    for (sa, ra), (sb, rb) in zip(a, b):
        np.testing.assert_array_equal(sa, sb)
        np.testing.assert_array_equal(ra, rb)
    c = many_episodes(5, 20, seed=43)
    assert any(len(sa) != len(sc) or (np.asarray(sa) != np.asarray(sc)).any()
               for (sa, _), (sc, _) in zip(a, c))


@pytest.mark.parametrize("n_states, n_episodes, length_tol", [(5, 4000, 0.5), (19, 1000, 12.0)])
def test_walk_is_a_fair_coin(n_states, n_episodes, length_tol):
    # From the centre of 0..N (N = n + 1), a fair walk exits right half the time, and its
    # expected length is k * (N - k) with k = N / 2: 9 steps for n = 5, 100 for n = 19.
    # Tolerances are about 4.5 standard errors.
    k = (n_states + 1) // 2
    episodes = many_episodes(n_states, n_episodes, seed=7)
    right = np.mean([np.asarray(s)[-1] == n_states + 1 for s, _ in episodes])
    length = np.mean([len(r) for _, r in episodes])
    assert abs(right - 0.5) < 4.5 * np.sqrt(0.25 / n_episodes)
    assert abs(length - k * (n_states + 1 - k)) < length_tol


@pytest.mark.parametrize("n_states", [1, 5, 19])
def test_walk_true_values_satisfy_the_bellman_equation(n_states):
    # V(i) = 1/2 * (0 + V(i - 1)) + 1/2 * (r + V(i + 1)), r = 1 only for the step onto n + 1.
    # With both terminals at 0, these n equations have exactly one solution.
    v = np.asarray(rw.true_values(n_states), dtype=float)
    assert v.shape == (n_states + 2,)
    assert v[0] == 0 and v[-1] == 0
    for i in range(1, n_states + 1):
        r = 1.0 if i + 1 == n_states + 1 else 0.0
        assert v[i] == pytest.approx(0.5 * v[i - 1] + 0.5 * (r + v[i + 1]), abs=1e-12)


# ---------------------------------------------------------------------------
# 2. TD(0) update
# ---------------------------------------------------------------------------
def test_td0_update_matches_your_hand_exercise():
    # 4 Dec: C -> D -> E -> exit right, rewards 0, 0, +1; v = 0.5, alpha = 0.1, gamma = 1.
    # Only E moves: delta = 1 + 0 - 0.5 = 0.5, so V(E) = 0.55.
    v = td.td0_update(start_values(), [3, 4, 5, 6], [0.0, 0.0, 1.0], 0.1, 1.0)
    np.testing.assert_allclose(v, [0, 0.5, 0.5, 0.5, 0.5, 0.55, 0], atol=1e-12)


def test_td0_update_is_online():
    # Non-uniform v, alpha = 0.5, gamma = 1, episode C -> D -> C -> B -> A -> exit left.
    #   C->D: delta = 0.4 - 0.3   = +0.1   V(C) = 0.35
    #   D->C: delta = 0.35 - 0.4  = -0.05  V(D) = 0.375  (reads the NEW V(C), not 0.3)
    #   C->B: delta = 0.2 - 0.35  = -0.15  V(C) = 0.275
    #   B->A: delta = 0.1 - 0.2   = -0.1   V(B) = 0.15
    #   A->0: delta = 0 + 0 - 0.1 = -0.1   V(A) = 0.05
    v0 = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0]
    v = td.td0_update(v0, [3, 4, 3, 2, 1, 0], [0.0] * 5, 0.5, 1.0)
    np.testing.assert_allclose(v, [0, 0.05, 0.15, 0.275, 0.375, 0.5, 0], atol=1e-12)


def test_td0_update_discounts_and_uses_each_steps_own_reward():
    # A 2-state chain (terminals 0 and 3), alpha = 0.5, gamma = 0.9, v = [0, 1, 2, 0].
    #   1->2, r = 0.5: delta = 0.5 + 0.9 * 2 - 1 = 1.3   V(1) = 1.65
    #   2->3, r = 1.0: delta = 1.0 + 0.9 * 0 - 2 = -1.0  V(2) = 1.5
    v = td.td0_update([0.0, 1.0, 2.0, 0.0], [1, 2, 3], [0.5, 1.0], 0.5, 0.9)
    np.testing.assert_allclose(v, [0, 1.65, 1.5, 0], atol=1e-12)


def test_td0_update_never_changes_the_terminals():
    v = start_values()
    for states, rewards in many_episodes(5, 50, seed=3):
        v = td.td0_update(v, states, rewards, 0.1, 1.0)
    assert v[0] == 0 and v[-1] == 0


def test_td0_update_returns_floats_from_an_int_v():
    v = td.td0_update(np.array([0, 0, 0]), [1, 2], [1.0], 0.5, 1.0)
    np.testing.assert_allclose(v, [0, 0.5, 0], atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Constant-alpha MC update
# ---------------------------------------------------------------------------
def test_mc_update_matches_your_hand_exercise():
    # Same episode: every visited state has G = 0 + 0 + 1 = 1, so C, D, E all go to 0.55.
    v = td.mc_update(start_values(), [3, 4, 5, 6], [0.0, 0.0, 1.0], 0.1, 1.0)
    np.testing.assert_allclose(v, [0, 0.5, 0.5, 0.55, 0.55, 0.55, 0], atol=1e-12)


def test_mc_update_is_every_visit():
    # C -> D -> C -> D -> E -> exit right. G = 1 at every step. C and D are visited twice:
    # 0.5 -> 0.55 -> 0.595. E once: 0.55.
    v = td.mc_update(start_values(), [3, 4, 3, 4, 5, 6], [0.0, 0.0, 0.0, 0.0, 1.0], 0.1, 1.0)
    np.testing.assert_allclose(v, [0, 0.5, 0.5, 0.595, 0.595, 0.55, 0], atol=1e-12)


def test_mc_update_uses_each_steps_own_discounted_return():
    # Same chain as the TD(0) test. G_0 = 0.5 + 0.9 * 1.0 = 1.4, G_1 = 1.0.
    #   V(1) = 1 + 0.5 * (1.4 - 1) = 1.2
    #   V(2) = 2 + 0.5 * (1.0 - 2) = 1.5
    v = td.mc_update([0.0, 1.0, 2.0, 0.0], [1, 2, 3], [0.5, 1.0], 0.5, 0.9)
    np.testing.assert_allclose(v, [0, 1.2, 1.5, 0], atol=1e-12)


def test_mc_update_returns_floats_from_an_int_v():
    v = td.mc_update(np.array([0, 0, 0]), [1, 2], [1.0], 0.5, 1.0)
    np.testing.assert_allclose(v, [0, 0.5, 0], atol=1e-12)


@pytest.mark.parametrize("update", ["td0_update", "mc_update"])
def test_updates_do_not_modify_their_inputs(update):
    rng = np.random.default_rng(5)
    v = rng.normal(size=7)
    v[0] = v[-1] = 0.0
    states, rewards = rw.episode(rng, 5)
    states, rewards = np.array(states), np.array(rewards, dtype=float)
    copies = [x.copy() for x in (v, states, rewards)]
    getattr(td, update)(v, states, rewards, 0.3, 0.9)
    for original, copy in zip((v, states, rewards), copies):
        np.testing.assert_array_equal(original, copy)


@pytest.mark.parametrize("update", ["td0_update", "mc_update"])
def test_updates_with_alpha_zero_change_nothing(update):
    v = np.array([0, 0.1, 0.7, 0.2, 0.9, 0.4, 0])
    for states, rewards in many_episodes(5, 5, seed=9):
        np.testing.assert_array_equal(getattr(td, update)(v, states, rewards, 0.0, 1.0), v)


# ---------------------------------------------------------------------------
# 4. RMS error
# ---------------------------------------------------------------------------
def test_rms_error_ignores_the_terminals():
    v_true = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0])
    v = v_true + np.array([5.0, 0.1, -0.1, 0.1, -0.1, 0.1, -7.0])
    assert td.rms_error(v, v_true) == pytest.approx(0.1, abs=1e-12)


def test_rms_error_is_the_root_mean_square():
    # Differences on states 1..5: 0.3, 0, 0, 0, 0.4. RMS = sqrt(0.25 / 5).
    # (Mean absolute error would be 0.14; root of the sum of squares, 0.5.)
    v_true = np.zeros(7)
    v = np.array([0, 0.3, 0, 0, 0, 0.4, 0])
    assert td.rms_error(v, v_true) == pytest.approx(np.sqrt(0.05), abs=1e-12)
    assert isinstance(td.rms_error(v, v_true), float)


# ---------------------------------------------------------------------------
# 5. Learning curves
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method, update", [("td0", "td0_update"), ("mc", "mc_update")])
def test_learning_curve_matches_a_replay(method, update):
    errors = td.learning_curve(method, 0.1, 30, np.random.default_rng(11))
    v_true = rw.true_values(5)
    v = start_values()
    expected = [td.rms_error(v, v_true)]
    for states, rewards in many_episodes(5, 30, seed=11):
        v = getattr(td, update)(v, states, rewards, 0.1, 1.0)
        expected.append(td.rms_error(v, v_true))
    errors = np.asarray(errors, dtype=float)
    assert errors.shape == (31,)
    np.testing.assert_allclose(errors, expected, atol=1e-12)


@pytest.mark.parametrize("n_states, v_init", [(5, 0.5), (5, 0.0), (19, 0.5)])
def test_learning_curve_starts_from_v_init(n_states, v_init):
    errors = td.learning_curve("td0", 0.1, 3, np.random.default_rng(0), n_states, v_init)
    v_true = rw.true_values(n_states)
    assert np.asarray(errors).shape == (4,)
    assert errors[0] == pytest.approx(td.rms_error(start_values(n_states, v_init), v_true))


@pytest.mark.parametrize("method", ["td0", "mc"])
def test_learning_curve_with_alpha_zero_stays_flat(method):
    errors = np.asarray(td.learning_curve(method, 0.0, 20, np.random.default_rng(1)))
    np.testing.assert_allclose(errors, errors[0], atol=1e-12)


def test_learning_curve_is_reproducible_and_ignores_the_global_rng():
    np.random.seed(0)
    a = td.learning_curve("mc", 0.05, 20, np.random.default_rng(3))
    np.random.seed(1)
    b = td.learning_curve("mc", 0.05, 20, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)


def test_learning_curve_rejects_an_unknown_method():
    with pytest.raises(ValueError):
        td.learning_curve("q_learning", 0.1, 5, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# 6. The experiment (block 15): run with -s and compare with what you wrote down
# ---------------------------------------------------------------------------
def test_report_td_vs_mc():
    n_runs, n_episodes = 100, 100
    checkpoints = [0, 1, 5, 10, 25, 50, 100]
    settings = [("td0", 0.05), ("td0", 0.1), ("td0", 0.15),
                ("mc", 0.01), ("mc", 0.02), ("mc", 0.03), ("mc", 0.04)]
    print(f"\nMean RMS error over {n_runs} runs (each run: the same episodes for every setting)")
    print("episode         " + "".join(f"{c:>8d}" for c in checkpoints) + "   ± SE at 100")
    starts, ends = [], []
    for method, alpha in settings:
        # Run r uses seed [2026, r] for every setting, so the comparison is paired.
        curves = np.array([td.learning_curve(method, alpha, n_episodes,
                                             np.random.default_rng([2026, r]))
                           for r in range(n_runs)])
        mean = curves.mean(axis=0)
        se = curves[:, -1].std(ddof=1) / np.sqrt(n_runs)
        label = f"{'TD(0)' if method == 'td0' else 'MC'} a={alpha:<5}"
        print(f"{label:<16}" + "".join(f"{mean[c]:8.3f}" for c in checkpoints) + f"   ±{se:.3f}")
        starts.append(mean[0])
        ends.append(mean[-1])
    # Every setting starts from the same v and ends up closer to the truth than it started.
    np.testing.assert_allclose(starts, starts[0], atol=1e-12)
    assert all(end < start for start, end in zip(starts, ends))
