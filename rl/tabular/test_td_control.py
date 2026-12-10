"""Tests for TD control: SARSA, Q-learning and Expected Sarsa on Cliff Walking (study topic #10),
written before the implementation.

Fill in the two stub files in rl/tabular/ until these pass:
    cliff_walking.py   the grid constants and step
    td_control.py      epsilon_greedy_probs, epsilon_greedy_action, sarsa_target,
                       q_learning_target, expected_sarsa_target, run_episode, train, greedy_path

    uv run pytest rl/tabular/test_td_control.py

Done when: the targets and the scripted episode match the hand-worked numbers, and you've compared
the report with what you wrote down (or can say why they differ).

Cliff Walking (S&B Example 6.6)
-------------------------------
A 4 x 12 grid, row 0 at the TOP. State s = row * 12 + col, so 0..47. Actions in the same order as
gridworld.py: 0 north, 1 south, 2 east, 3 west.

    row 0   .  .  .  .  .  .  .  .  .  .  .  .
    row 1   .  .  .  .  .  .  .  .  .  .  .  .
    row 2   .  .  .  .  .  .  .  .  .  .  .  .
    row 3   S  C  C  C  C  C  C  C  C  C  C  G        S = 36, the cliff C = 37..46, G = 47

Every step pays -1, the step into G included. A move off the grid leaves you where you are (still
-1). A move into the cliff pays -100 and sends you straight back to S; the episode goes on. The
episode ends when you step into G. gamma = 1.

Write these down BEFORE you write any code (a line or two each)
---------------------------------------------------------------
Setting for both: epsilon = 0.1, alpha = 0.5, Q starts at 0, 500 episodes, 50 runs.
1. Reward during training. The return of each training episode (exploration included), averaged
   over episodes 101-500: which is higher, SARSA or Q-learning? Roughly how far apart, and why?
   Where does Expected Sarsa land?
   Answer: SARSA is higher, roughly -20 to -30 vs -45 to -50 for Q-learning.
   Q-learning's target assumes greedy play next, so it learns the cliff-edge path, but it keeps
   exploring there: a random step down (epsilon / 4 = 2.5% per step, 10 cells above the cliff)
   means ~0.29 falls per episode, about -31. SARSA's target includes its own exploration, so it
   walks a safer row where a random "down" is harmless. Expected Sarsa learns the same values with
   less noise: a little better, about -20.
   Got: SARSA -27.1 +/- 0.4, Q-learning -49.6 +/- 0.5, Expected Sarsa -20.9 +/- 0.1.
2. The learned path. After training, follow the greedy action (epsilon = 0) from S. Whose path is
   shorter? Which row does each method walk along (13 steps = the row just above the cliff,
   15 = one row higher, 17 = the top row)? Does every run's greedy path reach G?
   Answer: Q-learning's is shortest, 13 steps along the row above the cliff;
   SARSA and Expected Sarsa walk a row or two higher (15 or 17). Not every run reaches G: SARSA's
   Q stays noisy (alpha = 0.5, one sampled a'), so a wall bump on the top row or two cells
   pointing at each other can become a greedy loop. epsilon-greedy escapes it by chance;
   epsilon = 0 never does.
   Got: Q-learning 13 steps x50; Expected Sarsa 15 x50; SARSA 17 x40, 19 x1, no G in 100 x9.
   Then run:  uv run pytest rl/tabular/test_td_control.py -k report -s    (about 20 s)
3. After the run, two or three sentences: you have only a fixed log of someone else's
   (s, a, r, s') transitions and can't act yourself. Does either update rule care, and why?
   Answer: Q-learning's target needs only (r, s') from the log and the max of
   my own Q(s', .), so it can still aim at Q* from someone else's data: off-policy, the basis of
   offline RL. SARSA needs a', the action of the policy being evaluated; with the logger's next
   action it evaluates the logger's policy instead of improving on it. The catch for Q-learning:
   the max also ranges over actions the log never tried at s'. Their Q is never trained (here it
   stays at 0, which beats every real, negative value), so the max chases them and bootstrapping
   spreads the error. Learning from actions in the data only, while still getting close to a max,
   is the idea behind IQL.

The contract the tests rely on
------------------------------
cliff_walking: module-level ints N_ROWS = 4, N_COLS = 12, N_STATES = 48, N_ACTIONS = 4, START = 36,
GOAL = 47, and
cliff_walking.step(s, a) -> (s_next, r, done)
    One move by the rules above. done is True only for the step into G. Never called with s = G.

td_control.epsilon_greedy_probs(q_s, epsilon) -> probs
    q_s holds the values of every action in one state (a list or array, ints included). Every
    action gets epsilon / n_actions; the remaining 1 - epsilon is split equally among the actions
    tied for the largest value (exact ties). Float array (n_actions,). Leaves q_s unchanged.

td_control.epsilon_greedy_action(rng, q_s, epsilon) -> a
    One action (an int) drawn with exactly those probabilities. All randomness comes from rng (a
    np.random.Generator); no global seeding.

The three targets. q is a float array (n_states, n_actions); none of them changes it. If done,
each returns just r (a terminal state's row of q is never read). Otherwise, as a float:
    sarsa_target(q, r, s_next, a_next, done, gamma)           r + gamma * q[s_next, a_next]
    q_learning_target(q, r, s_next, done, gamma)              r + gamma * max over a of q[s_next, a]
    expected_sarsa_target(q, r, s_next, done, gamma, epsilon) r + gamma * sum over a of
                                                     probs[a] * q[s_next, a], with
                                                     probs = epsilon_greedy_probs(q[s_next], epsilon)

td_control.run_episode(q, method, alpha, epsilon, rng, gamma=1.0, max_steps=10_000)
        -> (total_reward, n_steps)
    method is "sarsa", "q_learning" or "expected_sarsa"; anything else raises ValueError. One
    episode from S, learning online: after every step, q[s, a] += alpha * (target - q[s, a]), with
    the method's target. q is updated IN PLACE.
    - Choose every action with epsilon_greedy_action (one test swaps in a scripted version, so call
      it by that name). rng is used only through it.
    - After each step, if s' is not G: choose the next action a' at s' BEFORE you update q[s, a],
      then actually take a' as the next action. SARSA's target needs a'. Q-learning and Expected
      Sarsa ignore it; for them the order only matters on a wall bump (s' = s). S&B's Q-learning
      box chooses after the update instead; both are Q-learning, but the tests use the order above
      for all three methods.
    - No action is chosen after the step into G.
    - Stop at G, or after max_steps steps even if G wasn't reached.
    total_reward is the sum of the rewards (a float); n_steps is the number of steps (an int).

td_control.train(method, n_episodes, alpha, epsilon, rng, gamma=1.0) -> (q, returns)
    q starts at zeros (N_STATES, N_ACTIONS); run_episode n_episodes times with the same q and rng.
    returns: float array (n_episodes,), each episode's total_reward.

td_control.greedy_path(q, max_steps=100) -> states
    Follow np.argmax(q[s]) from S (ties go to the lowest action) using step, until G or max_steps
    steps. Int array: states[0] = S, then the state after each step. Leaves q unchanged.

Suggested order, top to bottom:
    uv run pytest rl/tabular/test_td_control.py -k "cliff and not report"
    uv run pytest rl/tabular/test_td_control.py -k "probs or test_action"
    uv run pytest rl/tabular/test_td_control.py -k target
    uv run pytest rl/tabular/test_td_control.py -k "run_episode or train or greedy_path or learns"
    uv run pytest rl/tabular/test_td_control.py -k report -s
"""

from collections import Counter

import numpy as np
import pytest

import rl.tabular.cliff_walking as cw
import rl.tabular.td_control as tc

N, S, E, W = 0, 1, 2, 3
START, GOAL = 36, 47
CLIFF = range(37, 47)
METHODS = ["sarsa", "q_learning", "expected_sarsa"]
SHORTEST = [N] + [E] * 11 + [S]  # up, along the row above the cliff, down into G: 13 steps


def walk(actions, start=START):
    """States visited by taking these actions from start, using your step."""
    states = [start]
    for a in actions:
        states.append(cw.step(states[-1], a)[0])
    return states


def path_q(actions):
    """q with 1 on each (state, action) of the path and 0 elsewhere: the path is the unique greedy one."""
    q = np.zeros((48, 4))
    for s, a in zip(walk(actions), actions):
        q[s, a] = 1.0
    return q


class Script:
    """Stands in for epsilon_greedy_action: returns these actions in order, and records a copy of
    the q row it was asked about each time."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.seen = []

    def __call__(self, rng, q_s, epsilon):
        if not self.actions:
            raise AssertionError("epsilon_greedy_action was called more often than the script has "
                                 f"actions ({len(self.seen)})")
        self.seen.append(np.array(q_s, dtype=float))
        return self.actions.pop(0)


# ---------------------------------------------------------------------------
# 1. Cliff Walking
# ---------------------------------------------------------------------------
def test_cliff_layout_constants():
    assert (cw.N_ROWS, cw.N_COLS, cw.N_STATES, cw.N_ACTIONS) == (4, 12, 48, 4)
    assert (cw.START, cw.GOAL) == (START, GOAL)


@pytest.mark.parametrize("s, a, expected", [
    (0, E, (1, -1.0, False)),      # row-major numbering: east is +1 ...
    (0, S, (12, -1.0, False)),     # ... south is +12
    (0, N, (0, -1.0, False)),      # wall: stay put, still -1
    (0, W, (0, -1.0, False)),
    (11, E, (11, -1.0, False)),
    (START, N, (24, -1.0, False)),
    (START, W, (START, -1.0, False)),
    (START, S, (START, -1.0, False)),
    (START, E, (START, -100.0, False)),  # first cliff cell: -100, back to S, not done
    (24, S, (START, -1.0, False)),       # an ordinary move that happens to land on S
    (25, S, (START, -100.0, False)),
    (34, S, (START, -100.0, False)),     # last cliff cell
    (35, S, (GOAL, -1.0, True)),         # into G: -1, done
    (35, E, (35, -1.0, False)),
])
def test_cliff_step_by_hand(s, a, expected):
    s_next, r, done = cw.step(s, a)
    assert (s_next, r, bool(done)) == expected


def test_cliff_every_transition_follows_the_rules():
    for s in range(48):
        if s == GOAL or s in CLIFF:
            continue
        row, col = divmod(s, 12)
        for a, (dr, dc) in enumerate([(-1, 0), (1, 0), (0, 1), (0, -1)]):
            s_next, r, done = cw.step(s, a)
            nr, nc = row + dr, col + dc
            target = nr * 12 + nc if (0 <= nr < 4 and 0 <= nc < 12) else s
            if target in CLIFF:
                assert (s_next, r, bool(done)) == (START, -100.0, False)
            else:
                assert (s_next, r, bool(done)) == (target, -1.0, target == GOAL)


def test_cliff_shortest_path_by_hand():
    s, total = START, 0.0
    for t, a in enumerate(SHORTEST):
        s, r, done = cw.step(s, a)
        total += r
        assert bool(done) == (t == len(SHORTEST) - 1)
    assert (s, total) == (GOAL, -13.0)


# ---------------------------------------------------------------------------
# 2. epsilon-greedy
# ---------------------------------------------------------------------------
def test_probs_match_your_hand_exercise():
    # One greedy action (5). epsilon = 0.1: each action 0.1 / 4 = 0.025, the greedy one + 0.9.
    np.testing.assert_allclose(tc.epsilon_greedy_probs([1, 5, -2, 0], 0.1),
                               [0.025, 0.925, 0.025, 0.025], atol=1e-12)


def test_probs_split_ties():
    # Two actions tied at 3 share the 1 - epsilon = 0.8: 0.05 + 0.4 each.
    np.testing.assert_allclose(tc.epsilon_greedy_probs([3, 3, 0, 0], 0.2),
                               [0.45, 0.45, 0.05, 0.05], atol=1e-12)
    np.testing.assert_allclose(tc.epsilon_greedy_probs(np.zeros(4), 0.1), [0.25] * 4, atol=1e-12)


def test_probs_at_epsilon_zero_and_one():
    np.testing.assert_allclose(tc.epsilon_greedy_probs([1, 5, -2, 0], 0.0), [0, 1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(tc.epsilon_greedy_probs([1, 5, -2, 0], 1.0), [0.25] * 4, atol=1e-12)


@pytest.mark.parametrize("n_actions", [2, 4, 6])
def test_probs_sum_to_one_and_leave_q_s_alone(n_actions):
    rng = np.random.default_rng(n_actions)
    for _ in range(50):
        q_s = rng.integers(-3, 3, size=n_actions)  # ints, with plenty of ties
        before = q_s.copy()
        probs = np.asarray(tc.epsilon_greedy_probs(q_s, 0.3))
        assert probs.shape == (n_actions,)
        assert (probs >= 0).all() and probs.sum() == pytest.approx(1.0, abs=1e-12)
        assert probs[q_s == q_s.max()].min() > probs.max() - 1e-12  # all tied best are equal and highest
        np.testing.assert_array_equal(q_s, before)


@pytest.mark.parametrize("q_s, epsilon", [([1, 5, -2, 0], 0.3), ([3, 3, 0, 0], 0.2)])
def test_action_frequencies_match_the_probs(q_s, epsilon):
    n_draws = 40_000
    rng = np.random.default_rng(3)
    actions = [tc.epsilon_greedy_action(rng, q_s, epsilon) for _ in range(n_draws)]
    assert set(actions) <= {0, 1, 2, 3}
    freq = np.bincount(actions, minlength=4) / n_draws
    probs = tc.epsilon_greedy_probs(q_s, epsilon)
    se = np.sqrt(probs * (1 - probs) / n_draws)
    assert (np.abs(freq - probs) < 4.5 * se).all(), (freq, probs)


def test_action_uses_only_the_rng_you_pass():
    def draws(seed):
        rng = np.random.default_rng(seed)
        return [tc.epsilon_greedy_action(rng, [0, 0, 1, 0], 0.5) for _ in range(50)]
    np.random.seed(0)
    a = draws(42)
    np.random.seed(1)
    b = draws(42)
    assert a == b
    assert a != draws(43)


# ---------------------------------------------------------------------------
# 3. The three targets
# ---------------------------------------------------------------------------
def target_q():
    q = np.zeros((4, 4))
    q[2] = [1, 5, -2, 0]  # one greedy action
    q[3] = [3, 3, 0, 0]   # a tie
    return q


def test_targets_match_your_hand_exercise():
    # s' = 2, q[s'] = [1, 5, -2, 0], r = -1, gamma = 0.9.
    #   SARSA, a' = 2 (exploring):  -1 + 0.9 * (-2) = -2.8
    #   SARSA, a' = 1 (greedy):     -1 + 0.9 * 5    =  3.5
    #   Q-learning:                 -1 + 0.9 * 5    =  3.5   whatever a' is
    #   Expected Sarsa, eps = 0.1:  probs [0.025, 0.925, 0.025, 0.025],
    #                               E = 0.025 + 4.625 - 0.05 + 0 = 4.6, so -1 + 0.9 * 4.6 = 3.14
    q = target_q()
    assert tc.sarsa_target(q, -1.0, 2, 2, False, 0.9) == pytest.approx(-2.8, abs=1e-12)
    assert tc.sarsa_target(q, -1.0, 2, 1, False, 0.9) == pytest.approx(3.5, abs=1e-12)
    assert tc.q_learning_target(q, -1.0, 2, False, 0.9) == pytest.approx(3.5, abs=1e-12)
    assert tc.expected_sarsa_target(q, -1.0, 2, False, 0.9, 0.1) == pytest.approx(3.14, abs=1e-12)


def test_expected_sarsa_target_with_a_tie():
    # q[s'] = [3, 3, 0, 0], eps = 0.2: probs [0.45, 0.45, 0.05, 0.05], E = 2.7. The max is 3.
    q = target_q()
    assert tc.expected_sarsa_target(q, 0.0, 3, False, 1.0, 0.2) == pytest.approx(2.7, abs=1e-12)
    assert tc.q_learning_target(q, 0.0, 3, False, 1.0) == pytest.approx(3.0, abs=1e-12)


def test_expected_sarsa_target_is_the_sarsa_target_averaged_over_a_next():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=(5, 4))
        q[1, :2] = q[1, 2]  # make row 1 a three-way tie
        s_next = int(rng.integers(5))
        r, gamma, eps = rng.normal(), rng.uniform(0.5, 1.0), rng.uniform(0.0, 1.0)
        probs = tc.epsilon_greedy_probs(q[s_next], eps)
        average = sum(probs[a] * tc.sarsa_target(q, r, s_next, a, False, gamma) for a in range(4))
        assert tc.expected_sarsa_target(q, r, s_next, False, gamma, eps) == pytest.approx(average, abs=1e-12)


def test_expected_sarsa_target_with_epsilon_zero_is_q_learning():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(6, 4))  # continuous values: no ties
    for s_next in range(6):
        assert (tc.expected_sarsa_target(q, -1.0, s_next, False, 0.9, 0.0)
                == pytest.approx(tc.q_learning_target(q, -1.0, s_next, False, 0.9), abs=1e-12))


def test_targets_at_the_goal_are_just_the_reward():
    q = np.full((4, 4), 1e6)  # a terminal state's row must not be read
    assert tc.sarsa_target(q, -1.0, 3, 0, True, 0.9) == -1.0
    assert tc.q_learning_target(q, -1.0, 3, True, 0.9) == -1.0
    assert tc.expected_sarsa_target(q, -1.0, 3, True, 0.9, 0.1) == -1.0


def test_targets_return_floats_and_leave_q_alone():
    q = target_q()
    before = q.copy()
    values = [tc.sarsa_target(q, -1.0, 2, 0, False, 0.9),
              tc.q_learning_target(q, -1.0, 2, False, 0.9),
              tc.expected_sarsa_target(q, -1.0, 2, False, 0.9, 0.1)]
    assert all(isinstance(v, float) for v in values)
    np.testing.assert_array_equal(q, before)


# ---------------------------------------------------------------------------
# 4. One episode
# ---------------------------------------------------------------------------
def hand_q():
    q = np.zeros((48, 4))
    q[START] = [-6, -9, -4, -10]  # greedy here is E (the made-up numbers don't need to make sense)
    q[24] = [-5, -6, -2, -8]      # greedy E
    q[25] = [-7, -20, -3, -6]     # greedy E
    return q


# alpha = 0.5, gamma = 1, eps = 0.2, so the greedy action gets 0.85 and each other action 0.05.
# Scripted actions: W from S (a wall bump: back on S), then N, then E, then a' = N at 25.
# max_steps = 3, so the episode stops after the third update.
#
#                            SARSA                  Q-learning            Expected Sarsa
# 1. S -W-> S, r = -1, a' = N
#      target                -1 + Q(S,N) = -7       -1 + Q(S,E) = -5      -1 + E[Q(S,.)] = -1 - 4.65
#      Q(S,W): -10 ->        -8.5                   -7.5                  -7.825
# 2. S -N-> 24, r = -1, a' = E
#      target                -1 + Q(24,E) = -3      -1 + Q(24,E) = -3     -1 - 2.65
#      Q(S,N): -6 ->         -4.5                   -4.5                  -4.825
# 3. 24 -E-> 25, r = -1, a' = N (exploring)
#      target                -1 + Q(25,N) = -8      -1 + Q(25,E) = -4     -1 - 4.2
#      Q(24,E): -2 ->        -5                     -3                    -3.6
HAND = {
    "sarsa":          {START: [-4.5, -9, -4, -8.5],     24: [-5, -6, -5, -8]},
    "q_learning":     {START: [-4.5, -9, -4, -7.5],     24: [-5, -6, -3, -8]},
    "expected_sarsa": {START: [-4.825, -9, -4, -7.825], 24: [-5, -6, -3.6, -8]},
}


@pytest.mark.parametrize("method", METHODS)
def test_run_episode_matches_your_hand_exercise(monkeypatch, method):
    script = Script([W, N, E, N])
    monkeypatch.setattr(tc, "epsilon_greedy_action", script)
    q = hand_q()
    total, n_steps = tc.run_episode(q, method, 0.5, 0.2, np.random.default_rng(0), gamma=1.0,
                                    max_steps=3)
    assert (total, n_steps) == (-3.0, 3)
    expected = hand_q()
    for s, row in HAND[method].items():
        expected[s] = row
    np.testing.assert_allclose(q, expected, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_run_episode_chooses_a_next_before_the_update(monkeypatch, method):
    # Same scripted episode. Each action is chosen from the q row of the state it's taken in, and
    # a' is chosen before q[s, a] changes: after the wall bump, a' is chosen on S while Q(S,W)
    # is still -10.
    script = Script([W, N, E, N])
    monkeypatch.setattr(tc, "epsilon_greedy_action", script)
    tc.run_episode(hand_q(), method, 0.5, 0.2, np.random.default_rng(0), gamma=1.0, max_steps=3)
    assert len(script.seen) == 4
    for seen, s in zip(script.seen, [START, START, 24, 25]):
        np.testing.assert_array_equal(seen, hand_q()[s])


@pytest.mark.parametrize("method", METHODS)
def test_run_episode_stops_at_the_goal_without_bootstrapping_from_it(monkeypatch, method):
    # The shortest path, scripted, from q = 0, with junk in G's row. Every step's target is
    # -1 + 0 = -1 (and just r = -1 into G), so each (s, a) on the path goes 0 -> -0.5.
    script = Script(SHORTEST)
    monkeypatch.setattr(tc, "epsilon_greedy_action", script)
    q = np.zeros((48, 4))
    q[GOAL] = 100.0
    total, n_steps = tc.run_episode(q, method, 0.5, 0.1, np.random.default_rng(0))
    assert (total, n_steps) == (-13.0, 13)
    assert len(script.seen) == 13  # no action is chosen after the step into G
    expected = np.zeros((48, 4))
    expected[GOAL] = 100.0
    for s, a in zip(walk(SHORTEST), SHORTEST):
        expected[s, a] = -0.5
    np.testing.assert_allclose(q, expected, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_run_episode_with_epsilon_zero_follows_the_greedy_action(method):
    q = path_q(SHORTEST)
    before = q.copy()
    total, n_steps = tc.run_episode(q, method, 0.0, 0.0, np.random.default_rng(0))
    assert (total, n_steps) == (-13.0, 13)
    np.testing.assert_array_equal(q, before)  # alpha = 0: nothing learned


def test_run_episode_stops_after_max_steps():
    q = np.zeros((48, 4))
    q[START, E] = 1.0  # greedy: off S into the cliff, back to S, forever
    total, n_steps = tc.run_episode(q, "q_learning", 0.0, 0.0, np.random.default_rng(0), max_steps=5)
    assert (total, n_steps) == (-500.0, 5)


@pytest.mark.parametrize("method", METHODS)
def test_run_episode_rewards_add_up(method):
    # Every step pays -1, and each fall pays 99 more, so -total - n_steps is a multiple of 99.
    q = np.zeros((48, 4))
    rng = np.random.default_rng(4)
    for _ in range(20):
        total, n_steps = tc.run_episode(q, method, 0.5, 0.1, rng)
        falls = (-total - n_steps) / 99
        assert falls >= 0 and falls == int(falls), (total, n_steps)
        assert n_steps == int(n_steps) and n_steps >= 13


@pytest.mark.parametrize("method", METHODS)
def test_run_episode_is_reproducible_and_ignores_the_global_rng(method):
    np.random.seed(0)
    q1 = np.zeros((48, 4))
    out1 = tc.run_episode(q1, method, 0.5, 0.1, np.random.default_rng(8))
    np.random.seed(1)
    q2 = np.zeros((48, 4))
    out2 = tc.run_episode(q2, method, 0.5, 0.1, np.random.default_rng(8))
    assert out1 == out2
    np.testing.assert_array_equal(q1, q2)
    assert (q1 != 0).any()  # q was updated in place


def test_run_episode_rejects_an_unknown_method():
    with pytest.raises(ValueError):
        tc.run_episode(np.zeros((48, 4)), "td0", 0.5, 0.1, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# 5. Training and the greedy path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_train_matches_repeated_run_episode(method):
    q, returns = tc.train(method, 30, 0.5, 0.1, np.random.default_rng(12))
    q_replay = np.zeros((48, 4))
    rng = np.random.default_rng(12)
    expected = [tc.run_episode(q_replay, method, 0.5, 0.1, rng)[0] for _ in range(30)]
    assert np.shape(q) == (48, 4) and np.shape(returns) == (30,)
    np.testing.assert_allclose(returns, expected, atol=1e-12)
    np.testing.assert_allclose(q, q_replay, atol=1e-12)


def test_greedy_path_follows_the_argmax():
    top_row = [N] * 3 + [E] * 11 + [S] * 3
    states = tc.greedy_path(path_q(top_row))
    assert list(states) == [36, 24, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 23, 35, 47]


def test_greedy_path_breaks_ties_to_the_lowest_action_and_stops_at_max_steps():
    # All zeros: argmax is N everywhere, so it climbs to row 0 and bumps the wall from then on.
    assert list(tc.greedy_path(np.zeros((48, 4)), max_steps=6)) == [36, 24, 12, 0, 0, 0, 0]


def test_greedy_path_shows_a_fall_and_leaves_q_alone():
    q = np.zeros((48, 4))
    q[START, E] = 1.0
    before = q.copy()
    assert list(tc.greedy_path(q, max_steps=3)) == [START] * 4
    np.testing.assert_array_equal(q, before)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_learns(method):
    for seed in range(3):
        _, returns = tc.train(method, 200, 0.5, 0.1, np.random.default_rng([7, seed]))
        assert returns[-50:].mean() > max(returns[:10].mean(), -100.0)


# ---------------------------------------------------------------------------
# 6. The experiment (block 17): run with -s and compare with what you wrote down
# ---------------------------------------------------------------------------
def path_map(states):
    grid = [["." for _ in range(12)] for _ in range(4)]
    for c in range(1, 11):
        grid[3][c] = "C"
    for s in states:
        row, col = divmod(int(s), 12)
        grid[row][col] = "*"
    grid[3][0], grid[3][11] = "S", "G"
    return ["  " + " ".join(row) for row in grid]


def test_report_cliff_walking():
    n_runs, n_episodes, alpha, eps = 50, 500, 0.5, 0.1
    windows = [(1, 10), (11, 50), (51, 100), (101, 500)]
    print(f"\nCliff Walking, alpha = {alpha}, epsilon = {eps}, {n_runs} runs of {n_episodes} episodes")
    print("Mean return per training episode (exploration included)")
    print("episodes       " + "".join(f"{f'{a}-{b}':>10}" for a, b in windows) + "   ± SE (101-500)")
    paths, maps, firsts, lasts = {}, {}, {}, {}
    for method in METHODS:
        returns, lengths = [], []
        for r in range(n_runs):
            q, ret = tc.train(method, n_episodes, alpha, eps, np.random.default_rng([2026, r]))
            states = np.asarray(tc.greedy_path(q))
            returns.append(ret)
            lengths.append(len(states) - 1 if states[-1] == GOAL else None)
            if r == 0:
                maps[method] = path_map(states)
        returns = np.array(returns, dtype=float)
        late = returns[:, 100:].mean(axis=1)
        print(f"{method:<15}" + "".join(f"{returns[:, a - 1:b].mean():10.1f}" for a, b in windows)
              + f"   ±{late.std(ddof=1) / np.sqrt(n_runs):.1f}")
        paths[method] = Counter("no G in 100" if n is None else f"{n} steps" for n in lengths)
        firsts[method], lasts[method] = returns[:, :10].mean(), late.mean()
    print("\nGreedy path after training (epsilon = 0), over the runs")
    for method in METHODS:
        print(f"{method:<15}" + ", ".join(f"{k} x{v}" for k, v in sorted(paths[method].items())))
    print("\nRun 0's greedy path (* = visited)")
    for method in METHODS:
        print(method)
        print("\n".join(maps[method]))
    for method in METHODS:
        assert lasts[method] > firsts[method]