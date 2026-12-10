"""Model-free control: SARSA, Q-learning and Expected Sarsa, learning Q from experience on
Cliff Walking.

q[s, a] is a float array (N_STATES, N_ACTIONS). All three methods take the same step,
q[s, a] += alpha * (target - q[s, a]); only the target differs. The full contract is in
test_td_control.py's docstring.

Check one group at a time:
    uv run pytest rl/tabular/test_td_control.py -k "probs or action"
    uv run pytest rl/tabular/test_td_control.py -k target
    uv run pytest rl/tabular/test_td_control.py -k "run_episode or train or greedy_path or learns"
    uv run pytest rl/tabular/test_td_control.py -k report -s
"""

import numpy as np

import rl.tabular.cliff_walking as cw


def epsilon_greedy_probs(q_s, epsilon):
    """epsilon-greedy probabilities over the actions in one state, ties split equally."""
    q_s = np.asarray(
        q_s, dtype=float
    )  # float view of a list/int array; only read, never written
    n = len(q_s)
    probs = np.full(n, epsilon / n)  # random part: every action gets epsilon / n
    best = q_s == q_s.max()  # mask of all actions tied for the max
    probs[best] += (1.0 - epsilon) / best.sum()  # greedy part, split over the ties
    return probs


def epsilon_greedy_action(rng, q_s, epsilon):
    """One action (an int) drawn from epsilon_greedy_probs(q_s, epsilon) using rng."""
    probs = epsilon_greedy_probs(q_s, epsilon)
    return int(rng.choice(len(q_s), p=probs))


def sarsa_target(q, r, s_next, a_next, done, gamma):
    """r + gamma * q[s_next, a_next], or r if done."""
    if done:
        return r
    else:
        return r + gamma * q[s_next, a_next]


def q_learning_target(q, r, s_next, done, gamma):
    """r + gamma * max_a q[s_next, a], or r if done."""
    if done:
        return r
    else:
        return r + gamma * q[s_next].max()


def expected_sarsa_target(q, r, s_next, done, gamma, epsilon):
    """r + gamma * (expected q[s_next, a] under epsilon-greedy), or r if done."""
    if done:
        return r
    else:
        probs = epsilon_greedy_probs(q[s_next], epsilon)
        return r + gamma * np.dot(probs, q[s_next])


def run_episode(q, method, alpha, epsilon, rng, gamma=1.0, max_steps=10_000):
    """One episode from START, updating q in place. Returns (total_reward, n_steps)."""

    if method not in ("sarsa", "q_learning", "expected_sarsa"):
        raise ValueError(f"unknown method {method!r}")

    s = cw.START
    a = epsilon_greedy_action(rng, q[s], epsilon)  # first action
    total, n_steps = 0.0, 0

    while True:
        s_next, r, done = cw.step(s, a)
        # a' is chosen BEFORE q[s, a] changes; no action after the step into G
        a_next = None if done else epsilon_greedy_action(rng, q[s_next], epsilon)

        if method == "sarsa":
            target = sarsa_target(q, r, s_next, a_next, done, gamma)
        elif method == "q_learning":
            target = q_learning_target(q, r, s_next, done, gamma)
        else:
            target = expected_sarsa_target(q, r, s_next, done, gamma, epsilon)

        q[s, a] += alpha * (target - q[s, a])  # in place

        total += r
        n_steps += 1

        if done or n_steps >= max_steps:
            return total, n_steps
        s, a = s_next, a_next  # take the same a' that went into the target


def train(method, n_episodes, alpha, epsilon, rng, gamma=1.0):
    """q from zeros, n_episodes episodes. Returns (q, returns)."""
    q = np.zeros((cw.N_STATES, cw.N_ACTIONS), dtype=float)
    returns = []
    for _ in range(n_episodes):
        total, _ = run_episode(q, method, alpha, epsilon, rng, gamma)
        returns.append(total)
    return q, np.array(returns)


def greedy_path(q, max_steps=100):
    """States visited from START following argmax q (ties to the lowest action)."""
    s = cw.START
    path = [s]
    for _ in range(max_steps):
        a = int(q[s].argmax())
        s, _, done = cw.step(s, a)
        path.append(s)
        if done:
            break
    return np.array(path)
