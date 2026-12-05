"""Model-free prediction: TD(0) vs constant-alpha Monte Carlo, learning V from sampled episodes.

v[s] is indexed by state; terminal states have v = 0 and are never updated. An episode is
(states, rewards) with len(states) == len(rewards) + 1, and rewards[t] is paid on the step
states[t] -> states[t + 1]. The full contract is in test_td.py's docstring.

Check one function at a time:
    uv run pytest rl/tabular/test_td.py -k td0_update
    uv run pytest rl/tabular/test_td.py -k mc_update
    uv run pytest rl/tabular/test_td.py -k "rms or learning_curve"
    uv run pytest rl/tabular/test_td.py -k report -s
"""

import numpy as np

import rl.tabular.random_walk as rw


def td0_update(v, states, rewards, alpha, gamma):
    """One episode of online TD(0), updating after every step. Returns a new float v."""
    v = np.array(v, dtype=float)
    for t in range(len(rewards)):
        s = states[t]
        s_next = states[t + 1]
        r = rewards[t]
        v[s] += alpha * (r + gamma * v[s_next] - v[s])
    return v


def mc_update(v, states, rewards, alpha, gamma):
    """One episode of every-visit constant-alpha MC, after the episode ends. Returns a new float v."""
    v = np.array(v, dtype=float)
    T = len(rewards)
    G = 0.0
    for t in reversed(range(T)):
        s = states[t]
        r = rewards[t]
        G = r + gamma * G
        v[s] += alpha * (G - v[s])
    return v


def rms_error(v, v_true):
    """Root-mean-square error over the non-terminal states 1..n. Returns a Python float."""
    n_states = len(v_true) - 2
    return np.sqrt(np.mean((v[1:n_states + 1] - v_true[1:n_states + 1])**2))


def learning_curve(method, alpha, n_episodes, rng, n_states=5, v_init=0.5):
    """RMS error before any episode and after each of n_episodes. method: "td0" or "mc".

    Returns a float array (n_episodes + 1,).
    """
    v = np.full(n_states + 2, v_init, dtype=float)
    v[0] = 0.0
    v[-1] = 0.0
    v_true = rw.true_values(n_states)
    errors = [rms_error(v, v_true)]
    for _ in range(n_episodes):
        states, rewards = rw.episode(rng, n_states)
        if method == "td0":
            v = td0_update(v, states, rewards, alpha, 1.0)
        elif method == "mc":
            v = mc_update(v, states, rewards, alpha, 1.0)
        else:
            raise ValueError("method must be 'td0' or 'mc'")
        errors.append(rms_error(v, v_true))
    return np.array(errors)
