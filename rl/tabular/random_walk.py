"""The 5-state random walk from Sutton & Barto, Example 6.2 (final 2nd edition).

States 0, 1, ..., n + 1. States 1..n are non-terminal (A..E when n = 5); 0 and n + 1 are
terminal. Every episode starts in the centre, (n + 1) // 2. Each step moves left or right with
probability 1/2. Stepping onto n + 1 pays +1; every other step pays 0. gamma = 1.

Check with:  uv run pytest rl/tabular/test_td.py -k walk
"""

import numpy as np


def episode(rng, n_states=5):
    """Run one episode from the centre until it hits 0 or n_states + 1.

    Returns (states, rewards):
        states:  int array (T + 1,), from the centre to the terminal state it ended in
        rewards: float array (T,), rewards[t] = reward for the step states[t] -> states[t + 1]
    All randomness comes from rng (a np.random.Generator); no global seeding.
    """
    start = (n_states + 1)//2

    states = [start]
    rewards = []

    while True:
        step = rng.choice([-1, 1])
        next_state = states[-1] + step
        states.append(next_state)

        if next_state == n_states + 1:
            rewards.append(1.0)
            break
        elif next_state == 0:
            rewards.append(0.0)
            break
        else:
            rewards.append(0.0)
    return np.array(states), np.array(rewards)


def true_values(n_states=5):
    """Exact V of the walk: float array (n_states + 2,), with both terminal entries 0."""
    V = np.zeros(n_states + 2)
    for s in range(1, n_states + 1):
        V[s] = s / (n_states + 1)
    return V    