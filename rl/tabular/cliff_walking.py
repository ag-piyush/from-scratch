"""Cliff Walking from Sutton & Barto, Example 6.6 (final 2nd edition).

A 4 x 12 grid, row 0 at the TOP; state s = row * 12 + col. Actions as in gridworld.py:
0 north, 1 south, 2 east, 3 west. S = 36 (bottom left), G = 47 (bottom right), and the cliff is
37..46 between them. Every step pays -1, the step into G included; a move off the grid leaves you
where you are. A move into the cliff pays -100 and sends you back to S (the episode goes on).
The episode ends on the step into G.

Define the module-level ints N_ROWS, N_COLS, N_STATES, N_ACTIONS, START and GOAL.

Check with:  uv run pytest rl/tabular/test_td_control.py -k cliff
"""

N_ROWS = 4
N_COLS = 12
N_STATES = 48
N_ACTIONS = 4
START = 36
GOAL = 47

def step(s, a):
    """One move from state s with action a. Returns (s_next, r, done)."""
    row, col = divmod(s, N_COLS)
    if a == 0:  # north
        row = max(0, row - 1)
    elif a == 1:  # south
        row = min(N_ROWS - 1, row + 1)
    elif a == 2:  # east
        col = min(N_COLS - 1, col + 1)
    elif a == 3:  # west
        col = max(0, col - 1)
    else:
        raise ValueError(f"Invalid action {a}")
    s_next = row * N_COLS + col
    if s_next == GOAL:
        return s_next, -1.0, True
    elif s_next > START and s_next < GOAL:
        return START, -100.0, False
    else:
        return s_next, -1.0, False
