"""Mixed-quality recordings: two weak CartPole drivers to mix in with the expert, and filtered
behaviour cloning's data, the best whole episodes by return. Contract in test_mixed.py's docstring.

    uv run pytest rl/behaviour_cloning/test_mixed.py -k driver   # lean_driver and swing_driver
    uv run pytest rl/behaviour_cloning/test_mixed.py -k best     # best_episodes
"""

import numpy as np
import torch

import rl.behaviour_cloning.bc as bc

# A CartPole observation is [cart position, cart velocity, pole angle, pole angular velocity].
# A positive angle means the pole leans right, a positive angular velocity means it's turning right.
# Action 1 pushes the cart right, action 0 pushes it left. The environment steps every 0.02 s.


def lean_driver(obs):
    """A weak CartPole driver that pushes the cart toward the side the pole leans: right when it
    leans right, left otherwise. It reacts to where the pole is, not where it's heading, so it keeps
    pushing the same way even while the pole is already swinging back. It overcorrects, the swings
    grow, and the pole falls after about 42 steps (under a second)."""
    return 1 if obs[2] > 0 else 0


def swing_driver(obs):
    """A weak CartPole driver that pushes the cart toward the side the pole is turning: right when
    it turns right, left otherwise. Catching each fall early keeps the pole up, but it never looks
    at where the cart is, so the cart drifts and runs off the track after about 200 steps (about
    4 seconds)."""
    return 1 if obs[3] > 0 else 0


def best_episodes(demos, fraction):
    """The data filtered behaviour cloning trains on. Rank the episodes by return, best first (equal
    returns keep their play order), and take them in that order until they hold at least
    fraction * len(demos.actions) rows. Returns those episodes in play order, renumbered 0, 1, 2, ..."""
    n_episodes = len(demos.returns)
    if n_episodes == 0:
        raise ValueError("the recording has no episodes")
    if not 0 < fraction <= 1:  # this also catches NaN, because every comparison with NaN is False
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    lengths = torch.bincount(demos.episode, minlength=n_episodes).tolist()  # rows in each episode
    # sorted() is stable, so episodes with equal returns stay in play order. (torch.argsort only
    # does that with stable=True; without it, ties get shuffled once there are 17 or more values.)
    ranked = sorted(range(n_episodes), key=lambda e: -demos.returns[e])

    target = fraction * len(demos.actions)
    taken, rows_taken = [], 0
    for e in ranked:
        taken.append(e)
        rows_taken += lengths[e]
        if rows_taken >= target:  # checked after adding, so at least one episode is always taken
            break

    # Back to play order, then keep and renumber the rows the same way split_episodes does.
    ids = np.sort(taken)
    episode = demos.episode.numpy()
    mask = np.isin(episode, ids)
    renumbered = np.searchsorted(ids, episode[mask])  # ids is sorted, so ids[k] becomes k
    keep = torch.from_numpy(mask)
    return bc.Demos(
        obs=demos.obs[keep],
        actions=demos.actions[keep],
        episode=torch.as_tensor(renumbered, dtype=torch.int64),
        returns=[demos.returns[e] for e in ids],
    )