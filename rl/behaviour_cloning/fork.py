"""A fork in the road: a task with two good ways through and a bad one between them, two drivers who
take one way each, and what a copy of them gets to see. Contract in test_fork.py's docstring.

    uv run pytest rl/behaviour_cloning/test_fork.py -k fork       # Fork, the task
    uv run pytest rl/behaviour_cloning/test_fork.py -k drivers    # left_driver and right_driver
    uv run pytest rl/behaviour_cloning/test_fork.py -k drive_     # drive, which plays and keeps outcomes
    uv run pytest rl/behaviour_cloning/test_fork.py -k coarse     # coarse, the blurred view
"""

from typing import NamedTuple

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

# A car drives up a straight road, one step forward per time step, and can only choose how much to
# steer sideways. x is its sideways position, 0 in the middle of the road, negative to the left.
STEPS = 32        # every episode that doesn't crash lasts this many steps
WALL_STEP = 16    # a wall stands across the middle of the road at this step...
WALL_HALF = 1.0   # ...covering |x| < WALL_HALF
STEER = 0.15      # sideways move per step at full steering (steering is between -1 and +1)
WIND = 0.01       # standard deviation of a random sideways push every step
START = 0.05      # every episode starts at an x drawn uniformly from [-START, START]
EDGE = 2.5        # |x| > EDGE is off the road and ends the episode
HOME = 0.5        # an episode that lasts all STEPS steps succeeds if it ends with |x| < HOME

TURN_STEP = 8     # the drivers go straight until this step
CLEAR = 1.15      # they turn out until they're at least this far to their side
BACK = 0.15       # after the wall they turn back until they're at most this far from the middle

GRID = 0.5        # the coarse view rounds x to the nearest multiple of this


class Fork(gym.Env):
    """The road. Observation: [x, step / STEPS] as float32. Action: a steering amount, clipped to
    [-1, 1]. Reward 1 on the last step of a successful episode, 0 everywhere else."""

    def __init__(self):
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(), dtype=np.float32)
        self.x, self.t = 0.0, 0

    def _obs(self):
        return np.array([self.x, self.t / STEPS], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.x = float(self.np_random.uniform(-START, START))
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        steer = float(np.clip(action, -1.0, 1.0))
        self.x += STEER * steer + WIND * float(self.np_random.normal())
        self.t += 1
        if self.t == WALL_STEP and abs(self.x) < WALL_HALF:
            outcome = "wall"
        elif abs(self.x) > EDGE:
            outcome = "off road"
        elif self.t == STEPS:
            outcome = "home" if abs(self.x) < HOME else "lost"
        else:
            outcome = None
        reward = 1.0 if outcome == "home" else 0.0
        return self._obs(), reward, outcome is not None, False, {"outcome": outcome}


def _driver(obs, side):
    x, step = float(obs[0]), round(float(obs[1]) * STEPS)
    if step < TURN_STEP:
        return 0
    if step < WALL_STEP:
        return side if side * x < CLEAR else 0
    return -side if side * x > BACK else 0


def left_driver(obs):
    """Goes straight until TURN_STEP, then turns fully left until x is at most -CLEAR, holds that
    line past the wall, then turns fully right until x is at least -BACK. Always passes left."""
    return _driver(obs, -1)


def right_driver(obs):
    """left_driver mirrored: turns right at TURN_STEP, passes the wall on the right, comes back."""
    return _driver(obs, +1)


class Episode(NamedTuple):
    """One episode as drive played it."""

    steers: list   # the steering returned at every step, as Python floats
    xs: list       # x at the start of every step, then after the last: one more entry than steers
    outcome: str   # how it ended: "home", "lost", "wall" or "off road"


def drive(act, n_episodes, seed):
    """Play n_episodes on a fresh Fork with act(obs) -> steering, and keep what bc.rollout drops: the
    exact x at every step and how each episode ended. Only the first reset is seeded, as in bc.rollout."""
    env = Fork()
    episodes = []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed) if k == 0 else env.reset()
        steers, xs, outcome = [], [env.x], None
        while outcome is None:
            steer = float(act(obs))
            obs, _, _, _, info = env.step(steer)
            steers.append(steer)
            xs.append(env.x)
            outcome = info["outcome"]
        episodes.append(Episode(steers, xs, outcome))
    return episodes


def coarse(obs, grid=GRID):
    """What a copy with a blurred view sees: obs with x rounded to the nearest multiple of grid
    (halves to even), the step left alone. obs is a float32 tensor of shape (..., 2); returns a new one."""
    out = obs.clone()
    out[..., 0] = torch.round(obs[..., 0] / grid) * grid
    return out
