"""DQN with a replay buffer (M2): store every transition, train on random minibatches from the
store instead of on the transition just seen. Contract in test_replay.py's docstring.

    uv run pytest rl/dqn/test_replay.py -k buffer
    uv run pytest rl/dqn/test_replay.py
"""

import numpy as np
import torch

from rl.dqn import viz
from rl.dqn.dqn import dqn_loss, epsilon_greedy


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, rng):
        self.capacity = capacity
        self.rng = rng

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)

        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.terminated[self.ptr] = terminated

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size):
        """(obs, actions, rewards, next_obs, terminated) as tensors, batch_size rows, uniform with replacement."""
        if self.size == 0:
            raise ValueError("ReplayBuffer is empty; cannot sample.")
        
        idxs = self.rng.integers(self.size, size=batch_size)
        obs = torch.tensor(self.obs[idxs])
        actions = torch.tensor(self.actions[idxs])
        rewards = torch.tensor(self.rewards[idxs])
        next_obs = torch.tensor(self.next_obs[idxs])
        terminated = torch.tensor(self.terminated[idxs])
        return obs, actions, rewards, next_obs, terminated


def train_replay(env, q_net, optimizer, buffer, n_episodes, gamma, epsilon_fn, rng,
                 batch_size, learning_starts, seed=None, tracer=None):
    """train_online's loop, but each step adds to the buffer and trains on a sampled minibatch.
    tracer: optional nnviz Tracer (viz.make_tracer) that records one env step in every few; it reads
    the network and the buffer but never changes training."""
    returns = []
    global_step = 0
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed) if ep == 0 else env.reset()
        done = False
        ep_return = 0.0
        while not done:
            epsilon = epsilon_fn(global_step)
            action = epsilon_greedy(q_net, torch.tensor(obs), epsilon, rng)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_return += reward

            buffer.add(obs, action, reward, next_obs, terminated)
            rec = tracer.begin(**{"return so far": ep_return}) if tracer else None

            if len(buffer) >= learning_starts:
                batch = buffer.sample(batch_size)
                if rec:
                    traced = viz.before_update_replay(rec, q_net, obs, action, reward, next_obs, terminated,
                                                      gamma, epsilon, batch, buffer)
                optimizer.zero_grad()
                loss = dqn_loss(q_net, *batch, gamma)
                loss.backward()
                optimizer.step()
                if rec:
                    viz.after_update(rec, q_net, traced)

            obs = next_obs
            global_step += 1

        returns.append(ep_return)
    return returns
