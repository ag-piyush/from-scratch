"""DQN with a target network: a frozen copy of the Q-network computes the TD target, and is
refreshed from the online network every few updates. Contract in test_target.py's docstring.

    uv run pytest rl/dqn/test_target.py
"""

import copy

import torch

from rl.dqn import viz
from rl.dqn.dqn import dqn_loss, epsilon_greedy


class TargetNetwork:
    def __init__(self, q_net, every):
        self.net = copy.deepcopy(q_net)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.every = every
        self.updates = 0

    def sync(self, q_net):
        self.net.load_state_dict(q_net.state_dict())

    def step(self, q_net):
        self.updates += 1
        if self.updates % self.every == 0:
            self.sync(q_net)


def train_target(env, q_net, target, optimizer, buffer, n_episodes, gamma, epsilon_fn, rng,
                 batch_size, learning_starts, seed=None, tracer=None):
    """train_replay's loop, with the target taken from target.net and target.step after each update.
    tracer: optional nnviz Tracer (viz.make_tracer), as in train_replay; it reads both networks and
    the buffer but never changes training."""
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
                                                      gamma, epsilon, batch, buffer, target=target)
                optimizer.zero_grad()
                loss = dqn_loss(q_net, *batch, gamma, target_net=target.net) # ← labels from the copy
                loss.backward()
                optimizer.step()
                target.step(q_net)  # ← count the update, maybe refresh
                if rec:
                    viz.after_update(rec, q_net, traced)
    
            obs = next_obs
            global_step += 1
    
        returns.append(ep_return)
    return returns
