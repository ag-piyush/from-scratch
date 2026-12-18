"""Naive online DQN training: one env step, one gradient step on that one transition.
Contract in test_train_online.py's docstring.

    uv run pytest rl/dqn/test_train_online.py -k epsilon
    uv run pytest rl/dqn/test_train_online.py
"""

import torch

from rl.dqn import viz
from rl.dqn.dqn import dqn_loss, epsilon_greedy


def linear_epsilon(step, start, end, decay_steps):
    """start at step 0, linearly down to end at decay_steps, then flat."""
    if step >= decay_steps:
        return end
    return start + (end - start) * step / decay_steps


def train_online(env, q_net, optimizer, n_episodes, gamma, epsilon_fn, rng, seed=None, tracer=None):
    """Run n_episodes, one update per env step on a batch of 1. Returns each episode's return.
    tracer: optional nnviz Tracer (viz.make_tracer) that records one step in every few for the viewer;
    it reads the network but never changes training."""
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

            rec = tracer.begin(**{"return so far": ep_return}) if tracer else None
            if rec:
                traced = viz.before_update(rec, q_net, obs, action, reward, next_obs, terminated, gamma, epsilon)

            optimizer.zero_grad()
            loss = dqn_loss(q_net,
                            torch.tensor(obs).unsqueeze(0),
                            torch.tensor([action]),
                            torch.tensor([reward], dtype=torch.float32),
                            torch.tensor(next_obs).unsqueeze(0),
                            torch.tensor([terminated]),
                            gamma)
            loss.backward()
            optimizer.step()
            if rec:
                viz.after_update(rec, q_net, traced)

            obs = next_obs
            global_step += 1

        returns.append(ep_return)

    return returns
