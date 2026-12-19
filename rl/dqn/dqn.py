"""DQN's core: the tabular Q-learning update turned into regression toward a frozen TD target.
Contract in test_dqn_core.py's docstring.

Check one group at a time:
    uv run pytest rl/dqn/test_dqn_core.py -k q_taken
    uv run pytest rl/dqn/test_dqn_core.py -k td_target
    uv run pytest rl/dqn/test_dqn_core.py -k "loss or sgd or semi"
    uv run pytest rl/dqn/test_dqn_core.py -k epsilon
"""

import torch



def q_taken(q_net, obs, actions):
    """Q(s, a) for the action taken in each row: (B,)."""
    q_values = q_net(obs)
    return q_values[torch.arange(q_values.size(0)), actions]


def td_target(q_net, rewards, next_obs, terminated, gamma):
    """y = r + gamma * max_a' Q(s', a'), or r where terminated. (B,), no gradient."""
    with torch.no_grad():
        next_q_values = q_net(next_obs)
        max_next_q = torch.max(next_q_values, dim=1).values
        y = rewards + gamma * max_next_q * (1 - terminated.float())
    return y


def dqn_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma, target_net=None):
    """0.5 * mean (y - Q(s, a))^2, a scalar tensor."""
    y =  td_target(q_net, rewards, next_obs, terminated, gamma) if not target_net else td_target(target_net, rewards, next_obs, terminated, gamma)
    q_taken_values = q_taken(q_net, obs, actions)
    return 0.5 * torch.mean((y - q_taken_values) ** 2)


def epsilon_greedy(q_net, obs, epsilon, rng):
    """One action (a python int) for ONE state obs (obs_dim,): random with prob epsilon, else greedy."""
    with torch.no_grad():
        q_values = q_net(obs.unsqueeze(0))[0]      # (n_actions,)
    if rng.random() < epsilon:
        return int(rng.integers(len(q_values)))
    return int(q_values.argmax().item())
