"""The Q-network: state in, one Q-value per action out. Contract in test_dqn_core.py.

    uv run pytest rl/dqn/test_dqn_core.py -k qnet
"""

from torch import nn


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, obs):
        """obs (B, obs_dim) -> Q-values (B, n_actions)."""
        return self.net(obs)
