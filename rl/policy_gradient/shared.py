"""Actor-critic with one network: a shared body under a policy head and a value head, trained on one
loss with two terms and a single backward(), plus a measure of how far each batch moves the policy.
Contract in test_shared.py's docstring.

    uv run pytest rl/policy_gradient/test_shared.py -k two_heads
    uv run pytest rl/policy_gradient/test_shared.py -k combined_loss
    uv run pytest rl/policy_gradient/test_shared.py -k mean_kl
    uv run pytest rl/policy_gradient/test_shared.py -k train
"""
from torch import nn
import torch
import torch.nn.functional as F

from rl.policy_gradient.actor_critic import Transitions, critic_loss, play_transitions, td_errors, td_targets
from rl.policy_gradient.reinforce import pg_loss
from rl.policy_gradient.gae import episode_ends, gae

class TwoHeads(nn.Module):
    """One network for actor and critic: a shared body with a policy head and a value head on top.

    body         the same layers as QNet's, without its last one
    policy_head  body features -> one logit per action
    value_head   body features -> V(s)
    """

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs):
        """obs (N, obs_dim) -> (logits (N, n_actions), values (N, 1)), with the body run once for both."""
        features = self.body(obs)
        return self.policy_head(features), self.value_head(features)

    def logits(self, obs):
        """(N, n_actions): the policy head on the body. Pass net.logits wherever a policy network went."""
        return self.policy_head(self.body(obs))

    def values(self, obs):
        """(N, 1): the value head on the body. Pass net.values wherever a critic went."""
        return self.value_head(self.body(obs))

def combined_loss(net, rows, grades, gamma, value_coef):
    """One loss for the whole network: pg_loss with the grades as weights, plus value_coef times the
    mean of (V(s) - y)^2, with y = r + gamma * V(s') (V(s') = 0 where the episode terminated).
    y is a constant and the grades get no gradient, so one backward() sends the actor's term into the
    policy head, value_coef times the critic's term into the value head, and both into the body."""
    targets = td_targets(net.values, rows, gamma)   # (N,), worked out under no_grad: a constant label
    logits, values = net(rows.obs)                  # one pass through the body for both heads
    actor = pg_loss(logits, rows.actions, grades)   # pg_loss detaches the grades itself
    critic = torch.mean((values[:, 0] - targets) ** 2)  # (N, 1) -> (N,) first, so nothing broadcasts to (N, N)
    return actor + value_coef * critic

def mean_kl(old_logits, new_logits):
    """The mean over rows of KL(pi_old || pi_new) = sum over actions of
    pi_old(a) * (log pi_old(a) - log pi_new(a)), each pi the softmax of its row of logits.
    0 when the two policies are the same; never negative."""
    old_logp = F.log_softmax(old_logits, dim=-1)  # (N, A)
    new_logp = F.log_softmax(new_logits, dim=-1)  # (N, A)
    per_row = (old_logp.exp() * (old_logp - new_logp)).sum(dim=-1)  # (N,): one KL per observation
    return per_row.mean()

def train_shared(env, net, optimizer, iterations, batch_episodes, seed, gamma=0.99, lam=0.95,
                 value_coef=0.5, steps=1, critic_steps=0, bootstrap_at_time_limit=True, on_iteration=None,
                 on_batch=None):
    """Actor-critic with one network (a TwoHeads) and one optimizer over all of it. Each iteration plays
    batch_episodes episodes with net.logits and grades every push once, with GAE over the TD errors
    from net.values as it is. Then it takes `steps` steps on combined_loss with those fixed grades, and
    `critic_steps` steps on value_coef * critic_loss alone. Calls on_iteration(iteration, episodes,
    grades, kl_combined, kl_critic), where the two KLs say how far the policy moved across the combined
    steps and across the critic-only steps, on the batch's own observations. on_batch(iteration,
    episodes, grades) is called once the batch is graded, before any step (nnviz's watcher in viz.py
    starts each record there). Returns each iteration's episode totals."""
    generator = torch.Generator().manual_seed(seed)  # one generator for every action draw
    history = []
    for iteration in range(iterations):
        # 1. play a fresh batch with the policy head as it is
        episodes = []
        for k in range(batch_episodes):
            first = iteration == 0 and k == 0
            episode = play_transitions(env, net.logits, generator, seed=seed if first else None)
            if not bootstrap_at_time_limit:
                terminated = episode.terminated.clone()
                terminated[-1] = True  # treat the last step as an ending, even if the clock cut it off
                episode = episode._replace(terminated=terminated)
            episodes.append(episode)
        rows = Transitions(*[torch.cat(field) for field in zip(*episodes)])  # all episodes, one row per step

        # 2. grade every push once, with the value head as it is before any step; the grades stay
        #    fixed for the whole iteration, however many steps follow
        deltas = td_errors(net.values, rows, gamma)
        grades = gae(deltas, episode_ends(episodes), gamma, lam)
        with torch.no_grad():
            played = net.logits(rows.obs)  # the policy that played this batch
        if on_batch is not None:
            on_batch(iteration, episodes, grades)

        # 3. steps on the combined loss: the actor's term and the critic's, one backward() each
        for _ in range(steps):
            loss = combined_loss(net, rows, grades, gamma, value_coef)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            after_combined = net.logits(rows.obs)

        # 4. steps on the critic's term alone: the policy head gets no gradient, but the body it
        #    reads does, so the policy can still move
        for _ in range(critic_steps):
            loss = value_coef * critic_loss(net.values, rows, gamma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            after_critic = net.logits(rows.obs)
            kl_combined = float(mean_kl(played, after_combined))
            kl_critic = float(mean_kl(after_combined, after_critic))

        # 5. keep the scores, report, and let the batch go
        history.append([float(e.rewards.sum()) for e in episodes])
        if on_iteration is not None:
            on_iteration(iteration, episodes, grades, kl_combined, kl_critic)
    return history