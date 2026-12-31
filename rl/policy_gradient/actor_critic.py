"""One-step actor-critic: grade every push with the critic's one-step TD error,
delta = r + gamma * V(s') - V(s), in place of the reward-to-go, and train the critic towards
r + gamma * V(s') alongside the actor. Contract in test_actor_critic.py's docstring.

    uv run pytest rl/policy_gradient/test_actor_critic.py -k play_transitions
    uv run pytest rl/policy_gradient/test_actor_critic.py -k td_targets
    uv run pytest rl/policy_gradient/test_actor_critic.py -k td_errors
    uv run pytest rl/policy_gradient/test_actor_critic.py -k critic_loss
    uv run pytest rl/policy_gradient/test_actor_critic.py -k train
"""

from typing import NamedTuple

import torch

from rl.policy_gradient.reinforce import pg_loss, sample_action

from rl.policy_gradient.gae import episode_ends, gae


class Transitions(NamedTuple):
    """Actor-critic data, one row per step."""
    obs: torch.Tensor         # (T, obs_dim) float32: the observation the action was chosen from
    actions: torch.Tensor     # (T,) int64: the action taken
    rewards: torch.Tensor     # (T,) float32: the reward the environment paid for that action
    next_obs: torch.Tensor    # (T, obs_dim) float32: the observation that step led to
    terminated: torch.Tensor  # (T,) bool: True only where the environment said the episode is over
                              # (pole fell, cart left the track); False on a step cut off by the time limit

def play_transitions(env, net, generator, seed=None):
    """Play one episode, drawing every action with sample_action, and return it as Transitions.
    Resets the environment once, with `seed` (None included), so the same seed and generator state
    replay the same episode. Each row pairs the observation an action was drawn from with that
    action, the reward the step paid for it, the observation that step led to, and whether the
    environment said the episode was over there. A step cut off by the time limit is not marked as
    terminated, and its next observation is kept so the critic can bootstrap from it."""
    obs_list, action_list, reward_list, next_obs_list, terminated_list = [], [], [], [], []
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action = sample_action(net, obs, generator)
        obs_list.append(torch.tensor(obs, dtype=torch.float32))
        action_list.append(action)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        reward_list.append(float(reward))
        next_obs_list.append(torch.tensor(next_obs, dtype=torch.float32))
        terminated_list.append(bool(terminated))
        done = terminated or truncated
        obs = next_obs
    return Transitions(
        obs=torch.stack(obs_list),
        actions=torch.tensor(action_list, dtype=torch.int64),
        rewards=torch.tensor(reward_list, dtype=torch.float32),
        next_obs=torch.stack(next_obs_list),
        terminated=torch.tensor(terminated_list, dtype=torch.bool),
    )

def td_targets(critic, rows, gamma):
    """One target per row, y = r + gamma * V(s'), with V(s') counted as 0 where the episode
    terminated: (N,) float32. Nothing is recorded for autograd, so y is a constant label."""
    with torch.no_grad():
        next_values = critic(rows.next_obs)[:, 0]  # (N, 1) -> (N,)
        # torch.where picks 0 on terminated rows without multiplying,
        # so a NaN in a final observation can't leak through
        next_values = torch.where(rows.terminated, torch.zeros_like(next_values), next_values)
        return rows.rewards + gamma * next_values

def td_errors(critic, rows, gamma):
    """One grade per push, delta = y - V(s) with y from td_targets: (N,) float32. Nothing is
    recorded for autograd, so the actor's loss can't reach the critic through it."""
    with torch.no_grad():
        values = critic(rows.obs)[:, 0]  # (N, 1) -> (N,)
        return td_targets(critic, rows, gamma) - values

def critic_loss(critic, rows, gamma):
    """Mean over rows of (V(s) - y)^2, with y from td_targets: a scalar. The gradient flows into
    V(s) only; y is a constant, even though the critic computed it."""
    targets = td_targets(critic, rows, gamma)  # (N,), no gradient
    values = critic(rows.obs)[:, 0]  # (N, 1) -> (N,), with gradient
    return torch.mean((values - targets) ** 2)

def train_actor_critic(env, actor, critic, actor_optimizer, critic_optimizer, iterations,
                       batch_episodes, seed, gamma=0.99, lam=0.0, critic_steps=1,
                       bootstrap_at_time_limit=True, on_iteration=None):
    """Actor-critic with GAE grades. Each iteration plays batch_episodes episodes with the actor,
    grades every push with gae over the td_errors from the critic as it is (lam = 0, the default,
    is the one-step TD error itself), makes one actor step on pg_loss with those grades as weights,
    then critic_steps critic steps on critic_loss. lam changes only the actor's grades: the critic
    still moves towards r + gamma * V(s'). With bootstrap_at_time_limit=False, the last row of every
    episode counts as terminated, so a cut-off episode is graded as if it failed there. Returns each
    iteration's episode totals."""
    generator = torch.Generator().manual_seed(seed)  # one generator for every action draw
    history = []
    for iteration in range(iterations):
        # 1. play a fresh batch with the actor as it is
        episodes = []
        for k in range(batch_episodes):
            first = iteration == 0 and k == 0
            episode = play_transitions(env, actor, generator, seed=seed if first else None)
            if not bootstrap_at_time_limit:
                terminated = episode.terminated.clone()
                terminated[-1] = True  # treat the last step as an ending, even if the clock cut it off
                episode = episode._replace(terminated=terminated)
            episodes.append(episode)
        rows = Transitions(*[torch.cat(field) for field in zip(*episodes)])  # all episodes, one row per step

        # 2. grade every push with the critic as it is, before it learns from this batch:
        #    its TD error plus the later ones in its episode, each shrunk by gamma * lam per step
        deltas = td_errors(critic, rows, gamma)
        grades = gae(deltas, episode_ends(episodes), gamma, lam)

        # 3. one actor step: make pushes with grade > 0 more likely, grade < 0 less likely
        loss = pg_loss(actor(rows.obs), rows.actions, grades)
        actor_optimizer.zero_grad()
        loss.backward()
        actor_optimizer.step()

        # 4. critic steps: move V(s) towards r + gamma * V(s'), targets recomputed every step
        for _ in range(critic_steps):
            value_loss = critic_loss(critic, rows, gamma)
            critic_optimizer.zero_grad()
            value_loss.backward()
            critic_optimizer.step()

        # 5. keep the scores, report, and let the batch go
        history.append([float(e.rewards.sum()) for e in episodes])
        if on_iteration is not None:
            on_iteration(iteration, episodes, grades)
    return history