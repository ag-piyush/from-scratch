"""REINFORCE: draw every action from a policy network's softmax, play a batch of episodes, weight
every step by its episode's return, and take one policy-gradient step on cross-entropy weighted that
way. Contract in test_reinforce.py's docstring.

    uv run pytest rl/policy_gradient/test_reinforce.py -k sample
    uv run pytest rl/policy_gradient/test_reinforce.py -k play_episode
    uv run pytest rl/policy_gradient/test_reinforce.py -k return_weights
    uv run pytest rl/policy_gradient/test_reinforce.py -k pg_loss
    uv run pytest rl/policy_gradient/test_reinforce.py -k train
"""

from typing import NamedTuple

import torch

import torch.nn.functional as F


class Episode(NamedTuple):
    """One episode of REINFORCE data, one row per step."""
    obs: torch.Tensor    # (T, obs_dim) float32 tensor: the observation the action was chosen from
    actions: torch.Tensor  # (T,) int64 tensor: the action taken
    rewards: torch.Tensor  # (T,) float32 tensor: the reward the environment paid for that action

def sample_action(net, obs, generator):
    """Draw one action for one observation, at random, with the softmax of the network's logits as
    the probabilities. Uses only `generator`, so the same generator state gives the same action.
    Returns a Python int. Nothing is recorded for autograd."""
    x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)  # (1, obs_dim)
    with torch.no_grad():
        logits = net(x)[0]  # (n_actions,)
        probs = torch.softmax(logits, dim=0)
        action = torch.multinomial(probs, 1, generator=generator).item()
    return action

def play_episode(env, net, generator, seed=None):
    """Play one episode, drawing every action with sample_action, and return it as an Episode. Resets
    the environment once, with `seed` (None included), so the same seed and generator state replay
    the same episode. Each row pairs the observation an action was drawn from with that action and
    the reward the step paid for it; the observation the episode ends on is never recorded."""
    obs_list, action_list, reward_list = [], [], []
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action = sample_action(net, obs, generator)
        # torch.tensor always copies. torch.as_tensor would share memory with a float32 numpy array,
        # so if the env reuses one array, every row would end up showing its last observation.
        obs_list.append(torch.tensor(obs, dtype=torch.float32))
        action_list.append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        reward_list.append(float(reward))
        done = terminated or truncated
    return Episode(
        obs=torch.stack(obs_list),
        actions=torch.tensor(action_list, dtype=torch.int64),
        rewards=torch.tensor(reward_list, dtype=torch.float32),
    )

def return_weights(episode):
    """One weight per step, all equal to the episode's total reward: (T,) float32. Every action in an
    episode is credited with the whole episode's return, so in CartPole each action of a 200-step
    episode weighs 200."""
    total = episode.rewards.sum()
    return total.expand_as(episode.rewards).clone()

def reward_to_go_weights(episode):
    """One weight per step, each equal to the sum of rewards from that step to the end of the episode:
    (T,) float32. Each action is credited with its own reward and everything after it, so in CartPole
    the first action of a 200-step episode weighs 200, the second 199, and so on down to the last
    action weighing 1."""
    return torch.flip(torch.cumsum(torch.flip(episode.rewards, dims=[0]), dim=0), dims=[0])

def pg_loss(logits, actions, weights):
    """The policy-gradient loss: minus the mean over rows of weight * log pi(action | obs). It's the
    cross-entropy against the action taken, with each row's loss multiplied by its weight before
    averaging; with every weight 1 it equals F.cross_entropy(logits, actions). The weights are
    detached, so they only scale each row's push and never get a gradient themselves."""
    per_row = F.cross_entropy(logits, actions, reduction="none")  # -log pi(a | s), one per row
    return (weights.detach() * per_row).mean()

def train_reinforce(env, net, optimizer, iterations, batch_episodes, seed,
                    weight_fn=return_weights, on_iteration=None, baseline=None):
    """REINFORCE. Each iteration plays batch_episodes episodes with the network as it is, makes one
    optimizer update on pg_loss over every step of them, weighted by weight_fn(episode), and then
    drops them: the next iteration plays fresh ones. All action draws come from one generator seeded
    with `seed`, and only the run's very first reset is seeded. If a baseline is given, it is called
    once per iteration, before the update, as baseline(obs, weights) on every row of the batch, and
    the values it returns are subtracted from the weights, so each step is pushed by how much better
    or worse it did than the baseline expected. Calls on_iteration(iteration, episodes, loss) after
    each update, if given. Returns, per iteration, the list of its episodes' total rewards as Python
    floats."""
    generator = torch.Generator().manual_seed(seed)  # one generator for the whole run
    history = []
    for iteration in range(iterations):
        # 1. Play a fresh batch with the current weights. The draws happen under no_grad inside
        #    sample_action, so nothing here is kept for autograd.
        episodes = []
        for k in range(batch_episodes):
            first_reset = iteration == 0 and k == 0
            episodes.append(play_episode(env, net, generator, seed=seed if first_reset else None))

        # 2. Every step of the batch as one set of rows.
        obs = torch.cat([e.obs for e in episodes])             # (N, obs_dim)
        actions = torch.cat([e.actions for e in episodes])     # (N,)
        weights = torch.cat([weight_fn(e) for e in episodes])  # (N,)

        # 3. Subtract the baseline from the weights, not from the loss: a number taken off the loss
        #    has zero gradient and changes nothing, while one taken off each weight changes how hard
        #    that row is pushed. The result gets its own name so `baseline` stays the function for
        #    the next iteration. A learned baseline may fit itself to this batch inside the call.
        if baseline is not None:
            values = baseline(obs, weights)                    # (N,)
            weights = weights - values

        # 4. One forward pass WITH autograd on the recorded observations. These are the same weights
        #    that played the batch, so these logits are the ones the actions were drawn from.
        loss = pg_loss(net(obs), actions, weights)

        # 5. One update, then the batch is thrown away (the next iteration starts a new list).
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        history.append([float(e.rewards.sum()) for e in episodes])
        if on_iteration is not None:
            on_iteration(iteration, episodes, loss.item())
    return history