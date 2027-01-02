"""Freezing part of a network and fitting only what's left: turn gradients off for a module, list the
parameters that still learn, and fit a TwoHeads' value head with whatever optimizer the caller hands
over. Contract in test_freeze.py's docstring.

    uv run pytest rl/policy_gradient/test_freeze.py -k freeze_
    uv run pytest rl/policy_gradient/test_freeze.py -k trainable
    uv run pytest rl/policy_gradient/test_freeze.py -k fit
"""

import torch

from rl.policy_gradient.actor_critic import Transitions, critic_loss, play_transitions

def freeze(module):
    """Turns off the gradient of every parameter in module, nested ones included, and returns the
    same module. No weight changes. backward() stops writing into these parameters, but nothing here
    tells an optimizer: that's what trainable() is for."""
    return module.requires_grad_(False)  # PyTorch's own: walks every submodule and returns the module

def trainable(module):
    """The parameters of module that still learn (requires_grad True), in module.parameters()
    order, as the same tensor objects in a list. Hand this to an optimizer and the frozen weights
    aren't the optimizer's business at all."""
    return [p for p in module.parameters() if p.requires_grad]

def fit_value_head(net, env, optimizer, iterations, batch_episodes, seed, gamma=0.99, steps=20,
                   set_to_none=True, on_iteration=None, on_batch=None):
    """Fits a TwoHeads' value head on batches played by its own policy. Each iteration plays
    batch_episodes episodes with net.logits, then takes `steps` steps on critic_loss, clearing
    gradients with zero_grad(set_to_none=set_to_none) before each one. It freezes nothing and builds
    no optimizer: which weights move is decided by the caller's freeze() calls and by what
    `optimizer` holds and remembers. Calls on_iteration(iteration, episodes), and on_batch(iteration,
    episodes) once the batch is played, before any step (nnviz's watcher in viz.py starts each record
    there). Returns each iteration's episode totals."""
    generator = torch.Generator().manual_seed(seed)  # one generator for every action draw
    history = []
    for iteration in range(iterations):
        # 1. play a batch with the policy as it is (if the body drifts, so does the player)
        episodes = []
        for k in range(batch_episodes):
            first = iteration == 0 and k == 0
            episodes.append(play_transitions(env, net.logits, generator, seed=seed if first else None))
        rows = Transitions(*[torch.cat(field) for field in zip(*episodes)])
        if on_batch is not None:
            on_batch(iteration, episodes)

        # 2. fit the value head: the critic's loss alone, the target recomputed every step
        for _ in range(steps):
            loss = critic_loss(net.values, rows, gamma)
            optimizer.zero_grad(set_to_none=set_to_none)  # None: Adam skips frozen weights; zeros: it doesn't
            loss.backward()
            optimizer.step()

        # 3. keep the scores and report
        history.append([float(e.rewards.sum()) for e in episodes])
        if on_iteration is not None:
            on_iteration(iteration, episodes)
    return history
