"""Baselines for REINFORCE: a number subtracted from every step's weight that doesn't depend on the
action taken there, so the update points the same way on average but varies less from batch to
batch. Also measures that variation. Contract in test_baselines.py's docstring.

    uv run pytest rl/policy_gradient/test_baselines.py -k batch_mean
    uv run pytest rl/policy_gradient/test_baselines.py -k value_baseline
    uv run pytest rl/policy_gradient/test_baselines.py -k spread
"""

import torch

import torch.nn.functional as F

from rl.policy_gradient.reinforce import pg_loss


def batch_mean(obs, targets):
    """One baseline per step, the mean of all the targets in the batch: (N,) float32. Every action in
    the batch is weighted by its target minus this baseline. The mean is computed over all steps in
    the batch, not just those from the same episode."""
    return torch.full_like(targets, targets.mean())

class ValueBaseline:
    """A learned baseline, b(s) = V(s): a network that predicts the reward-to-go from the state.
    `net` maps (N, obs_dim) observations to (N, 1) values; `optimizer` updates net's parameters;
    `fit_steps` is how many optimizer steps each fit takes."""

    def __init__(self, net, optimizer, fit_steps):
        self.net = net
        self.optimizer = optimizer
        self.fit_steps = fit_steps

    def predict(self, obs):
        """The net's value for every row, (N,) float32, with nothing recorded for autograd. Changes
        nothing."""
        with torch.no_grad():
            return self.net(obs)[:, 0]  # (N, 1) -> (N,)

    def fit(self, obs, targets):
        """Takes exactly fit_steps optimizer steps on the whole batch, each on the mean squared error
        between V(obs) and targets. The targets are constants: no gradient flows into them."""
        targets = targets.detach()
        for _ in range(self.fit_steps):
            # [:, 0] matters: (N, 1) minus (N,) would broadcast to (N, N) and fit the wrong thing.
            loss = F.mse_loss(self.net(obs)[:, 0], targets)
            self.optimizer.zero_grad()  # before backward, so nothing left over leaks into the step
            loss.backward()
            self.optimizer.step()

    def __call__(self, obs, targets):
        """What train_reinforce calls: predict the batch with V as it is, then fit V to the batch, and
        return the values from BEFORE fitting. Fitting first would let V see this batch's
        reward-to-go, which depends on the actions taken, and a baseline that depends on the actions
        is no longer guaranteed to leave the gradient's average unchanged."""
        values = self.predict(obs)
        self.fit(obs, targets)
        return values

def gradient_spread(net, batches, weight_fn, baseline=None):
    """How much the policy gradient varies from batch to batch. For every batch (a list of Episodes),
    builds its rows the way train_reinforce does (weight_fn per episode, minus baseline(obs, weights)
    if a baseline is given) and takes the gradient of pg_loss with respect to all of net's
    parameters, flattened into one (P,) vector in net.parameters() order. Returns (mean, spread): the
    mean of those vectors, (P,), and the mean over batches of each vector's squared distance from
    that mean, as a Python float. Leaves net's parameters and their .grad as they were."""
    if len(batches) == 0:
        raise ValueError("gradient_spread needs at least one batch")
    params = list(net.parameters())
    grads = []
    for episodes in batches:
        obs = torch.cat([e.obs for e in episodes])             # (N, obs_dim)
        actions = torch.cat([e.actions for e in episodes])     # (N,)
        weights = torch.cat([weight_fn(e) for e in episodes])  # (N,)
        if baseline is not None:
            weights = weights - baseline(obs, weights)         # once per batch, as in training
        loss = pg_loss(net(obs), actions, weights)
        # autograd.grad returns the gradients instead of adding them into .grad, so the network is
        # left exactly as it was, and each batch's gradient is its own.
        g = torch.autograd.grad(loss, params)
        grads.append(torch.cat([x.reshape(-1) for x in g]))    # (P,)
    G = torch.stack(grads)                                     # (batches, P)
    mean = G.mean(dim=0)                                       # (P,)
    spread = ((G - mean) ** 2).sum(dim=1).mean()               # squared distance per batch, averaged
    return mean, float(spread)