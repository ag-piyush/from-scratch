"""Tests for freezing part of a network and fitting only what's left, on top of the one-network
actor-critic: turn gradients off for a module, list what still learns, and fit the value head with
whatever optimizer the caller hands over.

Covers rl/policy_gradient/freeze.py:
    freeze, trainable, fit_value_head

    uv run pytest rl/policy_gradient/test_freeze.py -k freeze_
    uv run pytest rl/policy_gradient/test_freeze.py -k trainable
    uv run pytest rl/policy_gradient/test_freeze.py -k fit

The contract
------------
    freeze(module) -> module
        Sets requires_grad to False on every parameter of module, however deeply nested, and returns
        the same module. It changes no weight and touches no parameter outside module. After it,
        backward() writes no gradient into those parameters; it says nothing to any optimizer.

    trainable(module) -> list
        The parameters of module that still have requires_grad True, in module.parameters() order,
        as the same tensor objects (not copies), in a list. Hand it to an optimizer and the frozen
        weights aren't the optimizer's business at all.

    fit_value_head(net, env, optimizer, iterations, batch_episodes, seed, gamma=0.99, steps=20,
                   set_to_none=True, on_iteration=None, on_batch=None) -> history
        net is a TwoHeads. Each iteration:
        1. plays batch_episodes episodes with play_transitions on net.logits, one generator seeded
           with `seed` for every draw, and only the run's very first reset seeded, then calls
           on_batch(iteration, episodes), if given, before any step (nnviz's watcher starts there);
        2. takes `steps` optimizer steps on critic_loss(net.values, rows, gamma), each one
           optimizer.zero_grad(set_to_none=set_to_none), backward(), optimizer.step();
        3. calls on_iteration(iteration, episodes), if given.
        Returns, per iteration, the list of its episodes' total rewards as Python floats.
        It freezes nothing and builds no optimizer: which weights move is decided by the caller's
        freeze() calls and by what the optimizer it was given holds and remembers.
"""

import copy
import inspect
import math

import gymnasium as gym
import numpy as np
import pytest
import torch

import rl.policy_gradient.actor_critic as ac
import rl.policy_gradient.freeze as fz
import rl.policy_gradient.shared as sh


# ---------------------------------------------------------------- helpers

class ScriptedEnv:
    """Episode k lasts lengths[k] steps and then terminates. The observation is written into ONE
    array that is overwritten in place; the reward for the step taken at step t is 0.5 + t. Every
    seed passed to reset is kept in `seeds`."""

    def __init__(self, lengths):
        self.lengths = lengths
        self.buf = np.zeros(4, dtype=np.float32)
        self.ep, self.t, self.over = -1, 0, True
        self.seeds = []

    def _write(self):
        self.buf[:] = [0.1 * self.ep, 0.1 * self.t, self.ep + 0.1 * self.t, 0.025]

    def reset(self, seed=None, options=None):
        self.seeds.append(seed)
        self.ep, self.t, self.over = self.ep + 1, 0, False
        if self.ep >= len(self.lengths):
            raise RuntimeError("reset() called for more episodes than were scripted")
        self._write()
        return self.buf, {}

    def step(self, action):
        if self.over:
            raise RuntimeError("step() called after the episode ended")
        reward = 0.5 + self.t
        self.t += 1
        end = self.t == self.lengths[self.ep]
        self.over = end
        self._write()
        return self.buf, reward, end, False, {}


LENGTHS = [2, 3, 1, 2, 3, 2]


def net_(seed=0, hidden=8):
    torch.manual_seed(seed)
    return sh.TwoHeads(4, 2, hidden=hidden)


def flat(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()]).clone()


def cat(episodes):
    return ac.Transitions(*[torch.cat(field) for field in zip(*episodes)])


def ref_critic_loss(net, r, gamma):
    """mean((V(s) - y)^2) with y = r + gamma * V(s'), V(s') = 0 where terminated, worked out by hand."""
    with torch.no_grad():
        nxt = net.value_head(net.body(r.next_obs))[:, 0] * (1.0 - r.terminated.float())
        y = r.rewards + gamma * nxt
    return torch.mean((net.value_head(net.body(r.obs))[:, 0] - y) ** 2)


def sgd_step(net, loss, lr):
    params = [p for p in net.parameters() if p.requires_grad]
    g = torch.autograd.grad(loss, params, allow_unused=True)
    with torch.no_grad():
        for p, gi in zip(params, g):
            if gi is not None:  # the policy head plays no part in the critic's loss
                p -= lr * gi


def fit(net, optimizer, iterations=2, batch=3, steps=3, **kwargs):
    """fit_value_head on the scripted env; keeps every iteration's episodes and a copy of the net after it."""
    snapshots, seen = [copy.deepcopy(net)], []

    def on_iteration(i, episodes):
        seen.append((i, episodes))
        snapshots.append(copy.deepcopy(net))

    env = ScriptedEnv(LENGTHS)
    history = fz.fit_value_head(net, env, optimizer, iterations, batch, seed=7, gamma=0.9, steps=steps,
                                on_iteration=on_iteration, **kwargs)
    return history, seen, snapshots, env


def trained_with_adam(seed=3, updates=30):
    """A TwoHeads after a few Adam steps on both heads, so the optimizer remembers every weight, with
    the last step's gradients still on the parameters (as after any training loop)."""
    net = net_(seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    torch.manual_seed(seed)
    obs, want_logits, want_v = torch.randn(32, 4), torch.randn(32, 2), torch.randn(32) * 5
    for _ in range(updates):
        logits, v = net(obs)
        loss = ((logits - want_logits) ** 2).mean() + ((v[:, 0] - want_v) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, opt


class RecordingSGD(torch.optim.SGD):
    """SGD that writes down every zero_grad call and every step, in order."""

    def __init__(self, params, lr):
        super().__init__(params, lr=lr)
        self.calls = []

    def zero_grad(self, set_to_none=True):
        self.calls.append(("zero_grad", set_to_none))
        super().zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        self.calls.append(("step", None))
        return super().step(closure)


# ---------------------------------------------------------------- freeze

def test_freeze_turns_off_every_gradient_in_the_module_and_returns_it():
    net = net_(0)
    out = fz.freeze(net.body)
    assert out is net.body
    assert all(not p.requires_grad for p in net.body.parameters())
    assert all(p.requires_grad for p in net.policy_head.parameters())
    assert all(p.requires_grad for p in net.value_head.parameters())


def test_freeze_reaches_nested_modules():
    net = net_(1)
    fz.freeze(net)
    assert all(not p.requires_grad for p in net.parameters())


def test_freeze_changes_no_weight():
    net = net_(2)
    before = flat(net)
    fz.freeze(net.body)
    assert torch.equal(flat(net), before)


def test_freeze_stops_backward_writing_gradients():
    net = net_(3)
    fz.freeze(net.body)
    logits, values = net(torch.randn(5, 4))
    (logits.sum() + values.sum()).backward()
    assert all(p.grad is None for p in net.body.parameters())
    assert all(p.grad is not None for p in net.policy_head.parameters())
    assert all(p.grad is not None for p in net.value_head.parameters())


# ---------------------------------------------------------------- trainable

def test_trainable_is_every_parameter_of_a_fresh_network():
    net = net_(4)
    got = fz.trainable(net)
    assert isinstance(got, list)
    assert len(got) == len(list(net.parameters()))
    assert all(a is b for a, b in zip(got, net.parameters()))


def test_trainable_lists_only_what_still_learns():
    net = net_(5)
    fz.freeze(net.body)
    fz.freeze(net.policy_head)
    got = fz.trainable(net)
    assert len(got) == 2
    assert got[0] is net.value_head.weight and got[1] is net.value_head.bias


def test_trainable_of_a_frozen_module_is_empty():
    net = net_(6)
    fz.freeze(net)
    assert fz.trainable(net) == []


# ---------------------------------------------------------------- fit_value_head

def test_fit_defaults():
    defaults = {k: v.default for k, v in inspect.signature(fz.fit_value_head).parameters.items()
                if v.default is not inspect.Parameter.empty}
    assert defaults == {"gamma": 0.99, "steps": 20, "set_to_none": True, "on_iteration": None, "on_batch": None}


def test_fit_on_batch_gets_the_batch_before_any_step():
    net = net_(8)
    calls = []
    _, seen, snapshots, _ = fit(net, torch.optim.SGD(net.parameters(), lr=0.5), steps=2,
                                on_batch=lambda i, e: calls.append((i, e, flat(net).clone())))
    assert [c[0] for c in calls] == [0, 1]
    for (i, episodes, weights), (j, seen_episodes) in zip(calls, seen):
        assert i == j and episodes is seen_episodes          # the very batch on_iteration gets
        assert torch.equal(weights, flat(snapshots[i]))      # no step taken yet in this iteration


def test_fit_returns_the_episode_totals_and_seeds_once():
    net = net_(7)
    fz.freeze(net.body)
    fz.freeze(net.policy_head)
    history, seen, _, env = fit(net, torch.optim.SGD(fz.trainable(net), lr=0.05))
    assert history == [[2.0, 4.5, 0.5], [2.0, 4.5, 2.0]]  # lengths 2, 3, 1 then 2, 3, 2; rewards 0.5 + t
    assert env.seeds == [7, None, None, None, None, None]
    assert [i for i, _ in seen] == [0, 1] and all(len(e) == 3 for _, e in seen)


def test_fit_plays_with_the_policy_head_and_one_generator():
    # nothing frozen and a large step, so the critic's loss reshapes the body and the policy with it:
    # each iteration has to play with the network as the previous one left it
    net = net_(11)
    _, seen, snapshots, _ = fit(net, torch.optim.SGD(net.parameters(), lr=0.5), steps=5)
    env, gen = ScriptedEnv(LENGTHS), torch.Generator().manual_seed(7)
    stale_env, stale_gen = ScriptedEnv(LENGTHS), torch.Generator().manual_seed(7)
    differs = False
    for i in range(2):
        for k in range(3):
            first = 7 if i == 0 and k == 0 else None
            expected = ac.play_transitions(env, snapshots[i].logits, gen, seed=first)
            stale = ac.play_transitions(stale_env, snapshots[0].logits, stale_gen, seed=first)
            got = seen[i][1][k]
            assert torch.equal(got.actions, expected.actions) and torch.equal(got.obs, expected.obs)
            differs |= not torch.equal(stale.actions, expected.actions)
    assert differs  # the start network would have played differently, so this test can tell the two apart


def test_fit_steps_on_the_critic_loss_alone():
    # body and policy head frozen, SGD over what's left: each iteration is `steps` plain gradient steps
    # on the critic's loss, the target recomputed each time; the frozen parts don't move
    net = net_(9)
    fz.freeze(net.body)
    fz.freeze(net.policy_head)
    _, seen, snapshots, _ = fit(net, torch.optim.SGD(fz.trainable(net), lr=0.05), steps=3)
    for i, episodes in seen:
        manual = copy.deepcopy(snapshots[i])
        for _ in range(3):
            sgd_step(manual, ref_critic_loss(manual, cat(episodes), 0.9), 0.05)
        assert torch.allclose(flat(snapshots[i + 1]), flat(manual), atol=1e-6)
        assert torch.equal(flat(snapshots[i + 1].body), flat(snapshots[0].body))
        assert torch.equal(flat(snapshots[i + 1].policy_head), flat(snapshots[0].policy_head))


def test_fit_uses_the_optimizer_it_is_given():
    # nothing frozen and SGD over every weight: the critic's loss moves the body too, and fit_value_head
    # neither freezes anything nor swaps the optimizer
    net = net_(10)
    _, seen, snapshots, _ = fit(net, torch.optim.SGD(net.parameters(), lr=0.05), steps=2)
    for i, episodes in seen:
        manual = copy.deepcopy(snapshots[i])
        for _ in range(2):
            sgd_step(manual, ref_critic_loss(manual, cat(episodes), 0.9), 0.05)
        assert torch.allclose(flat(snapshots[i + 1]), flat(manual), atol=1e-6)
    assert not torch.equal(flat(snapshots[-1].body), flat(snapshots[0].body))


@pytest.mark.parametrize("set_to_none", [True, False])
def test_fit_clears_gradients_before_every_step_as_asked(set_to_none):
    net = net_(11)
    opt = RecordingSGD(net.parameters(), lr=0.01)
    fit(net, opt, iterations=2, steps=3, set_to_none=set_to_none)
    assert opt.calls == [("zero_grad", set_to_none), ("step", None)] * 6


def test_fit_with_no_steps_changes_nothing():
    net = net_(12)
    before = flat(net)
    history, seen, _, _ = fit(net, torch.optim.SGD(net.parameters(), lr=0.05), steps=0)
    assert torch.equal(flat(net), before) and len(history) == 2 and len(seen) == 2


def test_fit_zeroed_gradients_let_a_reused_adam_move_frozen_weights():
    # the same training optimizer, carried on after freezing: with gradients left as zeros, Adam's
    # memory keeps moving the "frozen" body and policy head; with gradients set to None it can't
    net, opt = trained_with_adam()
    fz.freeze(net.body)
    fz.freeze(net.policy_head)
    body, head = flat(net.body), flat(net.policy_head)
    fit(net, opt, iterations=1, steps=5, set_to_none=False)
    assert not torch.equal(flat(net.body), body)
    assert not torch.equal(flat(net.policy_head), head)

    net, opt = trained_with_adam()
    fz.freeze(net.body)
    fz.freeze(net.policy_head)
    body, head = flat(net.body), flat(net.policy_head)
    fit(net, opt, iterations=1, steps=5, set_to_none=True)
    assert torch.equal(flat(net.body), body) and torch.equal(flat(net.policy_head), head)


def test_fit_a_new_optimizer_on_the_value_head_never_moves_the_frozen_ones():
    # the fix: whatever zero_grad leaves behind, an optimizer that holds only the value head can't
    # touch anything else
    net, _ = trained_with_adam()
    fz.freeze(net.body)
    fz.freeze(net.policy_head)
    body, head, value = flat(net.body), flat(net.policy_head), flat(net.value_head)
    fit(net, torch.optim.Adam(fz.trainable(net), lr=1e-2), iterations=1, steps=5, set_to_none=False)
    assert torch.equal(flat(net.body), body) and torch.equal(flat(net.policy_head), head)
    assert not torch.equal(flat(net.value_head), value)


def test_fit_on_cartpole_repeats_exactly():
    def go():
        torch.manual_seed(0)
        net = sh.TwoHeads(4, 2)
        fz.freeze(net.body)
        fz.freeze(net.policy_head)
        env = gym.make("CartPole-v1")
        h = fz.fit_value_head(net, env, torch.optim.Adam(fz.trainable(net), lr=1e-2), 2, 2, seed=3, steps=2)
        env.close()
        return h, flat(net)

    (h1, w1), (h2, w2) = go(), go()
    assert h1 == h2 and torch.equal(w1, w2)
    assert len(h1) == 2 and all(len(b) == 2 and all(math.isfinite(x) for x in b) for b in h1)
