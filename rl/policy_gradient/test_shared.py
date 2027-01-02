"""Tests for actor-critic with one network: a shared body feeding a policy head and a value head,
trained on one loss with two terms and a single backward(), and for measuring how far each batch
moves the policy.

Covers rl/policy_gradient/shared.py:
    TwoHeads, combined_loss, mean_kl, train_shared

    uv run pytest rl/policy_gradient/test_shared.py -k two_heads
    uv run pytest rl/policy_gradient/test_shared.py -k combined_loss
    uv run pytest rl/policy_gradient/test_shared.py -k mean_kl
    uv run pytest rl/policy_gradient/test_shared.py -k train

The contract
------------
    TwoHeads(obs_dim, n_actions, hidden=64)          an nn.Module with three parts
        body         nn.Sequential(Linear(obs_dim, hidden), ReLU, Linear(hidden, hidden), ReLU):
                     the same layers as QNet's, without its last one
        policy_head  nn.Linear(hidden, n_actions)
        value_head   nn.Linear(hidden, 1)
        and nothing else with parameters. Three ways to call it, all on obs of shape (N, obs_dim):
        forward(obs) -> (logits (N, n_actions), values (N, 1)), the body run once for both
        logits(obs)  -> (N, n_actions)    the policy head on the body
        values(obs)  -> (N, 1)            the value head on the body
        net.logits and net.values drop in wherever a policy network or a critic went before:
        sample_action, play_transitions, td_targets, td_errors, critic_loss, greedy_returns.

    combined_loss(net, rows, grades, gamma, value_coef) -> scalar tensor
        pg_loss(logits, rows.actions, grades) + value_coef * mean over rows of (V(s) - y)^2,
        with logits and V(s) from the net on rows.obs, and y = r + gamma * V(s') from the same net,
        V(s') counted as 0 where rows.terminated (as td_targets does). y is a constant label and the
        grades get no gradient, so one backward() sends the first term's gradient into the policy
        head, value_coef times the second term's into the value head, and the sum of both into the
        body.

    mean_kl(old_logits, new_logits) -> scalar tensor
        The mean over rows of KL(pi_old || pi_new) = sum over actions of
        pi_old(a) * (log pi_old(a) - log pi_new(a)), with each pi the softmax of its row of logits.
        0 when the two policies are the same; never negative.

    train_shared(env, net, optimizer, iterations, batch_episodes, seed, gamma=0.99, lam=0.95,
                 value_coef=0.5, steps=1, critic_steps=0, bootstrap_at_time_limit=True,
                 on_iteration=None, on_batch=None) -> history
        net is a TwoHeads and optimizer holds all of its parameters. Each iteration:
        1. plays batch_episodes episodes with play_transitions on net.logits, one generator seeded
           with `seed` for every draw, and only the run's very first reset seeded (as in
           train_actor_critic). With bootstrap_at_time_limit=False, the last row of every episode
           counts as terminated.
        2. grades every push once, before any step: gae(td_errors(net.values, rows, gamma),
           episode_ends(episodes), gamma, lam). The grades stay fixed for the whole iteration.
           Then calls on_batch(iteration, episodes, grades), if given, before any step (nnviz's
           watcher starts its record there).
        3. takes `steps` optimizer steps on combined_loss(net, rows, grades, gamma, value_coef),
           the critic's target recomputed from the net at every step.
        4. takes `critic_steps` optimizer steps on value_coef * critic_loss(net.values, rows, gamma):
           the combined loss with the actor's term left out.
        5. calls on_iteration(iteration, episodes, grades, kl_combined, kl_critic), if given, where
           kl_combined = mean_kl(logits before step 3, logits after step 3) and
           kl_critic = mean_kl(logits after step 3, logits after step 4), both on the batch's own
           observations, as Python floats.
        Returns, per iteration, the list of its episodes' total rewards as Python floats.
        steps=1, critic_steps=0 is one combined step per batch; steps=0 is allowed.
"""

import copy
import inspect
import math

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import rl.policy_gradient.actor_critic as ac
import rl.policy_gradient.gae as ge
import rl.policy_gradient.reinforce as pg
import rl.policy_gradient.shared as sh


# ---------------------------------------------------------------- helpers

class ScriptedEnv:
    """Episode k lasts lengths[k] steps and ends the way ends[k] says ("terminated" or "truncated").

    The observation is [episode, step, 10 * episode + step, 0.25] scaled by 0.1, written into ONE
    array that is overwritten in place on every reset and step. The reward for the step taken at
    step t is 0.5 + t. Every seed passed to reset is kept in `seeds`.
    """

    def __init__(self, lengths, ends=None):
        self.lengths = lengths
        self.ends = ends or ["terminated"] * len(lengths)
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
        return self.buf, reward, end and self.ends[self.ep] == "terminated", end and self.ends[self.ep] == "truncated", {}


LENGTHS = [2, 3, 1, 2, 3, 2]
ENDS = ["terminated", "truncated", "terminated", "truncated", "terminated", "terminated"]


def scripted():
    return ScriptedEnv(LENGTHS, ENDS)


def small_net(seed=0, hidden=8):
    torch.manual_seed(seed)
    return sh.TwoHeads(4, 2, hidden=hidden)


def cat(episodes):
    return ac.Transitions(*[torch.cat(field) for field in zip(*episodes)])


def ref_ends(episodes):
    return torch.cat([torch.arange(len(e.actions)) == len(e.actions) - 1 for e in episodes])


def ref_targets(net, r, gamma):
    """y = r + gamma * V(s'), V(s') = 0 where terminated, worked out with the heads called by hand."""
    with torch.no_grad():
        nxt = net.value_head(net.body(r.next_obs))[:, 0] * (1.0 - r.terminated.float())
        return r.rewards + gamma * nxt


def ref_grades(net, episodes, gamma, lam):
    """The GAE sum written out term by term, from TD errors worked out by hand."""
    r = cat(episodes)
    with torch.no_grad():
        d = (ref_targets(net, r, gamma) - net.value_head(net.body(r.obs))[:, 0]).tolist()
    e = ref_ends(episodes).tolist()
    out = []
    for t in range(len(d)):
        total, k = 0.0, 0
        while True:
            total += (gamma * lam) ** k * d[t + k]
            if e[t + k]:
                break
            k += 1
        out.append(total)
    return torch.tensor(out)


def ref_policy_logits(net, obs):
    return net.policy_head(net.body(obs))


def ref_combined(net, r, grades, gamma, c):
    y = ref_targets(net, r, gamma)
    h = net.body(r.obs)
    return pg.pg_loss(net.policy_head(h), r.actions, grades) + c * torch.mean((net.value_head(h)[:, 0] - y) ** 2)


def ref_value_only(net, r, gamma, c):
    y = ref_targets(net, r, gamma)
    return c * torch.mean((net.value_head(net.body(r.obs))[:, 0] - y) ** 2)


def ref_kl(old, new):
    old, new = old.double(), new.double()  # double precision: a KL near 0 is a small difference of logs
    p = torch.softmax(old, dim=-1)
    return float((p * (torch.log(p) - torch.log_softmax(new, dim=-1))).sum(-1).mean())


def sgd_step(net, loss, lr):
    """One plain gradient-descent step on net, in place."""
    g = torch.autograd.grad(loss, list(net.parameters()), allow_unused=True)
    with torch.no_grad():
        for p, gi in zip(net.parameters(), g):
            if gi is not None:
                p -= lr * gi


def flat(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def grads_of(net, loss):
    g = torch.autograd.grad(loss, list(net.parameters()), allow_unused=True)
    return [torch.zeros_like(p) if gi is None else gi for p, gi in zip(net.parameters(), g)]


def split(net, grads):
    """A list of gradients in net.parameters() order, cut into (body, policy head, value head)."""
    names = [n for n, _ in net.named_parameters()]
    parts = {"body": [], "policy_head": [], "value_head": []}
    for n, g in zip(names, grads):
        parts[n.split(".")[0]].append(g.reshape(-1))
    return tuple(torch.cat(parts[k]) for k in ("body", "policy_head", "value_head"))


def hand_rows():
    """Three rows of one episode that ends in a fall: rewards 1 each, observations >= 0."""
    obs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    nxt = torch.tensor([[0.0, 1.0], [1.0, 1.0], [5.0, 5.0]])  # the state after the fall is never read
    return ac.Transitions(obs=obs, actions=torch.tensor([0, 1, 0]), rewards=torch.ones(3), next_obs=nxt,
                          terminated=torch.tensor([False, False, True]))


def hand_net(value_bias=0.0):
    """A TwoHeads(2, 2, hidden=2) with every weight 0: logits (0, 0), V(s) = value_bias everywhere."""
    net = sh.TwoHeads(2, 2, hidden=2)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.value_head.bias.fill_(value_bias)
    return net


def run(net, lr=0.05, iterations=2, batch=3, record=None, **kwargs):
    """train_shared with plain SGD on the scripted env; on_iteration keeps everything and a copy of the
    net after every iteration."""
    snapshots = [copy.deepcopy(net)]
    seen = []

    def on_iteration(i, episodes, grades, kl_combined, kl_critic):
        seen.append((i, episodes, grades.clone(), kl_combined, kl_critic))
        snapshots.append(copy.deepcopy(net))

    env = scripted()
    history = sh.train_shared(env, net, torch.optim.SGD(net.parameters(), lr=lr), iterations, batch,
                              seed=7, gamma=0.9, on_iteration=on_iteration, **kwargs)
    return history, seen, snapshots, env


def replay(start, episodes, grades, lr, c, steps, critic_steps, gamma=0.9):
    """What one iteration should do, done by hand on a copy of the net it started from. Returns the net
    after the combined steps and the net after the critic-only steps."""
    net = copy.deepcopy(start)
    r = cat(episodes)
    for _ in range(steps):
        sgd_step(net, ref_combined(net, r, grades, gamma, c), lr)
    after = copy.deepcopy(net)
    for _ in range(critic_steps):
        sgd_step(net, ref_value_only(net, r, gamma, c), lr)
    return after, net


# ---------------------------------------------------------------- TwoHeads

def test_two_heads_shapes():
    net = small_net(hidden=64)
    obs = torch.randn(5, 4)
    logits, values = net(obs)
    assert logits.shape == (5, 2) and values.shape == (5, 1)
    assert net.logits(obs).shape == (5, 2)
    assert net.values(obs).shape == (5, 1)


def test_two_heads_methods_match_forward():
    net = small_net(1)
    obs = torch.randn(7, 4)
    logits, values = net(obs)
    assert torch.allclose(net.logits(obs), logits, atol=1e-7)
    assert torch.allclose(net.values(obs), values, atol=1e-7)


def test_two_heads_layers():
    net = sh.TwoHeads(4, 3, hidden=16)
    body = list(net.body)
    assert [type(m) for m in body] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU]
    assert (body[0].in_features, body[0].out_features) == (4, 16)
    assert (body[2].in_features, body[2].out_features) == (16, 16)
    assert (net.policy_head.in_features, net.policy_head.out_features) == (16, 3)
    assert (net.value_head.in_features, net.value_head.out_features) == (16, 1)


def test_two_heads_has_no_other_parameters():
    net = sh.TwoHeads(4, 2)  # hidden = 64 by default
    n = sum(p.numel() for p in net.parameters())
    assert n == (4 * 64 + 64) + (64 * 64 + 64) + (64 * 2 + 2) + (64 + 1)
    assert {name.split(".")[0] for name, _ in net.named_parameters()} == {"body", "policy_head", "value_head"}


def test_two_heads_share_the_body():
    net = small_net(2)
    obs = torch.rand(6, 4)
    logits0, values0 = [x.detach().clone() for x in net(obs)]
    with torch.no_grad():
        net.body[2].bias += 0.5  # the body: both outputs move
    logits1, values1 = net(obs)
    assert not torch.allclose(logits1, logits0) and not torch.allclose(values1, values0)
    with torch.no_grad():
        net.body[2].bias -= 0.5
        net.policy_head.bias += 0.5  # the policy head: only the logits move
    logits2, values2 = net(obs)
    assert not torch.allclose(logits2, logits0) and torch.allclose(values2, values0)
    with torch.no_grad():
        net.policy_head.bias -= 0.5
        net.value_head.bias += 0.5  # the value head: only the values move
    logits3, values3 = net(obs)
    assert torch.allclose(logits3, logits0) and not torch.allclose(values3, values0)


def test_two_heads_drops_into_the_existing_functions():
    net = small_net(3)
    gen = torch.Generator().manual_seed(0)
    episode = ac.play_transitions(scripted(), net.logits, gen, seed=0)
    assert isinstance(pg.sample_action(net.logits, np.zeros(4, dtype=np.float32), gen), int)
    assert ac.td_errors(net.values, episode, 0.9).shape == (len(episode.actions),)
    assert ac.critic_loss(net.values, episode, 0.9).shape == ()


# ---------------------------------------------------------------- combined_loss

def test_combined_loss_by_hand_with_zero_weights():
    # logits (0, 0), so log pi = log 0.5 for every row; V = 0 everywhere, so y = r = 1.
    # actor: -mean(grade * log 0.5) = log 2 * (1 - 2 + 4) / 3 = log 2;  critic: mean((0 - 1)^2) = 1
    net, rows = hand_net(0.0), hand_rows()
    loss = sh.combined_loss(net, rows, torch.tensor([1.0, -2.0, 4.0]), 0.9, 0.5)
    assert loss.item() == pytest.approx(math.log(2) + 0.5 * 1.0, abs=1e-6)


def test_combined_loss_by_hand_with_a_value_bias():
    # V = 2 everywhere. y = 1 + 0.9 * 2 = 2.8 on the first two rows, 1 on the row that fell.
    # critic: ((2 - 2.8)^2 + (2 - 2.8)^2 + (2 - 1)^2) / 3 = (0.64 + 0.64 + 1) / 3 = 0.76
    net, rows = hand_net(2.0), hand_rows()
    loss = sh.combined_loss(net, rows, torch.tensor([1.0, -2.0, 4.0]), 0.9, 0.5)
    assert loss.item() == pytest.approx(math.log(2) + 0.5 * 0.76, abs=1e-6)


def test_combined_loss_is_the_actor_term_plus_c_times_the_critic_term():
    torch.manual_seed(4)
    net = small_net(4)
    episodes = [ac.play_transitions(scripted(), net.logits, torch.Generator().manual_seed(1), seed=0)]
    r = cat(episodes)
    grades = torch.randn(len(r.actions))
    for c in (0.0, 0.5, 2.0):
        expected = pg.pg_loss(net.logits(r.obs), r.actions, grades) + c * ac.critic_loss(net.values, r, 0.9)
        assert sh.combined_loss(net, r, grades, 0.9, c).item() == pytest.approx(expected.item(), abs=1e-6)


@pytest.mark.parametrize("c", [0.0, 0.5, 2.0])
def test_combined_loss_gradients_go_to_the_right_parts(c):
    net = small_net(5)
    env = ScriptedEnv([3, 2], ["terminated", "truncated"])
    gen = torch.Generator().manual_seed(2)
    r = cat([ac.play_transitions(env, net.logits, gen, seed=0), ac.play_transitions(env, net.logits, gen)])
    grades = torch.tensor([1.5, -0.5, 2.0, -1.0, 0.25])

    actor_term = pg.pg_loss(ref_policy_logits(net, r.obs), r.actions, grades)
    critic_term = ref_value_only(net, r, 0.9, 1.0)
    a_body, a_pol, a_val = split(net, grads_of(net, actor_term))
    c_body, c_pol, c_val = split(net, grads_of(net, critic_term))
    body, pol, val = split(net, grads_of(net, sh.combined_loss(net, r, grades, 0.9, c)))

    assert torch.allclose(pol, a_pol, atol=1e-6)               # the policy head hears only the actor
    assert torch.allclose(val, c * c_val, atol=1e-6)           # the value head hears only the critic, times c
    assert torch.allclose(body, a_body + c * c_body, atol=1e-6)  # the body hears both, added up


def test_combined_loss_treats_the_target_as_a_constant():
    # Only the value head's bias b is not 0, so V(s) = b for every state. The gradient on b with y held
    # constant is mean(2 * (b - y)) * c; letting it flow through V(s') too would give a different number.
    net, rows = hand_net(2.0), hand_rows()
    loss = sh.combined_loss(net, rows, torch.zeros(3), 0.9, 0.5)
    loss.backward()
    y = torch.tensor([2.8, 2.8, 1.0])
    constant = 0.5 * torch.mean(2 * (2.0 - y)).item()                            # -0.2
    through = 0.5 * torch.mean(2 * (2.0 - y) * torch.tensor([0.1, 0.1, 1.0])).item()  # 0.28: wrong
    assert net.value_head.bias.grad.item() == pytest.approx(constant, abs=1e-6)
    assert constant != pytest.approx(through, abs=1e-3)


def test_combined_loss_sends_no_gradient_into_the_grades():
    net, rows = hand_net(2.0), hand_rows()
    grades = torch.tensor([1.0, -2.0, 4.0], requires_grad=True)
    sh.combined_loss(net, rows, grades, 0.9, 0.5).backward()
    assert grades.grad is None


# ---------------------------------------------------------------- mean_kl

def test_mean_kl_is_zero_for_the_same_policy():
    logits = torch.randn(5, 3)
    assert sh.mean_kl(logits, logits.clone()).item() == pytest.approx(0.0, abs=1e-7)


def test_mean_kl_by_hand():
    # pi_old = (0.5, 0.5), pi_new = (0.75, 0.25):
    # 0.5 * log(0.5 / 0.75) + 0.5 * log(0.5 / 0.25) = 0.5 * log(4 / 3) = 0.1438
    old = torch.tensor([[0.0, 0.0]])
    new = torch.tensor([[math.log(3.0), 0.0]])
    assert sh.mean_kl(old, new).item() == pytest.approx(0.5 * math.log(4 / 3), abs=1e-6)


def test_mean_kl_weights_by_the_old_policy():
    # the other way round is a different number: 0.75 * log(1.5) + 0.25 * log(0.5) = 0.1308
    old = torch.tensor([[math.log(3.0), 0.0]])
    new = torch.tensor([[0.0, 0.0]])
    assert sh.mean_kl(old, new).item() == pytest.approx(0.75 * math.log(1.5) + 0.25 * math.log(0.5), abs=1e-6)


def test_mean_kl_is_the_mean_over_rows():
    old = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
    new = torch.tensor([[math.log(3.0), 0.0], [1.0, 2.0]])  # the second row doesn't change
    assert sh.mean_kl(old, new).item() == pytest.approx(0.5 * math.log(4 / 3) / 2, abs=1e-6)


def test_mean_kl_ignores_a_constant_added_to_the_logits():
    logits = torch.randn(4, 2)
    assert sh.mean_kl(logits, logits + 3.0).item() == pytest.approx(0.0, abs=1e-6)


def test_mean_kl_matches_the_formula_for_several_actions():
    torch.manual_seed(6)
    old, new = torch.randn(10, 4) * 2, torch.randn(10, 4) * 2
    kl = sh.mean_kl(old, new)
    assert kl.shape == ()
    assert kl.item() == pytest.approx(ref_kl(old, new), abs=1e-5)
    assert kl.item() > 0


# ---------------------------------------------------------------- train_shared

def test_train_defaults():
    defaults = {k: v.default for k, v in inspect.signature(sh.train_shared).parameters.items()
                if v.default is not inspect.Parameter.empty}
    assert defaults == {"gamma": 0.99, "lam": 0.95, "value_coef": 0.5, "steps": 1, "critic_steps": 0,
                        "bootstrap_at_time_limit": True, "on_iteration": None, "on_batch": None}


def test_train_on_batch_gets_the_graded_batch_before_any_step():
    net = small_net(2)
    calls = []
    start = copy.deepcopy(net)
    _, seen, snapshots, _ = run(net, steps=2, critic_steps=1, lam=0.7,
                                on_batch=lambda i, e, g: calls.append((i, e, g.clone(), flat(net))))
    assert [c[0] for c in calls] == [0, 1]
    for (i, episodes, grades, weights), (j, seen_episodes, seen_grades, _, _) in zip(calls, seen):
        assert i == j and torch.equal(grades, seen_grades)
        assert all(torch.equal(a.obs, b.obs) and torch.equal(a.actions, b.actions)
                   for a, b in zip(episodes, seen_episodes))
        assert torch.equal(weights, flat(snapshots[i]))   # no step taken yet in this iteration
    assert torch.equal(calls[0][3], flat(start))


def test_train_returns_the_episode_totals():
    history, seen, _, env = run(small_net(0))
    # rewards 0.5 + t: lengths 2, 3, 1 then 2, 3, 2
    assert history == [[2.0, 4.5, 0.5], [2.0, 4.5, 2.0]]
    assert env.seeds == [7, None, None, None, None, None]  # only the run's very first reset is seeded
    assert [len(s[1]) for s in seen] == [3, 3]


def test_train_plays_with_the_policy_head_and_one_generator():
    # each iteration plays with the net its previous iteration left, and every draw of the run comes
    # from one generator, seeded once
    _, seen, snapshots, _ = run(small_net(1), iterations=2)
    env, gen = scripted(), torch.Generator().manual_seed(7)
    for i in range(2):
        for k in range(3):
            expected = ac.play_transitions(env, snapshots[i].logits, gen, seed=7 if i == 0 and k == 0 else None)
            got = seen[i][1][k]
            assert torch.equal(got.actions, expected.actions) and torch.equal(got.obs, expected.obs)


def test_train_grades_come_from_the_net_before_any_step():
    net = small_net(2)
    _, seen, snapshots, _ = run(net, steps=3, critic_steps=2, lam=0.7)
    for i, episodes, grades, _, _ in seen:
        assert torch.allclose(grades, ref_grades(snapshots[i], episodes, 0.9, 0.7), atol=1e-5)


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_train_passes_lambda_to_gae(lam):
    _, seen, snapshots, _ = run(small_net(3), lam=lam)
    for i, episodes, grades, _, _ in seen:
        assert torch.allclose(grades, ref_grades(snapshots[i], episodes, 0.9, lam), atol=1e-5)


def test_train_one_step_is_one_gradient_step_on_the_combined_loss():
    _, seen, snapshots, _ = run(small_net(4), lr=0.05, value_coef=0.5, steps=1, critic_steps=0)
    for i, episodes, grades, _, _ in seen:
        after, end = replay(snapshots[i], episodes, grades, 0.05, 0.5, 1, 0)
        assert torch.allclose(flat(snapshots[i + 1]), flat(end), atol=1e-6)


def test_train_several_steps_reuse_the_same_grades():
    # three steps on the same batch: the grades stay as they were, the critic's target is recomputed
    _, seen, snapshots, _ = run(small_net(5), lr=0.05, value_coef=0.5, steps=3, critic_steps=0)
    for i, episodes, grades, _, _ in seen:
        _, end = replay(snapshots[i], episodes, grades, 0.05, 0.5, 3, 0)
        assert torch.allclose(flat(snapshots[i + 1]), flat(end), atol=1e-6)


def test_train_critic_only_steps_drop_the_actors_term():
    # one combined step, then four steps on value_coef * the critic's loss alone
    _, seen, snapshots, _ = run(small_net(6), lr=0.05, value_coef=0.5, steps=1, critic_steps=4)
    for i, episodes, grades, _, _ in seen:
        _, end = replay(snapshots[i], episodes, grades, 0.05, 0.5, 1, 4)
        assert torch.allclose(flat(snapshots[i + 1]), flat(end), atol=1e-6)


def test_train_critic_only_steps_leave_the_policy_head_alone_but_move_the_policy():
    net = small_net(7)
    start = copy.deepcopy(net)
    _, seen, snapshots, _ = run(net, iterations=1, steps=0, critic_steps=5)
    after = snapshots[1]
    assert torch.equal(flat(after.policy_head), flat(start.policy_head))     # not one policy weight changed
    assert not torch.equal(flat(after.body), flat(start.body))               # but the body did
    r = cat(seen[0][1])
    with torch.no_grad():
        assert not torch.allclose(after.logits(r.obs), start.logits(r.obs))  # so the policy did too
    assert seen[0][3] == 0.0 and seen[0][4] > 0.0


def test_train_reports_how_far_each_phase_moved_the_policy():
    _, seen, snapshots, _ = run(small_net(8), lr=0.3, value_coef=0.5, steps=2, critic_steps=3)
    for i, episodes, grades, kl_combined, kl_critic in seen:
        after, end = replay(snapshots[i], episodes, grades, 0.3, 0.5, 2, 3)
        r = cat(episodes)
        with torch.no_grad():
            played, mid, last = (ref_policy_logits(n, r.obs) for n in (snapshots[i], after, end))
        assert isinstance(kl_combined, float) and isinstance(kl_critic, float)
        assert kl_combined == pytest.approx(ref_kl(played, mid), rel=1e-3, abs=1e-7)
        assert kl_critic == pytest.approx(ref_kl(mid, last), rel=1e-3, abs=1e-7)
        assert kl_combined > 0 and kl_critic > 0


def test_train_nothing_moves_with_no_steps():
    net = small_net(9)
    start = copy.deepcopy(net)
    _, seen, _, _ = run(net, steps=0, critic_steps=0)
    assert torch.equal(flat(net), flat(start))
    assert all(s[3] == 0.0 and s[4] == 0.0 for s in seen)


def test_train_time_limit_counted_as_a_fall():
    net = small_net(10)
    _, seen, snapshots, _ = run(net, iterations=1, bootstrap_at_time_limit=False)
    episodes = seen[0][1]
    assert all(bool(e.terminated[-1]) for e in episodes)  # the cut-off episode's last row now counts as a fall
    assert torch.allclose(seen[0][2], ref_grades(snapshots[0], episodes, 0.9, 0.95), atol=1e-5)
    # and the grades differ from the ones that bootstrap at the time limit
    _, seen2, _, _ = run(small_net(10), iterations=1)
    assert not torch.allclose(seen[0][2], seen2[0][2])


def test_train_on_cartpole_repeats_exactly():
    def go():
        torch.manual_seed(0)
        net = sh.TwoHeads(4, 2)
        env = gym.make("CartPole-v1")
        kls = []
        h = sh.train_shared(env, net, torch.optim.Adam(net.parameters(), lr=1e-2), 2, 2, seed=3,
                            steps=2, critic_steps=2, on_iteration=lambda i, e, g, a, b: kls.append((a, b)))
        env.close()
        return h, flat(net), kls

    (h1, w1, k1), (h2, w2, k2) = go(), go()
    assert h1 == h2 and torch.equal(w1, w2) and k1 == k2
    assert len(h1) == 2 and all(len(b) == 2 for b in h1)
    assert all(math.isfinite(a) and math.isfinite(b) for a, b in k1)
