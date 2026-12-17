"""Tests for DQN's core (study topic #11, M1: from a table to a network), written before the
implementation.

Fill in the two stub files in rl/dqn/ until these pass:
    q_net.py   QNet
    dqn.py     q_taken, td_target, dqn_loss, epsilon_greedy

    uv run pytest rl/dqn/test_dqn_core.py

Done when: every test passes, including the toy example's hand numbers (3.7, 0.85, 3.85, 1.85),
and you've answered the two questions below.

No replay buffer and no target network yet: those are M2 and M3. Everything here uses one network.

The contract
------------
Shapes: B is the batch size, obs_dim the state size, n_actions the number of actions.

    QNet(obs_dim, n_actions, hidden=64)
        an MLP: Linear(obs_dim, hidden) -> ReLU -> Linear(hidden, hidden) -> ReLU
        -> Linear(hidden, n_actions). forward(obs (B, obs_dim)) -> (B, n_actions).

    q_taken(q_net, obs, actions)                       -> (B,)
        Q(s, a) for the action actually taken in each row. actions is a long tensor (B,).

    td_target(q_net, rewards, next_obs, terminated, gamma)   -> (B,)
        y = r + gamma * max_a' Q(s', a'), and just r where terminated is true.
        terminated may be a bool or float tensor (B,). No gradient may flow through y.

    dqn_loss(q_net, obs, actions, rewards, next_obs, terminated, gamma)   -> scalar
        0.5 * mean over the batch of (y - Q(s, a))^2

    epsilon_greedy(q_net, obs, epsilon, rng)          -> int
        obs is ONE state (obs_dim,). With probability epsilon a uniformly random action,
        otherwise argmax_a Q(obs, a). All randomness comes from rng (a numpy Generator).

Why `terminated` and not `done`: Gymnasium splits the end of an episode into `terminated`
(the MDP really ended, e.g. the pole fell: there is no future, so y = r) and `truncated` (a time
limit cut it off: the future still exists, so you keep bootstrapping). Only `terminated` zeroes
the bootstrap. You'll wire this up in the training run.

The toy example (same numbers as the chat and the DQN notes page)
-----------------------------------------------------------------
One input s (the lean), two actions (0 = L, 1 = R), a linear "network" nn.Linear(1, 2) with
    weight = [[w_L], [w_R]] = [[1], [-1]],   bias = [b_L, b_R] = [2, 2]
so Q(s, L) = s + 2 and Q(s, R) = -s + 2. gamma = 0.9. Transition (s, a, r, s') = (0, R, 1, +1).

Write these down BEFORE you write any code (a line each)
--------------------------------------------------------
1. After loss.backward() on the toy transition, what are the gradients on w_L, b_L, w_R, b_R?
   And what would the gradients on w_L and b_L be if you forgot torch.no_grad() on the target?
   Answer: Frozen y: Q(0, R) = w_R * 0 + b_R = b_R, y = 3.7, gap y - Q = 1.7.
   Gradients (w_L, b_L, w_R, b_R) = (0, 0, 0, -1.7). One SGD step (lr 0.5): b_R 2 -> 2.85, rest unchanged.
   Unfrozen y = r + gamma * (w_L + b_L): dL/dw_L = dL/db_L = gamma * (y - Q) = 0.9 * 1.7 = 1.53,
   dL/dw_R = 0, dL/db_R = -1.7. A step would pull w_L 1 -> 0.235 and b_L 2 -> 1.235, so the
   target drops 3.7 -> 2.323, below the new prediction 2.85: the label chases the prediction,
   Q(+1, L) falls 3.0 -> 1.47 with no evidence, and the loss falls partly by corrupting the label.

2. Same transition but starting from s = 0.5 instead of 0. After one SGD step with lr = 0.5,
   what are the new w_R and b_R?
   Answer: Q(0.5, R) = -0.5 + 2 = 1.5, y = 3.7 (s' unchanged), gap 2.2.
   dQ/dw_R = s = 0.5, dQ/db_R = 1, so gradients -1.1 and -2.2.
   w_R = -1 + 0.55 = -0.45, b_R = 2 + 1.1 = 3.1. b_R moves twice as far as w_R (scale 1 vs s).
   The R line lifts and tilts: Q(0.5, R) 1.5 -> 2.875, a move of 1.375 > alpha * delta = 1.1,
   because two knobs push it: lr * delta * (s^2 + 1).
"""

import numpy as np
import pytest
import torch
from torch import nn

import rl.dqn.dqn as dq
from rl.dqn.q_net import QNet

GAMMA = 0.9
L, R = 0, 1


def toy_net():
    net = nn.Linear(1, 2)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        net.bias.copy_(torch.tensor([2.0, 2.0]))
    return net


def toy_batch(s=0.0, a=R, r=1.0, s_next=1.0, terminated=False):
    return (
        torch.tensor([[s]]),
        torch.tensor([a]),
        torch.tensor([r]),
        torch.tensor([[s_next]]),
        torch.tensor([terminated]),
    )


# ----------------------------------------------------------------------------- QNet


@pytest.mark.parametrize("obs_dim, n_actions, batch", [(4, 2, 5), (4, 2, 1), (8, 3, 7)])
def test_qnet_output_shape(obs_dim, n_actions, batch):
    net = QNet(obs_dim, n_actions)
    assert net(torch.zeros(batch, obs_dim)).shape == (batch, n_actions)


@pytest.mark.parametrize("hidden, expected", [(64, 4610), (8, 130)])
def test_qnet_layer_sizes_via_parameter_count(hidden, expected):
    # 4 -> hidden -> hidden -> 2, weights + biases
    net = QNet(4, 2, hidden=hidden)
    assert sum(p.numel() for p in net.parameters()) == expected


def test_qnet_is_not_linear():
    # With ReLUs in between, Q(x) + Q(-x) is not 2 * Q(0) in general.
    torch.manual_seed(0)
    net = QNet(4, 2)
    x = torch.randn(16, 4)
    zero = torch.zeros(16, 4)
    assert not torch.allclose(net(x) + net(-x), 2 * net(zero), atol=1e-4)


# ----------------------------------------------------------------------------- q_taken


def test_q_taken_picks_the_action_in_each_row():
    obs = torch.tensor([[-1.0], [0.0], [1.0]])
    actions = torch.tensor([R, R, L])
    got = dq.q_taken(toy_net(), obs, actions)
    assert got.shape == (3,)
    assert torch.allclose(got, torch.tensor([3.0, 2.0, 3.0]))


# ----------------------------------------------------------------------------- td_target


def test_td_target_toy_is_3_7():
    _, _, r, s_next, term = toy_batch()
    y = dq.td_target(toy_net(), r, s_next, term, GAMMA)
    assert y.shape == (1,)
    assert y.item() == pytest.approx(3.7)


def test_td_target_at_a_terminal_state_is_just_the_reward():
    _, _, r, s_next, _ = toy_batch()
    y = dq.td_target(toy_net(), r, s_next, torch.tensor([True]), GAMMA)
    assert y.item() == pytest.approx(1.0)


@pytest.mark.parametrize("as_float", [False, True])
def test_td_target_mixed_batch_bool_or_float_terminated(as_float):
    r = torch.tensor([1.0, 0.0, -1.0])
    s_next = torch.tensor([[1.0], [-1.0], [0.0]])
    term = torch.tensor([False, True, False])
    if as_float:
        term = term.float()
    y = dq.td_target(toy_net(), r, s_next, term, GAMMA)
    # row 0: 1 + 0.9 * max(3, 1); row 1: terminal -> 0; row 2: -1 + 0.9 * max(2, 2)
    assert torch.allclose(y, torch.tensor([3.7, 0.0, 0.8]))


def test_td_target_carries_no_gradient():
    _, _, r, s_next, term = toy_batch()
    y = dq.td_target(toy_net(), r, s_next, term, GAMMA)
    assert not y.requires_grad


def test_td_target_uses_gamma():
    _, _, r, s_next, term = toy_batch()
    y = dq.td_target(toy_net(), r, s_next, term, 0.5)
    assert y.item() == pytest.approx(1 + 0.5 * 3.0)


# ----------------------------------------------------------------------------- dqn_loss


def test_loss_toy_value():
    loss = dq.dqn_loss(toy_net(), *toy_batch(), GAMMA)
    assert loss.shape == ()
    assert loss.item() == pytest.approx(0.5 * 1.7**2)


def test_loss_is_the_mean_over_the_batch():
    # (0, R, 1, +1): gap 3.7 - 2.0 = 1.7.   (-1, L, 0, terminal): gap 0 - 1.0 = -1.0
    obs = torch.tensor([[0.0], [-1.0]])
    actions = torch.tensor([R, L])
    r = torch.tensor([1.0, 0.0])
    s_next = torch.tensor([[1.0], [0.0]])
    term = torch.tensor([False, True])
    loss = dq.dqn_loss(toy_net(), obs, actions, r, s_next, term, GAMMA)
    assert loss.item() == pytest.approx(0.5 * (1.7**2 + 1.0**2) / 2)


def test_semi_gradient_no_gradient_reaches_the_target():
    net = toy_net()
    dq.dqn_loss(net, *toy_batch(), GAMMA).backward()
    # Only Q(0, R) = w_R * 0 + b_R is in the prediction: dL/db_R = -(3.7 - 2.0), everything else 0.
    # w_L and b_L appear only inside the target (max Q(+1, .) = w_L + b_L), so they must get 0.
    assert torch.allclose(net.weight.grad, torch.zeros(2, 1), atol=1e-6)
    assert torch.allclose(net.bias.grad, torch.tensor([0.0, -1.7]), atol=1e-6)


def test_one_sgd_step_matches_the_hand_numbers():
    net = toy_net()
    opt = torch.optim.SGD(net.parameters(), lr=0.5)
    opt.zero_grad()
    dq.dqn_loss(net, *toy_batch(), GAMMA).backward()
    opt.step()
    assert torch.allclose(net.weight.data, torch.tensor([[1.0], [-1.0]]))
    assert torch.allclose(net.bias.data, torch.tensor([2.0, 2.85]))
    with torch.no_grad():
        q = net(torch.tensor([[-1.0], [0.0], [1.0]]))[:, R]
    assert torch.allclose(q, torch.tensor([3.85, 2.85, 1.85]))  # the whole R line lifted


def test_one_sgd_step_away_from_zero_moves_two_knobs():
    net = toy_net()
    opt = torch.optim.SGD(net.parameters(), lr=0.5)
    opt.zero_grad()
    dq.dqn_loss(net, *toy_batch(s=0.5), GAMMA).backward()
    opt.step()
    w_R, b_R = net.weight.data[R, 0].item(), net.bias.data[R].item()
    assert (w_R, b_R) == (pytest.approx(-0.45), pytest.approx(3.1))


def test_loss_backprops_into_every_qnet_layer():
    torch.manual_seed(0)
    net = QNet(4, 2)
    B = 8
    loss = dq.dqn_loss(
        net,
        torch.randn(B, 4),
        torch.randint(0, 2, (B,)),
        torch.randn(B),
        torch.randn(B, 4),
        torch.rand(B) < 0.3,
        0.99,
    )
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


# ----------------------------------------------------------------------------- epsilon_greedy


def test_epsilon_zero_is_greedy():
    rng = np.random.default_rng(0)
    net = toy_net()
    assert dq.epsilon_greedy(net, torch.tensor([1.0]), 0.0, rng) == L  # Q(+1) = [3, 1]
    assert dq.epsilon_greedy(net, torch.tensor([-1.0]), 0.0, rng) == R  # Q(-1) = [1, 3]


def test_epsilon_greedy_returns_a_python_int():
    a = dq.epsilon_greedy(toy_net(), torch.tensor([1.0]), 0.5, np.random.default_rng(0))
    assert type(a) is int


@pytest.mark.parametrize("epsilon", [1.0, 0.3])
def test_epsilon_greedy_action_frequencies(epsilon):
    rng = np.random.default_rng(1)
    net = toy_net()
    n = 6000
    picks = [dq.epsilon_greedy(net, torch.tensor([1.0]), epsilon, rng) for _ in range(n)]
    frac_greedy = picks.count(L) / n
    expected = (1 - epsilon) + epsilon / 2
    assert frac_greedy == pytest.approx(expected, abs=0.025)


def test_epsilon_greedy_uses_only_the_rng_you_pass():
    net = toy_net()

    def draws(seed):
        rng = np.random.default_rng(seed)
        return [dq.epsilon_greedy(net, torch.tensor([1.0]), 0.5, rng) for _ in range(50)]

    np.random.seed(123)
    torch.manual_seed(123)
    first = draws(7)
    np.random.seed(999)
    torch.manual_seed(999)
    assert draws(7) == first
