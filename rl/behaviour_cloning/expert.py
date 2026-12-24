"""The expert that behaviour cloning copies: the DQN from rl/dqn, with a target network refreshed
every 100 updates, trained on CartPole-v1 and saved to disk so every run copies the same teacher.

    uv run python -m rl.behaviour_cloning.expert              # train and save, unless already saved
    uv run python -m rl.behaviour_cloning.expert --retrain    # train again from scratch

Training uses the same settings as `python -m rl.dqn.run_target --target-every 100` (300 episodes,
about a minute per seed). Not every seed ends with a policy that balances the pole every time, so
seeds are tried in turn until one passes: its greedy policy has to average at least 475 over 20
episodes on seeds it never trained on. The weights go to rl/behaviour_cloning/checkpoints/, which
git ignores; delete the file or pass --retrain to train again.
"""

import argparse
import pathlib
import time

import gymnasium as gym
import numpy as np
import torch

from rl.dqn.q_net import QNet
from rl.dqn.replay import ReplayBuffer
from rl.dqn.run_online import EPS_DECAY_STEPS, EPS_END, EPS_START, GAMMA, LR
from rl.dqn.run_replay import BATCH_SIZE, BUFFER_SIZE, LEARNING_STARTS
from rl.dqn.target import TargetNetwork, train_target
from rl.dqn.train import linear_epsilon

PATH = pathlib.Path(__file__).parent / "checkpoints" / "cartpole_dqn.pt"
SEEDS = (2, 4, 3, 0, 1)  # in this order: 2, 3 and 4 ended at 500 in the DQN README's run
EPISODES = 300
TARGET_EVERY = 100
PASS_MARK = 475
CHECK_EPISODES = 20
CHECK_SEED = 20_000  # the check plays seeds 20000, 20001, ...: none of them used in training


def train(seed, n_episodes=EPISODES):
    """One DQN with a target network, trained from scratch on CartPole-v1. Returns the network."""
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    net = QNet(4, 2)
    target = TargetNetwork(net, every=TARGET_EVERY)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    buf = ReplayBuffer(BUFFER_SIZE, 4, np.random.default_rng(1_000 + seed))
    train_target(env, net, target, opt, buf, n_episodes, GAMMA,
                 lambda t: linear_epsilon(t, EPS_START, EPS_END, EPS_DECAY_STEPS),
                 np.random.default_rng(seed), BATCH_SIZE, LEARNING_STARTS, seed=seed)
    env.close()
    return net


def greedy_returns(net, n_episodes=CHECK_EPISODES, seed=CHECK_SEED):
    """Return of one greedy episode on each of the seeds seed, seed + 1, ..."""
    env = gym.make("CartPole-v1")
    out = []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed + k)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                a = int(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())
            obs, r, terminated, truncated, _ = env.step(a)
            total += r
            done = terminated or truncated
        out.append(total)
    env.close()
    return out


def load(path=PATH):
    """The saved expert, in evaluation mode, with its gradients off."""
    saved = torch.load(path, weights_only=True)
    net = QNet(4, 2)
    net.load_state_dict(saved["model"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def train_and_save(path=PATH, seeds=SEEDS):
    for seed in seeds:
        t0 = time.time()
        net = train(seed)
        rets = greedy_returns(net)
        mean = float(np.mean(rets))
        print(f"seed {seed} ({time.time() - t0:.0f}s): greedy mean {mean:.1f} over {len(rets)} episodes, "
              f"min {min(rets):.0f}")
        if mean >= PASS_MARK:
            path.parent.mkdir(exist_ok=True)
            torch.save({"model": net.state_dict(), "seed": seed, "check_returns": rets}, path)
            print(f"saved {path}")
            return path
    raise RuntimeError(f"no seed in {seeds} reached a greedy mean of {PASS_MARK}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="train again even if a saved expert exists")
    args = ap.parse_args()
    if PATH.exists() and not args.retrain:
        saved = torch.load(PATH, weights_only=True)
        print(f"{PATH} already exists (seed {saved['seed']}, greedy mean "
              f"{np.mean(saved['check_returns']):.1f}); pass --retrain to train again")
        return
    train_and_save()


if __name__ == "__main__":
    main()
