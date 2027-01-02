# from-scratch

[![tests](https://github.com/ag-piyush/from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/ag-piyush/from-scratch/actions/workflows/tests.yml)

This repo rebuilds pieces of modern machine learning by hand, starting each one from a blank file in PyTorch or NumPy instead of calling the library that already does it. Writing a piece yourself is the quickest way to find out what it really does and where it breaks.

There are two tracks. **Transformers**: attention, the layer that lets models like GPT relate each word to the words before it, and a small GPT built on it that writes fake Shakespeare. **Reinforcement learning**: programs that learn by trial and error which action to take, from tiny grid worlds solved exactly up to a neural network that learns to balance a pole, plus the supervised training loop that offline methods use, behaviour cloning, which learns to balance the pole by copying an expert, and REINFORCE, which learns it from the returns of its own episodes with no expert at all, then actor-critic, which grades each of its pushes one step ahead with a learned value instead, and generalized advantage estimation, which slides that grade back towards the whole return with one number, then the same with the actor and the critic sharing one network, where the critic's own training steps can undo the policy, and freezing part of that network, where an optimizer can still move what autograd froze.

Every piece is tested against a reference: the library version it imitates, a hand-worked example, or a published figure. Pieces build on each other where they can, so the GPT runs on the attention module written here rather than PyTorch's. Each folder's README opens with a plain-English explanation of what the piece is, then how it works, how to run it, what happened when it ran (including one bug or surprise hit along the way), and how it's checked.

## Map

The map shows how the pieces depend on each other. Read it top to bottom: the basics first, then what's built on them.

```mermaid
flowchart TD
  subgraph trk["Transformers"]
    attn["Causal attention"] -->|its attention layer| gpt["Tiny GPT"]
  end
  subgraph rlt["Reinforcement learning"]
    dp["Planning with a known model<br/>(policy and value iteration)"] -.->|drop the model| ql["Learning from experience<br/>(TD, SARSA,<br/>Q-learning)"]
    ql -.->|a network in place of the Q table| dqn["DQN 🎥"]
    dp -->|Q* as the targets| qreg["Fitting Q* with a network 🎥"]
    dqn -->|its Q-network| qreg
    dqn -->|the expert| bc["Behaviour cloning 🎥"]
    qreg -->|its training loop| bc
    dqn -->|its network| pg["REINFORCE 🎥"]
    bc -.->|cross-entropy, weighted by the return| pg
    pg -->|its loss and its sampling| ac["Actor-critic"]
    ql -.->|the one-step TD target| ac
    ac -->|its TD errors and its training loop| gae["Generalized advantage<br/>estimation"]
    gae -->|its grades and the actor-critic loop| one["One network for<br/>actor and critic"]
    one -->|its network and training loop| frz["Freezing part of<br/>a network"]
  end
```

Solid arrow: the code is imported. Dashed arrow: the idea carries over, the code doesn't. 🎥: something to watch in its README. Each track's README has its full map.

## Tracks

| Track | What's inside |
|---|---|
| [Transformers](transformer/) | Causal multi-head attention that matches PyTorch's to rounding error, and a tiny GPT built on it that writes fake Shakespeare |
| [Reinforcement learning](rl/) | Sutton & Barto's tabular methods, from solving a known MDP exactly to Q-learning on Cliff Walking, then DQN on CartPole 🎥, a network fitted to Cliff Walking's exact Q* to see what carries over to states it never trained on 🎥, behaviour cloning, which copies the DQN agent from recordings of it playing 🎥, REINFORCE, which learns from the returns of its own episodes and, with a learned baseline, holds the pole on every seed 🎥, and actor-critic, which grades each push one step ahead and learns more slowly, then generalized advantage estimation, which grades it over the rest of the episode instead and, at λ = 1, holds the pole on every seed, and one network for actor and critic, where the critic's own training steps can undo the policy, then freezing part of it, where an optimizer can move what you froze |

## Good first stops

- [Why a freshly initialized GPT starts at loss 83 instead of 4.17](transformer/gpt/README.md)
- [How dropping one γ made numpy return −5.9 × 10¹⁴ instead of raising an error](rl/tabular/README.md#tabular-policy-evaluation)
- [One DQN update on CartPole, stage by stage](nnviz/README.md)
- [Why a network with one-hot inputs gets every unseen state wrong, and (row, column) inputs don't](rl/q_regression/README.md)
- [Why a copy that picks the expert's action 86% of the time still runs off the track](rl/behaviour_cloning/README.md)
- [Why a training step can raise the loss on the very batch it trained on](rl/behaviour_cloning/README.md#watching-it)
- [Same code, same seeds, two machines: one seed holds the pole for 500 steps on one and 120 on the other](rl/policy_gradient/README.md#gotcha)
- [Why the last pushes of a perfect CartPole episode look like mistakes to reward-to-go](rl/policy_gradient/baselines.md#gotcha)
- [Why one critic step per batch leaves the actor pushing the same way every time](rl/policy_gradient/actor-critic.md#gotcha)
- [Why GAE with λ = 1 isn't quite REINFORCE with a learned baseline](rl/policy_gradient/gae.md#gotcha)
- [Why training only the critic's head can still wreck the policy](rl/policy_gradient/shared-body.md#gotcha)
- [Why a frozen layer can still move](rl/policy_gradient/freezing.md#gotcha)

## Tools

**[nnviz](nnviz/)** records one training step of a small network every N steps (the forward pass, one sample's backward pass, the weight update) and lets you step through it. It was built for this repo rather than rebuilt from a blank file. It draws MLPs and small CNNs, with a conv layer's output shown as feature maps, and networks that end in several heads, like a policy head and a value head on one body. DQN, behaviour cloning, one network for actor and critic, and freezing part of that network use it: `uv run python -m rl.dqn.run_online --seeds 1 --trace`, `uv run python -m rl.behaviour_cloning.run --seeds 1 --trace`, `uv run python -m rl.policy_gradient.run_shared --seeds 1 --trace critic-only` or `uv run python -m rl.policy_gradient.run_freeze --seeds 1 --trace zeroed`. For a CNN, `uv run python -m nnviz.demo_cnn`.

## Layout

Each component lives in `<track>/<component>/` with its implementation, its tests (`test_*.py`) and a README ([template](.github/README_TEMPLATE.md)). Each track folder has a README with the track's map and one line per component.

## Running

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # install dependencies
uv run pytest                            # run every test
uv run pytest transformer/attention      # run one component's tests
uv run python -m transformer.gpt.train   # train the tiny GPT (needs the dataset; see transformer/gpt/README.md)
```

Tests run on CPU in CI for every push. Tests import by path from the repo root, e.g. `from transformer.attention.attention import ...`.

## License

[MIT](LICENSE)
