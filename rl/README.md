# Reinforcement learning

Reinforcement learning is learning by trial and error. An agent sits in an environment (a grid to walk across, a pole to balance), takes actions, and gets rewards. Nobody tells it the right action; it has to work out which actions pay off in the long run. The central quantity is a value: how much reward a state, or an action taken in a state, leads to from there on. Q-values are the values of state-action pairs.

This folder builds the subject in the order its ideas depend on each other. It starts with small MDPs (Markov decision processes: a set of states and actions, with known probabilities of where each action leads and what it pays) whose rules are known exactly, so values can be computed instead of learned. Then the rules are taken away and the same values are learned from sampled experience. Then the Q table, one number per state and action, is swapped for a neural network. Beside DQN sits the supervised loop that offline methods like behaviour cloning train with, built on a target that's known exactly: a network fitted to Cliff Walking's Q* (the optimal Q-values). Behaviour cloning then uses that loop to copy the DQN agent from recordings of it playing. REINFORCE drops both the expert and the Q-values: a network that outputs action probabilities learns from the returns of its own episodes. Actor-critic brings a learned value back, as a grade: each push is judged by its reward and the value of the state it led to, without waiting for the episode to end. Generalized advantage estimation slides between the two grades with one number, λ. Then the actor and the critic share one network, trained with one loss. Freezing part of that network lets the critic train alone, and shows the trap in doing so.

## Map

Read the map top to bottom: each box is a component, and the arrows show what it takes from the ones above it.

```mermaid
flowchart TD
  subgraph tabular["rl/tabular"]
    pe["Policy evaluation"]
    ops["Bellman operators"]
    dp["Policy iteration,<br/>value iteration"]
    td["TD(0) vs Monte Carlo"]
    ctrl["SARSA<br/>Q-learning<br/>Expected Sarsa"]
    pe --> dp
    ops --> dp
    dp -.->|drop the model, learn from samples| td
    td -.->|learn Q and act on it| ctrl
  end
  subgraph deep["rl/dqn"]
    dqn["DQN 🎥"]
  end
  subgraph sup["rl/q_regression"]
    qreg["Fitting Q* with a network 🎥"]
  end
  subgraph imit["rl/behaviour_cloning"]
    bc["Behaviour cloning 🎥"]
  end
  subgraph pgr["rl/policy_gradient"]
    reinforce["REINFORCE 🎥"]
    ac["Actor-critic"]
    gae["Generalized advantage estimation"]
    one["One network for actor and critic"]
    frz["Freezing part of a network"]
    reinforce -->|its loss and its sampling| ac
    ac -->|its TD errors and its training loop| gae
    gae -->|its grades and the actor-critic loop| one
    one -->|its network and training loop| frz
  end
  ctrl -.->|a network in place of the Q table| dqn
  dp -->|Q* as the targets| qreg
  dqn -->|its Q-network and live view| qreg
  dqn -->|the expert and its live view| bc
  qreg -->|its training loop| bc
  dqn -->|its network and live view| reinforce
  bc -.->|cross-entropy, weighted by the return| reinforce
  td -.->|the one-step TD target| ac
```

Solid arrow: the code is imported. Dashed arrow: the idea carries over, the code doesn't. 🎥: something to watch in its README.

## Components

- **[Policy evaluation](tabular/README.md#tabular-policy-evaluation)**: what each square of Sutton & Barto's gridworld is worth under a random policy, solved exactly and then by sampling. Dropping one γ made the matrix singular, and numpy returned values near −5.9 × 10¹⁴ instead of raising an error.
  *Checked against:* Sutton & Barto's Figure 3.2 and a hand-solved 3-state MDP.
- **[Bellman operators](tabular/README.md#bellman-operators)**: the three one-step backups that everything after them repeats. Over 2,000 random pairs, the worst contraction ratio lands exactly on γ, and the gridworld's jump from A to A′ explains why.
  *Checked against:* hand-computed values on a 3-state MDP, and the values in Figures 3.2 and 3.5 as fixed points.
- **[Policy iteration](tabular/README.md#iterative-policy-evaluation-and-policy-iteration)**: starting from "always go north", it reaches the optimal gridworld values in 3 evaluations, out of about 10¹⁵ deterministic policies.
  *Checked against:* brute force over every deterministic policy of a small random MDP, and Figure 3.5.
- **[Value iteration](tabular/README.md#value-iteration)**: why a greedy policy that stops changing is no signal to stop, and why sweeping in place takes 42 sweeps where two arrays take 198.
  *Checked against:* one sweep against the Bellman optimality operator, sweep counts against the contraction bound, and brute force over small random MDPs.
- **[TD(0) vs Monte Carlo](tabular/README.md#td0-vs-constant-α-monte-carlo)**: learning values from experience alone, with no model. On the 5-state random walk, TD(0) beats constant-α Monte Carlo at every step size tried, from the first episode on.
  *Checked against:* hand-worked episodes and the walk's exact values from the Bellman equation.
- **[SARSA, Q-learning and Expected Sarsa](tabular/README.md#sarsa-vs-q-learning-vs-expected-sarsa-cliff-walking)**: three update targets, three routes past the cliff. Q-learning learns the shortest path but earns the least while learning it, because exploring right next to the edge keeps knocking it off.
  *Checked against:* hand-worked targets and a scripted episode for all three, and every grid transition against the rules.
- **[DQN](dqn/README.md)** 🎥: Q-learning with a neural network, on CartPole, trained online, from a replay buffer, and with a target network. Trained online it learns and then collapses: one seed balanced the pole for the full 500 steps nine times, then fell back to about 60. A replay buffer lifts the last-50 average from 110 to 319, and a target network refreshed every 100 updates to 448, with every seed reaching 500; refreshed every 500, it does worse than no target network at all. Screenshots walk through a single update, from the action taken to the weight change.
  *Checked against:* a hand-worked linear Q-function, one SGD step at a time.
- **[Fitting Q* with a network](q_regression/README.md)** 🎥: the supervised training loop behaviour cloning uses, on a target known exactly: a network learns Cliff Walking's Q* from value iteration, with a reshuffling loader, a held-out validation split, two sanity checks and a best-epoch checkpoint. With one-hot inputs the held-out states come out 24 to 79 off, because their weights never get a gradient; with (row, column) inputs they're 0.8 to 4.1 off, filled in from their neighbours.
  *Checked against:* the exact Q* from value iteration, and tests that the loader serves every row once per epoch, the split never leaks, and a restored checkpoint scores its validation loss again.
- **[Behaviour cloning](behaviour_cloning/README.md)** 🎥: a network learns to balance the pole by copying the DQN agent from recordings of it playing, with no reward. The copies pick the expert's action 86% of the time on episodes they never saw, yet last 383 steps on average where the expert lasts 500, mostly by drifting off the track; two copies with the same accuracy differ by 41 steps. Asking the expert what it would have done in the copy's own situations (DAgger) lifts that to 497 in five rounds, where three times as many expert episodes reach only 405. Mixed with recordings of a driver that drops the pole after 42 steps, half the rows each, the copies last 45: they play the weak driver, not a blend, and keeping only the best episodes by return brings them back. When two good drivers pass a wall on opposite sides, a copy that outputs one number trained on squared error steers by their average, straight into the wall; one score per choice, played by the most likely, always gets home by copying just one of them, and drawing from it instead loses half the episodes to switching sides, which drawing four steps at a time mostly fixes. The live view plays a copy next to the expert and marks every step where the expert would have chosen differently, and screenshots walk through one training update, where both outputs get a gradient.
  *Checked against:* a scripted environment that pins down what gets recorded, `F.cross_entropy`, and the expert's own return as the ceiling.
- **[Policy gradients](policy_gradient/README.md)** 🎥: REINFORCE on CartPole. A network that outputs action probabilities plays by itself, drawing every action, and learns with no expert and no Q-values: each action it took is made more likely in proportion to its episode's return. One seed ends up playing all 20 greedy evaluation episodes to 500; another kept the pole up for all 500 steps in five batches in a row and ten updates later was back to about 100. Over five seeds the last batches average 174, where DQN reached 448 with a fifth of the episodes. Weighting each push by the reward still to come and subtracting a learned value of the state lifts that to 498, with every seed playing all 20 greedy episodes to 500; subtracting the batch's average instead does no better than the reward still to come alone, partly because the 500-step time limit makes the last pushes of a perfect episode look like mistakes. The same code on a second machine matched step for step for the first 46 to 73 updates, until one episode came out one step longer; after that the runs parted, and one seed ends at 500 on one machine and 120 on the other. The live view replays the policy as it trains, with its chance of pushing right at every step, and draws its learning curve next to DQN's. Actor-critic grades each push with one real reward and the critic's value of the next state instead. It learns more slowly, every seed reaching a 475-step batch by update 75 against 30, and two of five seeds lose what they learned, so the last batches average 332 against 498. Bootstrapping from the critic at the time limit keeps the last push of a perfect episode at about 0, where counting the limit as a fall grades it −77; with one critic step per batch, every seed ends up pushing the same way every time and lasting 9 steps. Generalized advantage estimation grades each push with all the TD errors from there to the end of its episode, each shrunk by γλ per step, so λ = 0 is the one-step grade and λ = 1 the discounted return minus the critic's value. On CartPole the higher λ, the steadier: at λ = 0.95 and 1 every seed reaches a 475-step batch by update 30 and ends at 499 or 500, with more perfect batches than reward-to-go − V(s), while at λ = 0.5 three of five seeds fall back and end the run below 365, no better on average than the one-step grade. With the actor and the critic on one network, trained with one loss and one `backward()` at λ = 0.95, one combined step per batch still learns, more slowly: the last batches average 423 against 499.8. Giving the critic 19 extra steps of its own, as two networks did, moved the policy about 150 times as far as the actor's own step on the first update, through the body both heads read, and left four of five seeds at 11 to 26 steps. Twenty combined steps per batch helped for a batch or two and had every seed pushing the same way by the fifth update. Freezing the body and the policy head and fitting the value head alone gave the critic its extra steps without touching the policy: the value of the starting states rose from 86 to 98. Carrying on with the optimizer the network trained with, with gradients zeroed, moved 72% of the "frozen" body anyway and changed four of five greedy scores. Stepped through in nnviz, the first update's critic-only steps leave every policy-head weight where it was and still take the probability of one push from 0.575 to 0.995, and one fitting batch with gradients zeroed moves the frozen body though no gradient reaches it.
  *Checked against:* a hand-worked update, `F.cross_entropy`, and a scripted environment that pins down what gets recorded, with every update checked against the gradient of the loss on that batch alone; for actor-critic, hand-worked TD targets and grades, and a critic gradient that stops at its own target; for generalized advantage estimation, a hand-worked backward pass, the same sums written out term by term, and grades that restart where the clock cut an episode off. For one network, hand-worked losses and KLs, gradients that reach only their own head, and every training step checked against copies of the network. For freezing, gradients that never reach frozen weights, and an optimizer that holds only what still learns.
