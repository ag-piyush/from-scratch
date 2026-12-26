"""DAgger: let the copy play, ask the expert what it would have done at every step the copy reached,
add those steps to everything trained on so far, and train a fresh copy on the lot. Contract in
test_dagger.py's docstring.

    uv run pytest rl/behaviour_cloning/test_dagger.py -k aggregate          # aggregate
    uv run pytest rl/behaviour_cloning/test_dagger.py -k "not aggregate"    # Round and dagger
"""

from typing import NamedTuple

from torch import nn
import torch

import rl.behaviour_cloning.bc as bc

def aggregate(old, new):
    """Combine two Demos into one: old's rows, then new's. new's episodes are renumbered to carry on
    after old's, and returns is old's list followed by new's."""
    offset = len(old.returns)  # one return per episode, so this counts old's episodes, even when it has no rows
    return bc.Demos(
        obs=torch.cat([old.obs, new.obs], dim=0),
        actions=torch.cat([old.actions, new.actions], dim=0),
        episode=torch.cat([old.episode, new.episode + offset], dim=0),
        returns=old.returns + new.returns,
    )

class Round(NamedTuple):
    """One round of DAgger: the copy trained in that round, and everything it was trained on."""

    net: nn.Module  # the copy trained this round (round 0: plain behaviour cloning on the demos)
    data: bc.Demos  # all it trained on: the demos, then every round's labelled steps up to this one


def dagger(env, expert, demos, fit, rounds, episodes, seed):
    """DAgger. Round 0 trains a copy on demos (plain behaviour cloning). Each later round lets the
    latest copy play `episodes` episodes, has the expert label every step it played, adds those
    steps after everything trained on so far, and trains a fresh copy on the lot. Returns every
    round's Round, rounds + 1 in all."""
    data = demos
    net = fit(data) #dagger never trains anything itself. Whenever it needs a copy trained on some data, it calls fit(data)
    out = [Round(net, data)]
    for r in range(rounds):
        played = bc.rollout(env, bc.greedy(net), episodes, seed=seed + r)  # the copy picks every action
        labelled = bc.relabel(expert, played)                              # the expert only answers
        data = aggregate(data, labelled)                                   # keep everything so far
        net = fit(data)                                                    # a fresh copy on all of it
        out.append(Round(net, data))
    return out