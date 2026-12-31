"""Generalized advantage estimation (GAE): grade every push with the TD errors from there to the end
of its episode, each one shrunk by (gamma * lam) per step, so one number, lam, slides the grade from
the one-step TD error (lam = 0) to the discounted return minus V(s) (lam = 1). Contract in
test_gae.py's docstring.

    uv run pytest rl/policy_gradient/test_gae.py -k episode_ends
    uv run pytest rl/policy_gradient/test_gae.py -k gae_
    uv run pytest rl/policy_gradient/test_gae.py -k train
"""
import torch


def episode_ends(episodes):
    """True at the last row of every episode, however it ended; False everywhere else.

    episodes: a list of one or more Transitions, one per episode, in play order.
    Returns an (N,) bool tensor over the same rows torch.cat gives field by field.
    Only each episode's length is read, never its terminated flags, so an episode the
    clock cut off is marked too.
    """
    ends = []
    for episode in episodes:
        mark = torch.zeros(len(episode.actions), dtype=torch.bool)
        mark[-1] = True
        ends.append(mark)
    return torch.cat(ends)

def gae(deltas, ends, gamma, lam):
    """Grades every row with the TD errors from there to the end of its episode, each one
    shrunk by gamma * lam per step.

    deltas: (N,) float tensor, one TD error per row, episodes back to back.
    ends:   (N,) bool tensor, True at the last row of each episode (see episode_ends).
    Returns an (N,) tensor of grades, the same dtype as deltas, with nothing recorded for
    autograd. lam = 0 gives back the deltas; lam = 1 gives the discounted return minus V(s).

    One pass from the last row to the first, carrying a running total: emptied at every
    episode's last row, shrunk by gamma * lam at each step back, then topped up with that
    row's own TD error. Raises ValueError if deltas and ends differ in length, or if the
    last row doesn't end an episode.
    """
    if len(deltas) != len(ends):
        raise ValueError(f"deltas has {len(deltas)} rows but ends has {len(ends)}")
    if len(deltas) == 0:
        return deltas.detach().clone()
    if not ends[-1]:
        raise ValueError("the last row must end an episode: every episode has to be finished")

    d, e = deltas.tolist(), ends.tolist()  # plain Python numbers: quick to loop over, no autograd
    grades = [0.0] * len(d)
    running = 0.0
    for t in reversed(range(len(d))):
        if e[t]:
            running = 0.0  # a new episode starts after this row: nothing from it belongs here
        running = d[t] + gamma * lam * running
        grades[t] = running
    return torch.tensor(grades, dtype=deltas.dtype)  # a new tensor, so the inputs stay as they were