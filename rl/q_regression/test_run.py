"""Tests for the run script's recorder: watching a run must not change it.

Covers rl/q_regression/run.py (given): fit, Recorder

    uv run pytest rl/q_regression/test_run.py

These pass once data.py and train.py do.
"""

import torch

from rl.q_regression.run import fit


def test_recording_changes_nothing():
    _, plain, _ = fit(seed=1, epochs=3)
    steps = []
    net, watched, _ = fit(seed=1, epochs=3, on_step=lambda *a: steps.append(a))
    assert plain == watched
    net_plain, _, _ = fit(seed=1, epochs=3)
    for a, b in zip(net_plain.state_dict().values(), net.state_dict().values()):
        assert torch.equal(a, b)


def test_recorder_sees_every_update_and_every_state_once_per_epoch():
    steps = []
    fit(seed=0, epochs=2, batch_size=8, on_step=lambda e, k, b, q: steps.append((e, k, b, q)))
    assert [(e, k) for e, k, _, _ in steps] == [(e, k) for e in (1, 2) for k in range(5)]
    for epoch in (1, 2):
        seen = [s for e, _, b, _ in steps if e == epoch for s in b]
        assert sorted(seen) == list(range(37))
    assert steps[-1][3].shape == (37, 4)


def test_recorded_q_is_the_network_after_the_update():
    steps = []
    net, _, _ = fit(seed=0, epochs=1, on_step=lambda e, k, b, q: steps.append(q))
    with torch.no_grad():
        torch.testing.assert_close(steps[-1], net(torch.eye(48)[:37]))
