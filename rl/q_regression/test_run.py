"""Tests for the run script: watching a run must not change it, a split keeps its sides apart, and
the sanity checks report what they should, and keep_best ends on the best epoch's weights.

Covers rl/q_regression/run.py: fit, Recorder, check

    uv run pytest rl/q_regression/test_run.py
"""

import torch

import pytest

from rl.q_regression.run import check, fit


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_recording_changes_nothing():
    plain = fit(seed=1, epochs=3)
    steps = []
    watched = fit(seed=1, epochs=3, on_step=lambda *a: steps.append(a))
    assert plain.losses == watched.losses
    assert same_weights(plain.net, watched.net)


def test_recording_changes_nothing_with_a_split():
    plain = fit(seed=1, epochs=3, n_val=7, kind="coords")
    watched = fit(seed=1, epochs=3, n_val=7, kind="coords", on_step=lambda *a: None)
    assert plain.losses == watched.losses and plain.val_losses == watched.val_losses
    assert same_weights(plain.net, watched.net)


def test_recorder_sees_every_update_and_every_state_once_per_epoch():
    steps = []
    fit(seed=0, epochs=2, batch_size=8, on_step=lambda e, k, b, q: steps.append((e, k, b, q)))
    assert [(e, k) for e, k, _, _ in steps] == [(e, k) for e in (1, 2) for k in range(5)]
    for epoch in (1, 2):
        seen = [s for e, _, b, _ in steps if e == epoch for s in b]
        assert sorted(seen) == list(range(37))
    assert steps[-1][3].shape == (37, 4)


def test_held_out_states_never_reach_a_batch():
    steps = []
    run = fit(seed=0, epochs=2, n_val=7, kind="coords", on_step=lambda e, k, b, q: steps.append((e, b)))
    assert len(run.val_states) == 7 and len(run.val_losses) == 2
    for epoch in (1, 2):
        seen = [s for e, b in steps if e == epoch for s in b]
        assert sorted(seen) == run.train_states


def test_recorded_q_is_the_network_after_the_update():
    steps = []
    run = fit(seed=0, epochs=1, on_step=lambda e, k, b, q: steps.append(q))
    with torch.no_grad():
        torch.testing.assert_close(steps[-1], run.net(torch.eye(48)[:37]))


def test_check_passes_on_a_working_setup():
    for kind, n_val in (("one_hot", 0), ("coords", 7)):
        c = check(seed=0, n_val=n_val, kind=kind)
        assert abs(c["start"] - c["zero"]) < 0.05 * c["zero"]
        assert c["overfit_last"] < c["overfit_first"] / 1000


def test_check_leaves_the_run_unchanged():
    before = fit(seed=2, epochs=2)
    check(seed=2)
    after = fit(seed=2, epochs=2)
    assert before.losses == after.losses


def test_keep_best_ends_on_the_lowest_validation_loss():
    run = fit(seed=1, epochs=150, n_val=7, kind="coords", keep_best=True)
    lowest = min(range(len(run.val_losses)), key=run.val_losses.__getitem__)
    assert run.best_epoch == lowest + 1 and run.best_val == run.val_losses[lowest]
    assert abs(run.restored_val - run.best_val) < 1e-6
    assert run.best_epoch < 150 and run.val_losses[-1] > run.best_val


def test_keep_best_needs_a_split():
    with pytest.raises(ValueError):
        fit(seed=0, epochs=1, keep_best=True)
