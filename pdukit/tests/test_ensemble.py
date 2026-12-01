"""Co-membership over repeats and its variance (pdukit.numerics.ensemble)."""

import numpy as np
import pytest

from pdukit.numerics.ensemble import (
    comembership,
    decompose,
    partner_stability,
    permutation_floor,
    stack_repeats,
    verdicts,
)


def test_comembership_pairs_within_a_core():
    C, assigned = comembership([[0, 1, 2], [3, 4]], 6)
    assert C[0, 1] and C[1, 2] and C[3, 4]
    assert not C[2, 3] and not C[0, 5]
    assert not C[0, 0]                       # no self pairs
    assert assigned.tolist() == [True] * 5 + [False]


def test_shared_residue_joins_both_units():
    C, assigned = comembership([[0, 1], [1, 2]], 3)
    assert C[0, 1] and C[1, 2] and not C[0, 2]
    assert assigned.all()


def test_unassigned_is_missing_not_zero():
    # residue 2 is in no core in the second repeat: that pair is not
    # evidence of "not together", it is no evidence at all
    mean, valid, assigned = stack_repeats([[[0, 1, 2]], [[0, 1]]], 3)
    assert valid[0, 1] == 2 and mean[0, 1] == 1.0
    assert valid[0, 2] == 1 and mean[0, 2] == 1.0
    assert not assigned[1, 2]


def test_pair_never_seen_together_is_nan_not_zero():
    mean, valid, _ = stack_repeats([[[0, 1]], [[0, 1]]], 3)
    assert valid[0, 2] == 0 and np.isnan(mean[0, 2])


def test_partner_stability_same_company_every_time():
    st = partner_stability([[[0, 1, 2]]] * 3, 4)
    assert st[0] == pytest.approx(1.0)
    assert np.isnan(st[3])                   # never assigned


def test_partner_stability_drops_when_partners_change():
    st = partner_stability([[[0, 1]], [[0, 2]]], 3)
    assert st[0] == pytest.approx(0.0)


def _grid(values, n_seed=4):
    """(1, lags, groups, seeds) from a lag x group table of probabilities."""
    rng = np.random.default_rng(0)
    v = np.asarray(values, dtype=float)
    X = (rng.random((1, *v.shape, n_seed)) < v[None, :, :, None]).astype(float)
    return X, np.ones_like(X, dtype=bool)


def test_decompose_puts_a_pure_lag_effect_in_the_lag_term():
    X, V = _grid([[1.0, 1.0], [0.0, 0.0]])          # together only at lag 0
    s = decompose(X, V)
    assert s["ss_tau"][0] > 0
    assert s["ss_group"][0] == pytest.approx(0.0, abs=1e-9)
    assert s["ss_seed"][0] == pytest.approx(0.0, abs=1e-9)


def test_decompose_puts_a_pure_group_effect_in_the_group_term():
    X, V = _grid([[1.0, 0.0], [1.0, 0.0]])          # one group says yes
    s = decompose(X, V)
    assert s["ss_group"][0] > 0
    assert s["ss_tau"][0] == pytest.approx(0.0, abs=1e-9)


def test_decompose_puts_coin_flips_in_the_seed_term():
    rng = np.random.default_rng(1)
    X = (rng.random((1, 3, 2, 40)) < 0.5).astype(float)
    V = np.ones_like(X, dtype=bool)
    s = decompose(X, V)
    assert s["ss_seed"][0] > 3 * s["ss_tau"][0]


def test_decompose_ignores_invalid_observations():
    X, V = _grid([[1.0, 1.0], [1.0, 1.0]])
    V = V.copy()
    V[0, 0, 0, :] = False                            # a whole cell missing
    s = decompose(X, V)
    assert np.isfinite(s["mean"][0]) and s["n_valid"][0] == V.sum()


def test_decompose_marks_a_pair_with_nothing_valid():
    X, V = _grid([[1.0]])
    s = decompose(X, np.zeros_like(V))
    assert np.isnan(s["ss_tau"][0]) and np.isnan(s["mean"][0])


def test_decompose_shapes_hold_when_lags_and_groups_differ():
    rng = np.random.default_rng(7)
    X = (rng.random((5, 4, 2, 6)) < 0.5).astype(float)
    V = np.ones_like(X, dtype=bool)
    s = decompose(X, V)
    assert s["ss_tau"].shape == (5,)
    total = s["ss_tau"] + s["ss_group"] + s["ss_inter"] + s["ss_seed"]
    assert np.allclose(total, s["ss_total"])


def test_permutation_floor_is_above_a_shuffled_lag_effect():
    rng = np.random.default_rng(2)
    X = (rng.random((5, 4, 2, 10)) < 0.5).astype(float)
    V = np.ones_like(X, dtype=bool)
    floor = permutation_floor(X, V, n_perm=50, seed=3)
    s = decompose(X, V)
    assert (floor >= 0).all()
    assert (s["ss_tau"] <= floor).mean() >= 0.6      # noise rarely passes


def test_real_lag_effect_beats_the_floor():
    X, V = _grid([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]], n_seed=10)
    floor = permutation_floor(X, V, n_perm=100, seed=4)
    assert decompose(X, V)["ss_tau"][0] > floor[0]


def test_verdicts_name_pinned_adaptive_and_unconverged():
    pinned, V1 = _grid([[1.0, 1.0], [1.0, 1.0]], n_seed=8)
    adaptive, V2 = _grid([[1.0, 1.0], [0.0, 0.0]], n_seed=8)
    X = np.concatenate([pinned, adaptive])
    V = np.concatenate([V1, V2])
    s = decompose(X, V)
    floor = permutation_floor(X, V, n_perm=100, seed=5)
    names, share_tau, noise = verdicts(s, floor, V.mean(axis=(1, 2, 3)))
    assert names[0] == "pinned"
    assert names[1] == "adaptive"
    assert share_tau[1] > share_tau[0]
    assert noise.shape == names.shape


def test_verdict_is_undecided_without_enough_valid_repeats():
    X, V = _grid([[1.0, 1.0], [1.0, 1.0]])
    V = V.copy()
    V[:] = False
    V[0, 0, 0, 0] = True
    s = decompose(X, V)
    names, _, _ = verdicts(s, np.zeros(1), V.mean(axis=(1, 2, 3)))
    assert names[0] == "undecided"


def test_group_scale_raises_the_noise_a_verdict_is_judged_against():
    """Overlapping jackknife groups differ less than independent ones.

    The raw group term therefore understates the sampling variance of
    the whole data set; ``group_scale`` is the factor that restores it.
    The reported shares are untouched, only the noise the verdict is
    compared against.
    """
    # together at one group, rarely at the other: a real group effect
    X, V = _grid([[0.9, 0.3], [0.9, 0.3]], n_seed=20)
    s = decompose(X, V)
    floor = permutation_floor(X, V, n_perm=50, seed=6)
    frac = V.mean(axis=(1, 2, 3))
    _, share_raw, noise_raw = verdicts(s, floor, frac)
    _, share_4, noise_4 = verdicts(s, floor, frac, group_scale=4.0)
    assert noise_4[0] == pytest.approx(
        noise_raw[0] + 3 * s["ss_group"][0] / s["ss_total"][0]
    )
    assert share_4[0] == share_raw[0]        # the shares do not move
