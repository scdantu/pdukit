"""Predictive-decomposition criteria (pdukit.numerics.predictive)."""

import numpy as np
import pytest

from pdukit.numerics.predictive import (
    canonical_directions,
    cohesion_margin,
    composed_loss,
    edge_dimension,
    full_loss,
    heldout_correlations,
    lagged_covariances,
    operator_correlations,
    pair_scores,
)

N_RES, Q = 12, 3
BLOCKS = [list(range(0, 4)), list(range(4, 8)), list(range(8, 12))]
COLS = [list(range(i * Q, (i + 1) * Q)) for i in range(N_RES)]


def planted(frames=6000, seed=0, couple=0.8):
    """Three blocks of four residues, each driven by its own slow latent.

    Block 0 drives block 1 through one channel with a delay of 3 frames.
    The system (how features mix the latents) is fixed; ``seed`` changes
    only the trajectory, so two seeds are two replicas of one protein.
    """
    mix = np.random.default_rng(99).normal(size=(N_RES, Q, 2))
    rng = np.random.default_rng(seed)
    z = np.zeros((frames, 3, 2))
    e = rng.normal(size=z.shape) * np.sqrt(1 - 0.95 ** 2)
    for t in range(1, frames):
        z[t] = 0.95 * z[t - 1] + e[t]
    z[3:, 1, 0] += couple * z[:-3, 0, 0]
    X = np.zeros((frames, N_RES * Q))
    for b, members in enumerate(BLOCKS):
        for i in members:
            X[:, COLS[i]] = z[:, b, :] @ mix[i].T
    X += 0.5 * rng.normal(size=X.shape)
    return X


def split():
    """Two independent 'replicas': train and test covariance triples."""
    tr = lagged_covariances(planted(seed=1), [(0, 6000)], lag=2)[:3]
    te = lagged_covariances(planted(seed=2), [(0, 6000)], lag=2)[:3]
    return tr, te


def test_lagged_covariances_match_direct_computation():
    X = np.random.default_rng(3).normal(size=(500, 4))
    Cxx, Cyy, Cxy, n = lagged_covariances(X, [(0, 250), (250, 500)], 5)
    x = np.vstack([X[0:245], X[250:495]])
    y = np.vstack([X[5:250], X[255:500]])
    assert n == 490
    assert np.allclose(Cxy, np.cov(x.T, y.T, bias=True)[:4, 4:])
    assert np.allclose(Cxx, np.cov(x.T, bias=True))


def test_lag_longer_than_data_is_refused():
    with pytest.raises(ValueError, match="lagged pairs"):
        lagged_covariances(np.zeros((5, 2)), [(0, 5)], lag=10)


def test_heldout_on_the_training_data_gives_the_canonical_correlations():
    tr, _ = split()
    src, tgt = COLS[0], COLS[1]
    Cxx, Cyy, Cxy = tr
    A, B, s = canonical_directions(
        Cxx[np.ix_(src, src)], Cyy[np.ix_(tgt, tgt)], Cxy[np.ix_(src, tgt)],
        ridge=0.0)
    r = heldout_correlations(A, B, Cxx[np.ix_(src, src)],
                             Cyy[np.ix_(tgt, tgt)], Cxy[np.ix_(src, tgt)])
    assert np.allclose(np.abs(r), s, atol=1e-6)


def test_pair_scores_are_higher_inside_planted_blocks():
    tr, te = split()
    P, W = pair_scores(tr, te, COLS)
    inside = np.mean([W[i, j] for b in BLOCKS for i in b for j in b
                      if i != j])
    across = np.mean([W[i, j] for i in BLOCKS[0] for j in BLOCKS[2]])
    assert inside > 3 * across
    assert np.all(np.diag(W) == 0)
    assert P.shape == (N_RES, N_RES)


def test_cohesion_margin_separates_a_block_from_a_mixed_set():
    tr, te = split()
    _, W = pair_scores(tr, te, COLS)
    assert cohesion_margin(W, BLOCKS[2])[2] > 0.1
    assert cohesion_margin(W, [0, 4, 8, 11])[2] < 0


def test_edge_dimension_counts_directions_above_the_resolution():
    assert edge_dimension([0.9, 0.5, 0.1], 0.2) == pytest.approx(
        (1 - 0.04 / 0.81) + (1 - 0.04 / 0.25))
    assert edge_dimension([0.1, 0.05], 0.2) == 0.0
    assert edge_dimension([0.5], 0.5) == 0.0


def test_the_planted_channel_is_one_dimensional():
    tr, te = split()
    src = sum((COLS[i] for i in BLOCKS[0]), [])
    tgt = sum((COLS[i] for i in BLOCKS[1]), [])
    r = operator_correlations(tr, te, np.array(src), np.array(tgt))
    assert r[0] > 0.3 and edge_dimension(r, 0.3) < 1.5


def test_composed_predictor_is_close_to_the_full_one_on_the_true_blocks():
    tr, te = split()
    full = full_loss(tr, te)
    indep = composed_loss([[i] for i in range(N_RES)], COLS, tr, te, None)
    true = composed_loss(BLOCKS, COLS, tr, te, [1, 1, 1])
    mixed = composed_loss([[0, 4, 8, 11], [1, 5, 9, 10], [2, 3, 6, 7]],
                          COLS, tr, te, [1, 1, 1])
    # held out, the composed model may even beat the full map, which
    # over-fits D x D coefficients on finite data
    assert true < indep and true <= 1.02 * full
    assert (indep - true) / (indep - full) > 0.8      # recovers the gap
    assert true < mixed


def _fake_run(tmp_path, units):
    """A run folder and feature cache for the planted system."""
    import json

    run = tmp_path / "run"
    run.mkdir()
    (run / "results.json").write_text(json.dumps({
        "args": {"lag": 2},
        "incoming_ports": {"units": [{"core": u} for u in units]},
    }))
    a, b = planted(seed=1), planted(seed=2)
    feats = np.concatenate([a, b]).reshape(-1, N_RES, Q).astype(np.float32)
    adj = np.zeros((N_RES, N_RES), bool)
    for i in range(N_RES - 1):                 # a chain as contact graph
        adj[i, i + 1] = adj[i + 1, i] = True
    cache = tmp_path / "feats_test.npz"
    np.savez(cache, feats=feats, segments=np.array([[0, 6000],
                                                    [6000, 12000]]),
             adjacency=adj)
    return run, cache


def test_admissibility_tables_on_the_planted_blocks(tmp_path):
    from pdukit.analysis.admissibility import AdmissibilityCheck

    run, cache = _fake_run(tmp_path, BLOCKS)
    chk = AdmissibilityCheck(run, cache, etas=(0.1, 0.3), n_null=200,
                             n_control=5)
    paths, units, summary = chk.write(tmp_path / "t")
    assert all(p.is_file() for p in paths)
    assert len(units) == 3
    assert all(u["margin"] > 0 and u["p_random"] < 0.05 for u in units)
    # block 1 is driven by block 0 through one channel: a narrow interface
    assert units[1]["r_in_0.3"] < units[1]["d_0.3"]
    best = max(s["gap_recovered"] for s in summary)
    ctrl = max(s["control_gap_recovered"] for s in summary)
    assert best > 0.9 and best > ctrl


def test_admissibility_needs_two_replicas(tmp_path):
    from pdukit.analysis.admissibility import AdmissibilityCheck

    run, cache = _fake_run(tmp_path, BLOCKS)
    z = dict(np.load(cache))
    z["segments"] = np.array([[0, 12000]])
    np.savez(cache, **z)
    with pytest.raises(ValueError, match="two replicas"):
        AdmissibilityCheck(run, cache)


def test_feature_cache_reader_names_a_missing_file(tmp_path):
    from pdukit.io.features import FeatureCacheReader

    with pytest.raises(FileNotFoundError, match="feature cache"):
        FeatureCacheReader(tmp_path / "nope.npz")
