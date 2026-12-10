"""Predictive decomposition criteria (Thakre's formulation, Dec 2026).

A partition of residues into units is judged by three requirements:

P1  cohesion   residues of a unit predict each other's futures better than
               they predict, or are predicted by, residues outside it;
P2  interface  what crosses a unit's boundary needs few dynamical
               directions compared with the unit's own dynamics;
P3  global     the units, composed through their interfaces, predict the
               whole protein nearly as well as the full-state predictor.

Everything here works from lagged covariance matrices of the stacked
residue features, so one pass over the trajectory serves every pair, unit
and predictor.  Canonical directions are fitted on one set of replicas and
their correlations measured on another (held out), as the formulation asks.

Notation: ``X`` is (frames, D) with D = residues x K features per residue;
``cols[i]`` are residue i's columns.  A covariance triple is
(Cxx, Cyy, Cxy): present, future, present-to-future, each D x D.
"""

from __future__ import annotations

import numpy as np


def lagged_covariances(X, segments, lag, chunk=20000):
    """Return (Cxx, Cyy, Cxy, n) over lagged pairs inside each segment.

    ``segments`` are (start, stop) frame ranges (replicas); pairs never
    cross a segment.  Present and future are each centred on their own
    mean over the pairs.  Accumulated in float64, in chunks of frames.
    """
    D = X.shape[1]
    sx, sy = np.zeros(D), np.zeros(D)
    xx, yy, xy = (np.zeros((D, D)) for _ in range(3))
    n = 0
    for a, b in segments:
        for s in range(a, b - lag, chunk):
            e = min(s + chunk, b - lag)
            x = np.asarray(X[s:e], np.float64)
            y = np.asarray(X[s + lag:e + lag], np.float64)
            sx += x.sum(0)
            sy += y.sum(0)
            xx += x.T @ x
            yy += y.T @ y
            xy += x.T @ y
            n += e - s
    if n < 2:
        raise ValueError(f"only {n} lagged pairs: lag {lag} too long")
    mx, my = sx / n, sy / n
    Cxx = xx / n - np.outer(mx, mx)
    Cyy = yy / n - np.outer(my, my)
    Cxy = xy / n - np.outer(mx, my)
    return Cxx, Cyy, Cxy, n


def _ridge(C, ridge):
    """C plus ``ridge`` x mean diagonal on the diagonal."""
    d = C.shape[0]
    return C + ridge * max(float(np.trace(C)) / d, 1e-12) * np.eye(d)


def inv_sqrt(C, ridge=1e-3):
    """Symmetric inverse square root of a ridge-regularised covariance."""
    w, V = np.linalg.eigh(_ridge(C, ridge))
    w = np.maximum(w, 1e-300)
    return (V / np.sqrt(w)) @ V.T


def canonical_directions(Cxx, Cyy, Cxy, ridge=1e-3, m=None):
    """Train canonical directions (A, B) and in-sample correlations.

    Columns of A and B are the source and target directions, ordered by
    decreasing canonical correlation; at most ``m`` are kept.
    """
    Wx, Wy = inv_sqrt(Cxx, ridge), inv_sqrt(Cyy, ridge)
    U, s, Vt = np.linalg.svd(Wx @ Cxy @ Wy, full_matrices=False)
    k = len(s) if m is None else min(int(m), len(s))
    return Wx @ U[:, :k], Wy @ Vt[:k].T, s[:k]


def heldout_correlations(A, B, Cxx, Cyy, Cxy):
    """Correlations of fixed canonical variates on held-out covariances.

    For each direction pair (a, b): a'Cxy b / sqrt(a'Cxx a  b'Cyy b).
    Values near zero mean a training direction did not generalise.
    """
    num = np.einsum("ik,ij,jk->k", A, Cxy, B)
    va = np.einsum("ik,ij,jk->k", A, Cxx, A)
    vb = np.einsum("ik,ij,jk->k", B, Cyy, B)
    den = np.sqrt(np.maximum(va * vb, 1e-300))
    return num / den


def operator_correlations(train, test, src, tgt, ridge=1e-3, m=None):
    """Held-out canonical correlations of the operator src(t) -> tgt(t+lag).

    ``train`` and ``test`` are covariance triples; ``src`` and ``tgt`` are
    column index arrays.  Returned sorted, largest absolute value first.
    """
    Cxx, Cyy, Cxy = train
    A, B, _ = canonical_directions(
        Cxx[np.ix_(src, src)], Cyy[np.ix_(tgt, tgt)],
        Cxy[np.ix_(src, tgt)], ridge, m,
    )
    Txx, Tyy, Txy = test
    r = heldout_correlations(
        A, B, Txx[np.ix_(src, src)], Tyy[np.ix_(tgt, tgt)],
        Txy[np.ix_(src, tgt)],
    )
    return np.sort(np.abs(r))[::-1]


def pair_scores(train, test, cols, ridge=1e-3, progress=None):
    """Directed held-out pair scores P[i, j] and the symmetric W.

    P[i, j] = sum of squared held-out canonical correlations between
    residue i's present and residue j's future.  W = (P + P') / 2 with a
    zero diagonal.  Residues with the same number of features are
    processed in one batch.  ``progress(i, N)`` is called after each row.
    """
    N = len(cols)
    q = len(cols[0])
    if any(len(c) != q for c in cols):
        raise ValueError("every residue needs the same number of features")
    idx = np.asarray(cols)
    Cxx, Cyy, Cxy = train
    Txx, Tyy, Txy = test
    Wx = np.stack([inv_sqrt(Cxx[np.ix_(c, c)], ridge) for c in idx])
    Wy = np.stack([inv_sqrt(Cyy[np.ix_(c, c)], ridge) for c in idx])
    tyy = np.stack([Tyy[np.ix_(c, c)] for c in idx])
    P = np.zeros((N, N))
    for i in range(N):
        blk = Cxy[np.ix_(idx[i], idx.ravel())].reshape(q, N, q)
        M = np.einsum("ab,bjc,jcd->jad", Wx[i], blk, Wy)
        U, _, Vt = np.linalg.svd(M)
        A = np.einsum("ab,jbk->jak", Wx[i], U)           # (N, q, q)
        B = np.einsum("jab,jkb->jak", Wy, Vt)             # (N, q, q)
        txy = Txy[np.ix_(idx[i], idx.ravel())].reshape(q, N, q)
        num = np.einsum("jak,ajb,jbk->jk", A, txy, B)
        txx = Txx[np.ix_(idx[i], idx[i])]
        va = np.einsum("jak,ab,jbk->jk", A, txx, A)
        vb = np.einsum("jak,jab,jbk->jk", B, tyy, B)
        r = num / np.sqrt(np.maximum(va * vb, 1e-300))
        P[i] = (r ** 2).sum(1)
        if progress is not None:
            progress(i + 1, N)
    W = 0.5 * (P + P.T)
    np.fill_diagonal(W, 0.0)
    return P, W


def cohesion_margin(W, S):
    """Return (C_in, C_out, margin) for residue set S (RMS pair scores).

    C_in is the root-mean-square W over ordered pairs inside S, C_out over
    pairs joining S to the rest; the margin is C_in - C_out.
    """
    S = np.asarray(sorted(set(int(x) for x in S)))
    N = W.shape[0]
    E = np.setdiff1d(np.arange(N), S)
    s, e = len(S), len(E)
    if s < 2 or e < 1:
        return float("nan"), float("nan"), float("nan")
    cin = float(np.sqrt((W[np.ix_(S, S)] ** 2).sum() / (s * (s - 1))))
    cout = float(np.sqrt((W[np.ix_(S, E)] ** 2).sum() / (s * e)))
    return cin, cout, cin - cout


def edge_dimension(sigmas, eta):
    """nu_eta = sum_k (1 - eta^2 / sigma_k^2)_+ over |sigma_k| > eta."""
    s = np.abs(np.asarray(sigmas, float))
    s = s[s > eta]
    return float(np.sum(1.0 - eta ** 2 / s ** 2))


def predictor_loss(K, Cxx, Cyy, Cxy):
    """Mean squared error of the linear prediction Yhat = X K.

    Read off covariances: E||y - x K||^2 = tr Cyy - 2 tr(K'Cxy) +
    tr(K'Cxx K), so held-out loss needs no second pass over the frames.
    """
    return float(np.trace(Cyy) - 2.0 * np.sum(K * Cxy)
                 + np.sum(K * (Cxx @ K)))


def ridge_predictor(G, Cxx, Cxy_cols, ridge=1e-3):
    """Least-squares map from inputs X G to the target columns.

    ``G`` (D x p) builds the inputs from the full present state;
    ``Cxy_cols`` (D x t) is the present-to-future covariance of the
    targets.  Returns the D x t matrix K = G (G'Cxx G)^-1 G'Cxy, so the
    prediction is X K and its loss can be read off covariances.
    """
    A = _ridge(G.T @ Cxx @ G, ridge)
    return G @ np.linalg.solve(A, G.T @ Cxy_cols)


def composed_loss(units, cols, train, test, widths, ridge=1e-3):
    """Held-out loss of the composed predictor, and of its pieces.

    Each unit S predicts its own future from its own present plus the
    leading ``widths[k]`` canonical variates of its environment's present
    (fitted on ``train``).  Residues in no unit predict themselves from
    their own present.  A residue in several units gets the mean of their
    predictions.  Returns the total held-out squared error.
    """
    Cxx, Cyy, Cxy = train
    D = Cxx.shape[0]
    N = len(cols)
    K = np.zeros((D, D))
    hits = np.zeros(D)
    covered = set()
    for k, S in enumerate(units):
        S = sorted(set(int(i) for i in S))
        sc = np.concatenate([cols[i] for i in S])
        ec = np.setdiff1d(np.arange(D), sc)
        parts = [np.eye(D)[:, sc]]
        w = int(round(widths[k])) if widths is not None else 0
        if w > 0 and len(ec):
            A, _, _ = canonical_directions(
                Cxx[np.ix_(ec, ec)], Cyy[np.ix_(sc, sc)],
                Cxy[np.ix_(ec, sc)], ridge, w,
            )
            Gz = np.zeros((D, A.shape[1]))
            Gz[ec] = A
            parts.append(Gz)
        G = np.hstack(parts)
        K[:, sc] += ridge_predictor(G, Cxx, Cxy[:, sc], ridge)
        hits[sc] += 1
        covered |= set(int(i) for i in S)
    for i in range(N):
        if i in covered:
            continue
        c = np.asarray(cols[i])
        G = np.eye(D)[:, c]
        K[:, c] += ridge_predictor(G, Cxx, Cxy[:, c], ridge)
        hits[c] += 1
    K /= np.maximum(hits, 1)[None, :]
    return predictor_loss(K, *test)


def full_loss(train, test, ridge=1e-3):
    """Held-out loss of the full-state linear predictor (the reference)."""
    Cxx, Cyy, Cxy = train
    D = Cxx.shape[0]
    K = ridge_predictor(np.eye(D), Cxx, Cxy, ridge)
    return predictor_loss(K, *test)
