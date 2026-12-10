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


def lagged_sums(X, segments, lag, chunk=20000):
    """Raw lagged sums over the pairs inside each segment.

    Returns a dict with the frame sums ``sx``, ``sy``, the product sums
    ``xx``, ``yy``, ``xy`` and the pair count ``n``, so that covariances
    of several replica groups can be pooled afterwards
    (:func:`covariances_from_sums`).  Accumulated in float64.
    """
    D = X.shape[1]
    out = dict(sx=np.zeros(D), sy=np.zeros(D), xx=np.zeros((D, D)),
               yy=np.zeros((D, D)), xy=np.zeros((D, D)), n=0)
    for a, b in segments:
        for s in range(a, b - lag, chunk):
            e = min(s + chunk, b - lag)
            x = np.asarray(X[s:e], np.float64)
            y = np.asarray(X[s + lag:e + lag], np.float64)
            out["sx"] += x.sum(0)
            out["sy"] += y.sum(0)
            out["xx"] += x.T @ x
            out["yy"] += y.T @ y
            out["xy"] += x.T @ y
            out["n"] += e - s
    return out


def covariances_from_sums(*sums):
    """Pool lagged sums and return (Cxx, Cyy, Cxy, n, mean_x)."""
    tot = {k: sum(s[k] for s in sums) for k in sums[0]}
    n = tot["n"]
    if n < 2:
        raise ValueError(f"only {n} lagged pairs: lag too long")
    mx, my = tot["sx"] / n, tot["sy"] / n
    Cxx = tot["xx"] / n - np.outer(mx, mx)
    Cyy = tot["yy"] / n - np.outer(my, my)
    Cxy = tot["xy"] / n - np.outer(mx, my)
    return Cxx, Cyy, Cxy, n, mx


def lagged_covariances(X, segments, lag, chunk=20000):
    """Return (Cxx, Cyy, Cxy, n) over lagged pairs inside each segment.

    ``segments`` are (start, stop) frame ranges (replicas); pairs never
    cross a segment.  Present and future are each centred on their own
    mean over the pairs.  Accumulated in float64, in chunks of frames.
    """
    s = lagged_sums(X, segments, lag, chunk)
    if s["n"] < 2:
        raise ValueError(f"only {s['n']} lagged pairs: lag {lag} too long")
    return covariances_from_sums(s)[:4]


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


class RidgePath:
    """One least-squares map X G -> targets, at any ridge strength.

    The Gram matrix G'Cxx G is diagonalised once; ``map(ridge)`` then costs
    two small products.  ``ridge`` is relative to the mean diagonal of
    the Gram matrix, as in :func:`ridge_predictor`, which ``map`` matches.
    ``G=None`` means the identity (all D inputs).
    """

    def __init__(self, G, Cxx, Cxy_cols):
        """Diagonalise the Gram matrix of the inputs."""
        A = Cxx if G is None else G.T @ Cxx @ G
        A = 0.5 * (A + A.T)
        self.scale = max(float(np.trace(A)) / A.shape[0], 1e-12)
        self.w, V = np.linalg.eigh(A)
        b = Cxy_cols if G is None else G.T @ Cxy_cols
        self.GV = V if G is None else G @ V
        self.Vb = V.T @ b

    def map(self, ridge):
        """Return the D x t map at relative ridge ``ridge``."""
        den = np.maximum(self.w + ridge * self.scale, 1e-300)
        return self.GV @ (self.Vb / den[:, None])


def fourth_moment(X, segments, lag, mean, chunk=20000):
    """Sum over lagged present frames of ||x_t - mean||^4 (Ledoit-Wolf)."""
    s4 = 0.0
    for a, b in segments:
        for s in range(a, b - lag, chunk):
            e = min(s + chunk, b - lag)
            x = np.asarray(X[s:e], np.float64) - mean
            s4 += float(np.sum(np.einsum("ij,ij->i", x, x) ** 2))
    return s4


def ledoit_wolf(Cxx, n, s4):
    """Ledoit-Wolf shrinkage of a covariance towards a scaled identity.

    ``n`` frames and ``s4`` = sum ||x_t - mean||^4 (:func:`fourth_moment`).
    Returns (shrunk covariance, shrinkage delta in [0, 1]):
    delta mu I + (1 - delta) C, mu = tr C / D, delta = b2 / d2 with
    d2 = ||C - mu I||^2 and b2 = min(d2, (s4 - n ||C||^2) / n^2).
    Frames are treated as independent; correlated MD frames make the
    estimate of b2, and so delta, too small.
    """
    D = Cxx.shape[0]
    mu = float(np.trace(Cxx)) / D
    d2 = float(np.sum((Cxx - mu * np.eye(D)) ** 2))
    b2 = (s4 - n * float(np.sum(Cxx ** 2))) / n ** 2
    b2 = min(max(b2, 0.0), d2)
    delta = b2 / d2 if d2 > 0 else 1.0
    return delta * mu * np.eye(D) + (1.0 - delta) * Cxx, delta


class ComposedModel:
    """The composed predictor of a set of units, fitted on one fold.

    Each unit S predicts its own future from its own present plus the
    leading ``widths[k]`` canonical variates of its environment's present
    (environment -> unit directions fitted on ``train``, computed once up
    to ``max_width`` and truncated per resolution).  Residues in no unit
    predict themselves from their own present.  A residue in several
    units gets the mean of their predictions.
    """

    def __init__(self, units, cols, train, cca_ridge=1e-3, max_width=None):
        """Fit the environment -> unit canonical directions on ``train``."""
        Cxx, Cyy, Cxy = train
        self.train, self.cols = train, cols
        self.D, self.N = Cxx.shape[0], len(cols)
        self.units, self.sc, self.ec, self.cca = [], [], [], []
        covered = set()
        for S in units:
            S = sorted(set(int(i) for i in S))
            sc = np.concatenate([cols[i] for i in S])
            ec = np.setdiff1d(np.arange(self.D), sc)
            cca = None
            if (max_width is None or max_width > 0) and len(ec):
                cca = canonical_directions(
                    Cxx[np.ix_(ec, ec)], Cyy[np.ix_(sc, sc)],
                    Cxy[np.ix_(ec, sc)], cca_ridge, max_width)
            self.units.append(S)
            self.sc.append(sc)
            self.ec.append(ec)
            self.cca.append(cca)
            covered |= set(S)
        self.free = [i for i in range(self.N) if i not in covered]

    def heldout_sigmas(self, k, test):
        """Held-out environment -> unit canonical correlations of unit k."""
        if self.cca[k] is None:
            return np.zeros(0)
        A, B, _ = self.cca[k]
        sc, ec = self.sc[k], self.ec[k]
        Txx, Tyy, Txy = test
        r = heldout_correlations(A, B, Txx[np.ix_(ec, ec)],
                                 Tyy[np.ix_(sc, sc)], Txy[np.ix_(ec, sc)])
        return np.sort(np.abs(r))[::-1]

    def paths(self, widths, Cxx_fit=None):
        """Ridge paths of every piece: [(target columns, RidgePath)]."""
        Cxx, _, Cxy = self.train
        Cfit = Cxx if Cxx_fit is None else Cxx_fit
        out = []
        for k, sc in enumerate(self.sc):
            parts = [np.eye(self.D)[:, sc]]
            w = int(round(widths[k])) if widths is not None else 0
            if w > 0 and self.cca[k] is not None:
                A = self.cca[k][0][:, :w]
                Gz = np.zeros((self.D, A.shape[1]))
                Gz[self.ec[k]] = A
                parts.append(Gz)
            out.append((sc, RidgePath(np.hstack(parts), Cfit, Cxy[:, sc])))
        for i in self.free:
            c = np.asarray(self.cols[i])
            out.append((c, RidgePath(np.eye(self.D)[:, c], Cfit,
                                     Cxy[:, c])))
        return out

    def losses(self, widths, test, ridges, Cxx_fit=None, paths=None):
        """Held-out loss at each ridge in ``ridges`` (an array)."""
        paths = paths or self.paths(widths, Cxx_fit)
        hits = np.zeros(self.D)
        for c, _ in paths:
            hits[c] += 1
        out = []
        for ridge in ridges:
            K = np.zeros((self.D, self.D))
            for c, p in paths:
                K[:, c] += p.map(ridge)
            K /= np.maximum(hits, 1)[None, :]
            out.append(predictor_loss(K, *test))
        return np.array(out)


def composed_loss(units, cols, train, test, widths, ridge=1e-3):
    """Held-out loss of the composed predictor (see :class:`ComposedModel`).

    The same ``ridge`` regularises the canonical directions and the
    least-squares maps.  Returns the total held-out squared error.
    """
    mw = 0 if widths is None else max([int(round(w)) for w in widths] + [0])
    model = ComposedModel(units, cols, train, ridge, max_width=mw)
    return float(model.losses(widths, test, [ridge])[0])


def full_losses(train, test, ridges, Cxx_fit=None):
    """Held-out losses of the full-state predictor at each ridge."""
    Cxx, _, Cxy = train
    p = RidgePath(None, Cxx if Cxx_fit is None else Cxx_fit, Cxy)
    return np.array([predictor_loss(p.map(r), *test) for r in ridges])


def full_loss(train, test, ridge=1e-3):
    """Held-out loss of the full-state linear predictor (the reference)."""
    Cxx, _, Cxy = train
    D = Cxx.shape[0]
    K = ridge_predictor(np.eye(D), Cxx, Cxy, ridge)
    return predictor_loss(K, *test)
