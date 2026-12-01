"""Co-membership over repeated runs, and its variance over lag and data.

One run gives one partition.  Repeating the search with different growth
seeds, on different groups of replicas, at different lag times gives a
*field*: for every residue pair, the fraction of repeats in which the two
residues sit in the same unit core,

    C_ij(tau, c, s)  in  {0, 1},

with ``tau`` the lag, ``c`` the group of replicas and ``s`` the seed.
``decompose`` splits the variance of each pair the way a two-factor
analysis of variance with replicates does::

    C_ij = mu + a(tau) + b(c) + (ab)(tau, c) + eps(seed)

``a`` is the physics (membership really changes with timescale), ``b`` is
sampling, and ``eps`` is the randomness of the search itself.  The shares
are descriptive: C is a proportion, not a normal variable, so the floor
for "is ``a`` real?" comes from ``permutation_floor`` (shuffling the lag
labels within each seed), never from an F distribution.

A residue that belongs to no core is *unassigned*, which is not the same
as "not together": pairs involving it are missing observations, counted
in ``n_valid``, not zeros.
"""

from __future__ import annotations

import warnings

import numpy as np

CLASSES = ("core", "shared", "port", "bridge", "loose")
ASSIGNED_CLASSES = ("core", "shared")


def comembership(cores, n_res):
    """Return (C, assigned) for one repeat from its unit cores.

    ``C[i, j]`` is True when residues i and j share at least one core, so
    residues shared by two units need no label.  ``assigned[i]`` is True
    when residue i is in any core.
    """
    C = np.zeros((n_res, n_res), dtype=bool)
    assigned = np.zeros(n_res, dtype=bool)
    for core in cores:
        idx = np.asarray(sorted(set(int(r) for r in core)), dtype=int)
        if idx.size == 0:
            continue
        C[np.ix_(idx, idx)] = True
        assigned[idx] = True
    np.fill_diagonal(C, False)
    return C, assigned


def stack_repeats(repeat_cores, n_res):
    """Mean co-membership over repeats, and how many repeats counted.

    Returns ``(mean, n_valid, assigned)``: ``mean[i, j]`` averages only
    over the repeats in which both residues were assigned, ``n_valid``
    counts them, and ``assigned`` is (repeats, residues).
    """
    R = len(repeat_cores)
    total = np.zeros((n_res, n_res), dtype=np.int32)
    valid = np.zeros((n_res, n_res), dtype=np.int32)
    assigned = np.zeros((R, n_res), dtype=bool)
    for r, cores in enumerate(repeat_cores):
        C, a = comembership(cores, n_res)
        assigned[r] = a
        both = np.outer(a, a)
        np.fill_diagonal(both, False)
        valid += both
        total += (C & both).astype(np.int32)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(valid > 0, total / np.maximum(valid, 1), np.nan)
    return mean.astype(np.float32), valid, assigned


def partner_stability(repeat_cores, n_res):
    """Mean Jaccard of each residue's partner set between repeat pairs.

    Label-free: the partners of residue i are the residues sharing a core
    with it.  1 means the same company every time, 0 never the same.  A
    residue unassigned in a repeat contributes no comparison; residues
    assigned in fewer than two repeats get NaN.
    """
    sets, seen = [], np.zeros(n_res, dtype=int)
    for cores in repeat_cores:
        C, a = comembership(cores, n_res)
        sets.append((C, a))
        seen += a
    out = np.full(n_res, np.nan)
    for i in range(n_res):
        vals = []
        for x in range(len(sets)):
            if not sets[x][1][i]:
                continue
            for y in range(x + 1, len(sets)):
                if not sets[y][1][i]:
                    continue
                u = sets[x][0][i] | sets[y][0][i]
                if not u.any():
                    vals.append(1.0)
                    continue
                vals.append(
                    float((sets[x][0][i] & sets[y][0][i]).sum() / u.sum())
                )
        if vals:
            out[i] = float(np.mean(vals))
    return out


def _cell_means(X, valid):
    """Mean over the seed axis of X (pairs, tau, groups, seeds)."""
    n = valid.sum(axis=3)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, (X * valid).sum(axis=3) / np.maximum(n, 1), np.nan)
    return m, n


def decompose(X, valid):
    """Variance shares of C over lag, data group and seed.

    ``X`` is (pairs, lags, groups, seeds) with 0/1 co-membership and
    ``valid`` the same shape, True where both residues were assigned.
    Returns a dict of (pairs,) arrays: ``ss_tau``, ``ss_group``,
    ``ss_inter``, ``ss_seed``, ``ss_total`` (sums of squares),
    ``mean`` and ``n_valid``.  Pairs with no complete lag or group are
    NaN.  Unbalanced cells are handled by working from cell means, so the
    shares are descriptive, not a balanced-design F test.
    """
    X = np.asarray(X, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    cell, n_cell = _cell_means(X, valid)              # (P, T, G)
    ok = np.isfinite(cell)
    n_ok = ok.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(n_ok > 0,
                      np.nansum(np.where(ok, cell, 0), axis=(1, 2))
                      / np.maximum(n_ok, 1), np.nan)
        tau_n = ok.sum(axis=2)
        tau_m = np.where(
            tau_n > 0,
            np.nansum(np.where(ok, cell, 0), axis=2) / np.maximum(tau_n, 1),
            np.nan,
        )                                             # (P, T)
        grp_n = ok.sum(axis=1)
        grp_m = np.where(
            grp_n > 0,
            np.nansum(np.where(ok, cell, 0), axis=1) / np.maximum(grp_n, 1),
            np.nan,
        )                                             # (P, G)
    a = tau_m - mu[:, None]
    b = grp_m - mu[:, None]
    inter = (
        cell - mu[:, None, None] - a[:, :, None] - b[:, None, :]
    )
    w = n_cell                                        # weight by observations
    ss_tau = np.nansum(np.where(np.isfinite(a), a ** 2, 0)
                       * w.sum(axis=2), axis=1)
    ss_group = np.nansum(np.where(np.isfinite(b), b ** 2, 0)
                         * w.sum(axis=1), axis=1)
    ss_inter = np.nansum(np.where(np.isfinite(inter), inter ** 2, 0) * w,
                         axis=(1, 2))
    resid = np.where(valid, X - np.nan_to_num(cell)[:, :, :, None], 0.0)
    ss_seed = (resid ** 2 * valid).sum(axis=(1, 2, 3))
    dev = np.where(valid, X - mu[:, None, None, None], 0.0)
    ss_total = (dev ** 2 * valid).sum(axis=(1, 2, 3))
    bad = n_ok == 0
    out = dict(ss_tau=ss_tau, ss_group=ss_group, ss_inter=ss_inter,
               ss_seed=ss_seed, ss_total=ss_total, mean=mu,
               n_valid=valid.sum(axis=(1, 2, 3)).astype(float))
    for k in ("ss_tau", "ss_group", "ss_inter", "ss_seed", "ss_total"):
        out[k] = np.where(bad, np.nan, out[k])
    out["mean"] = np.where(bad, np.nan, out["mean"])
    return out


def permutation_floor(X, valid, n_perm=200, seed=0, quantile=0.95):
    """Null distribution of ``ss_tau`` with the lag labels shuffled.

    The observations are reshuffled *across* the lags independently
    within every (group, seed) column, so each column keeps its own
    marginal and only the lag structure is destroyed.  Permuting the lag
    levels as a block would be a relabelling and leave ``ss_tau``
    untouched, which is no null at all.  Returns the requested quantile
    of ``ss_tau`` per pair.
    """
    rng = np.random.default_rng(seed)
    _, n_tau, n_group, n_seed = X.shape
    draws = np.empty((n_perm, X.shape[0]))
    for p in range(n_perm):
        idx = np.argsort(
            rng.random((n_tau, n_group, n_seed)), axis=0
        )[None]                                   # (1, T, G, S)
        order = np.broadcast_to(idx, X.shape)
        draws[p] = decompose(
            np.take_along_axis(X, order, axis=1),
            np.take_along_axis(valid, order, axis=1),
        )["ss_tau"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(draws, quantile, axis=0)


def verdicts(stats, floor, assigned_fraction, pinned=0.9, group_scale=1.0):
    """Label each pair: pinned / adaptive / unconverged / undecided.

    ``pinned``: the pair is almost always together or almost never, and
    its lag term is below the floor.  ``adaptive``: the lag term is above
    the floor, so co-membership really does change with timescale.
    ``unconverged``: the lag term is below the floor but the group and
    seed terms carry most of the variance.  ``undecided``: too few
    repeats where both residues were assigned.

    ``group_scale`` is the jackknife factor (n - d) / d when the replica
    groups overlap, each leaving out d of n replicas.  Overlapping groups
    differ less than independent ones, so the raw group term understates
    the sampling variance of the whole data set by that factor; leaving
    out a fifth makes it 4.  It scales the noise the verdict compares
    against, not the reported shares, which still sum to one.
    """
    out = np.full(stats["mean"].shape, "undecided", dtype=object)
    tot = stats["ss_total"]
    with np.errstate(invalid="ignore", divide="ignore"):
        share_tau = np.where(tot > 0, stats["ss_tau"] / tot, 0.0)
        noise = np.where(
            tot > 0,
            (group_scale * stats["ss_group"] + stats["ss_seed"]) / tot,
            0.0,
        )
    enough = assigned_fraction >= 0.5
    real = enough & np.isfinite(stats["ss_tau"]) & (stats["ss_tau"] > floor)
    flat = enough & ~real
    out[flat & ((stats["mean"] >= pinned) | (stats["mean"] <= 1 - pinned))] = (
        "pinned"
    )
    out[flat & (out == "undecided") & (noise > share_tau)] = "unconverged"
    out[real] = "adaptive"
    return out, share_tau, noise
