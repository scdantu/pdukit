"""Unit-level summaries of residue matrices: links, consensus, change.

Arrays in, arrays out.  ``rho[i, j]`` is how well residue j's present
predicts residue i's future; ``C[i, j]`` is a co-membership share in
[0, 1] with NaN where it was never observed.
"""

from __future__ import annotations

import warnings

import numpy as np


def unit_links(rho, cores):
    """Return ``L[a, b]``: mean coupling from unit a's core into unit b's.

    ``L[a, b]`` averages ``rho[i, j]`` over targets i in b and sources j
    in a, leaving out the residues the two cores share; NaN on the
    diagonal and when nothing is left.
    """
    sets = [np.asarray(sorted({int(r) for r in c}), dtype=int) for c in cores]
    k = len(sets)
    out = np.full((k, k), np.nan)
    for a in range(k):
        for b in range(k):
            if a == b:
                continue
            src = np.setdiff1d(sets[a], sets[b])
            tgt = np.setdiff1d(sets[b], sets[a])
            if src.size and tgt.size:
                out[a, b] = float(rho[np.ix_(tgt, src)].mean())
    return out


def consensus_units(C, threshold=0.9, min_size=4, n_valid=None, min_valid=1):
    """Return groups of residues that share a core in most repeats.

    The groups are the connected parts of the graph with an edge wherever
    ``C[i, j] >= threshold`` (NaN is no edge) and, when ``n_valid`` is
    given, the pair was observed (both residues in a core) in at least
    ``min_valid`` repeats, so a residue seen in one repeat cannot join on
    a single observation.  Groups smaller than ``min_size`` are dropped.
    Largest group first.
    """
    n = C.shape[0]
    adj = np.nan_to_num(np.asarray(C, dtype=float), nan=0.0) >= threshold
    if n_valid is not None:
        adj &= np.asarray(n_valid) >= min_valid
    np.fill_diagonal(adj, False)
    seen = np.zeros(n, dtype=bool)
    groups = []
    for start in range(n):
        if seen[start] or not adj[start].any():
            continue
        seen[start] = True
        stack, members = [start], []
        while stack:
            i = stack.pop()
            members.append(i)
            new = np.flatnonzero(adj[i] & ~seen)
            seen[new] = True
            stack.extend(int(j) for j in new)
        if len(members) >= min_size:
            groups.append(sorted(members))
    return sorted(groups, key=len, reverse=True)


def consensus_groups(C, n_valid=None, min_valid=1, assigned=None,
                     min_assigned=0.5, cut=0.5, min_size=4):
    """Return consensus units by average linkage on 1 - C.

    This is the rule used for reporting membership over ensemble repeats.
    Residues in a unit core in fewer than ``min_assigned`` of the repeats
    (``assigned`` is that share per residue) are left out.  A pair seen
    in fewer than ``min_valid`` repeats counts as never together.  Groups
    are merged while their average co-membership stays at least ``cut``
    (average linkage on the distance 1 - C, cut at 1 - ``cut``), so one
    strong pair cannot chain two groups together.  Groups smaller than
    ``min_size`` are dropped.  Largest group first.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    C = np.array(C, dtype=float)
    n = C.shape[0]
    if n_valid is not None:
        C[np.asarray(n_valid) < min_valid] = np.nan
    if assigned is None:
        keep = np.arange(n)
    else:
        share = np.asarray(assigned, dtype=float)
        keep = np.flatnonzero(share >= min_assigned)
    if keep.size < 2:
        return []
    D = 1.0 - np.nan_to_num(C[np.ix_(keep, keep)], nan=0.0)
    D = np.clip((D + D.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    labels = fcluster(
        linkage(squareform(D, checks=False), "average"), 1.0 - cut,
        "distance",
    )
    groups = [sorted(int(i) for i in keep[labels == g])
              for g in np.unique(labels)]
    groups = [g for g in groups if len(g) >= min_size]
    return sorted(groups, key=lambda g: (-len(g), g[0]))


def row_change(A, B):
    """Per residue, mean ``|A[i, j] - B[i, j]|`` over the j known in both.

    NaN for a residue with no pair known in both matrices.
    """
    D = np.abs(np.asarray(A, dtype=float) - np.asarray(B, dtype=float))
    np.fill_diagonal(D, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(D, axis=1)


def display_order(groups, n):
    """Residue order for a matrix plot: each group in turn, then the rest.

    A residue in several groups appears once, in its first group; the
    residues in no group follow in sequence order.
    """
    order, placed = [], np.zeros(n, dtype=bool)
    for g in groups:
        for i in g:
            if not placed[i]:
                order.append(int(i))
                placed[i] = True
    order += [int(i) for i in np.flatnonzero(~placed)]
    return np.asarray(order, dtype=int)
