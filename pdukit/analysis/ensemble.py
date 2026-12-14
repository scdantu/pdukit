"""Membership as a field: C_ij over lag, replica group and seed.

    pdu ensemble RUN... -o tables/

Each run folder must have been made with ``--ensemble-repeats`` > 1, so
it carries ``membership_ensemble.npz``: the co-membership of every
residue pair over repeated searches on that run's workspace.  This tool
puts the runs on a grid - lag (tau) by replica group (c) - and splits the
variance of every pair the way a two-factor analysis of variance with
replicates does::

    C_ij(tau, c) = mu + a(tau) + b(c) + (ab)(tau, c) + eps(seed)

``a`` is the physics (co-membership really changes with timescale), ``b``
is sampling (a different group of replicas gives a different answer) and
``eps`` is the randomness of the search itself.  The question "is a real?"
is settled against a permutation floor (the lag labels shuffled within
each seed), not an F test: C is a proportion, not a normal variable.

Runs are matched by seed, so the same seed at two lags is one paired
observation and seed-to-seed scatter does not inflate ``a``.

Tables written:

  ensemble_pairs.csv     per residue pair: mean C, the variance shares,
                         the permutation floor and the verdict (pinned,
                         adaptive, unconverged, undecided)
  ensemble_residues.csv  per residue: partner stability, how often it is
                         assigned, its class mix, the median lag share
                         and noise share over its partners, and the
                         verdict that follows
  ensemble_grid.csv      which run filled each (lag, group) cell

With one run (or for each run given), per-run tables of the membership
itself:

  <run>_membership_residues.csv  per residue: share of repeats in a unit
                         core, class mix, partner stability, companions,
                         consensus group and how firmly it belongs
  <run>_membership_groups.csv    per consensus group: size, mean
                         co-membership inside, residues

Consensus groups: average linkage on 1 - C over the residues in a core in
at least half the repeats, merged while their average co-membership is at
least ``--consensus-cut`` (0.5), groups of four or more; pairs seen in
fewer than half the repeats count as never together.  The pairs and
residues tables above need two or more runs.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from pdukit.io.results.reader import load_numbering
from pdukit.io.tables import CsvWriter
from pdukit.numerics.ensemble import (
    CLASSES,
    decompose,
    permutation_floor,
    stack_repeats,
)
from pdukit.numerics.ensemble import verdicts as pair_verdicts
from pdukit.numerics.unit_coupling import consensus_groups

FILE = "membership_ensemble.npz"


def _label(ps):
    """Readable lag time: 100 ps, 2 ns, ..."""
    if not ps:
        return "?"
    return f"{ps:g} ps" if ps < 1000 else f"{ps / 1000:g} ns"


class EnsembleRun:
    """One run's co-membership repeats, with its place on the grid."""

    def __init__(self, path, basis="core"):
        """Load ``membership_ensemble.npz`` from a run folder.

        ``basis`` picks the unit sets: ``core`` (strict) or ``extended``
        (core plus the ports that prefer the unit both ways).
        """
        self.path = Path(path)
        z = np.load(self.path / FILE, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.assigned = z["assigned"]                  # (R, N) bool
        self.classes = z["classes"]                    # (R, N) int8
        self.seeds = [int(s) for s in z["seeds"]]
        self.n_units = [int(v) for v in z["n_units"]]
        self.stability = z["partner_stability"]
        self.n_res = int(self.meta["n_res"])
        self.lag_ps = (
            float(self.meta["lag"]) * float(self.meta.get("frame_ps") or 0)
        )
        self.group = ",".join(map(str, self.meta["discovery_replicas"]))
        with (self.path / "membership_ensemble_cores.json").open() as fh:
            sets = json.load(fh)
        key = "extended" if basis == "extended" else "cores"
        self.cores = sets.get(key) or sets["cores"]
        self.basis = basis
        self.numbering = load_numbering(self.path, self.n_res)

    def pair_matrix(self, iu):
        """Return (pairs, repeats) co-membership and validity, 0/1."""
        from pdukit.numerics.ensemble import comembership

        P, R = iu[0].size, len(self.cores)
        X = np.zeros((P, R), dtype=np.float32)
        V = np.zeros((P, R), dtype=bool)
        for r, cores in enumerate(self.cores):
            C, a = comembership(cores, self.n_res)
            X[:, r] = C[iu]
            V[:, r] = a[iu[0]] & a[iu[1]]
        return X, V


def build_grid(runs):
    """Order the runs by lag and group; return (lags, groups, cells).

    A cell holds every run at that lag and replica group, so a batch of
    seeds split over several jobs is one cell.  Two runs in one cell that
    share a seed are rejected: the same search would be counted twice.
    """
    lags = sorted({r.lag_ps for r in runs})
    groups = sorted({r.group for r in runs})
    cells = {}
    for r in runs:
        key = (lags.index(r.lag_ps), groups.index(r.group))
        here = cells.setdefault(key, [])
        clash = {s for other in here for s in other.seeds} & set(r.seeds)
        if clash:
            raise ValueError(
                f"two runs for lag {_label(r.lag_ps)} and replica group "
                f"[{r.group}] share seeds {sorted(clash)}: "
                f"{here[0].path} and {r.path}"
            )
        here.append(r)
    return lags, groups, cells


def assemble(runs):
    """Return X, valid of shape (pairs, lags, groups, seeds), and the axes.

    Repeats are matched across runs by their seed, so one seed is one
    paired observation; a seed missing from a run leaves that cell
    invalid rather than shifting the pairing.
    """
    n_res = runs[0].n_res
    for r in runs:
        if r.n_res != n_res:
            raise ValueError(f"{r.path} has {r.n_res} residues, not {n_res}")
    lags, groups, cells = build_grid(runs)
    seeds = sorted({s for r in runs for s in r.seeds})
    iu = np.triu_indices(n_res, 1)
    shape = (iu[0].size, len(lags), len(groups), len(seeds))
    X = np.zeros(shape, dtype=np.float32)
    V = np.zeros(shape, dtype=bool)
    for (t, g), here in cells.items():
        for run in here:
            x, v = run.pair_matrix(iu)
            for k, seed in enumerate(run.seeds):
                s = seeds.index(seed)
                X[:, t, g, s] = x[:, k]
                V[:, t, g, s] = v[:, k]
    return X, V, (lags, groups, seeds, iu, cells)


def residue_rows(runs, stats, iu, n_res, verdict, share_tau, noise,
                 frac, top=10, companion=0.9, min_core=3):
    """Summarise the pairs of each residue into one row per residue.

    A residue's verdict rests on its *companions*: the partners it is in
    the same core with in at least ``companion`` of the searches.  Taking
    the ten strongest partners instead dilutes a small tight core with
    the loosely attached neighbours around it -- residues 1, 2, 5 and 6
    of T4L sit together in every one of 50 searches, but each has only
    three such companions, so a top-ten rule drowns them.  A residue with
    at least ``min_core`` companions whose pairs are pinned is a chassis
    residue; one whose companions mostly change with the lag is adaptive.

    ``top`` still sets how many partners the reported median shares are
    taken over, ranked by co-membership.
    """
    order = {i: [] for i in range(n_res)}
    for p, (i, j) in enumerate(zip(iu[0], iu[1])):
        order[int(i)].append(p)
        order[int(j)].append(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stability = np.nanmean(
            np.vstack([r.stability for r in runs]), axis=0
        )
    assigned = np.mean(
        np.vstack([r.assigned.mean(axis=0) for r in runs]), axis=0
    )
    cls = np.concatenate([r.classes.reshape(-1, n_res) for r in runs], axis=0)
    num = runs[0].numbering
    rows = []
    for i in range(n_res):
        idx = np.array(order[i], dtype=int)
        idx = idx[np.isfinite(stats["mean"][idx]) & (frac[idx] >= 0.5)]
        ranked = idx[np.argsort(stats["mean"][idx])[::-1]]
        keep = ranked[: top]
        comp = ranked[stats["mean"][ranked] >= companion]
        mix = {c: int((cls[:, i] == k).sum()) for k, c in enumerate(CLASSES)}
        tot = max(sum(mix.values()), 1)
        kinds = list(verdict[comp])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lag_share = np.nanmedian(share_tau[keep]) if keep.size else np.nan
            noise_share = np.nanmedian(noise[keep]) if keep.size else np.nan
        rows.append({
            "residue": i,
            "resid": num.resid(i),
            "chain": num.chain(i),
            "partner_stability": _r(stability[i]),
            "assigned_fraction": _r(assigned[i]),
            **{f"class_{c}": round(mix[c] / tot, 3) for c in CLASSES},
            "n_partners": int(idx.size),
            "n_companions": int(comp.size),
            "companions_pinned": kinds.count("pinned"),
            "companions_adaptive": kinds.count("adaptive"),
            "companions_unconverged": kinds.count("unconverged"),
            "median_lag_share": _r(lag_share),
            "median_noise_share": _r(noise_share),
            "verdict": _residue_verdict(kinds, min_core),
        })
    return rows


def _residue_verdict(kinds, min_core=3):
    """Chassis, adaptive, unconverged or undecided, from its companions.

    ``kinds`` are the pair verdicts of the residue's companions (the
    partners it shares a core with in most searches).  Too few companions
    to judge is undecided, not loose: a residue can be firmly in a unit
    of two.
    """
    if len(kinds) < min_core:
        return "undecided"
    n = len(kinds)
    if kinds.count("unconverged") > n / 2:
        return "unconverged"
    if kinds.count("pinned") >= min_core and kinds.count("pinned") >= n / 2:
        return "chassis"
    if kinds.count("adaptive") >= max(2, n / 4):
        return "adaptive"
    return "undecided"


def _r(v, nd=4):
    """Round, keeping NaN readable as an empty cell."""
    return "" if v is None or not np.isfinite(v) else round(float(v), nd)


def write_tables(runs, outdir, n_perm=200, seed=0, top=10,
                 group_scale=1.0, companion=0.9, min_core=3):
    """Do the decomposition and write the three tables; return the paths."""
    X, V, (lags, groups, seeds, iu, cells) = assemble(runs)
    stats = decompose(X, V)
    floor = permutation_floor(X, V, n_perm=n_perm, seed=seed)
    frac = V.mean(axis=(1, 2, 3))
    verdict, share_tau, noise = pair_verdicts(
        stats, floor, frac, group_scale=group_scale
    )
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tot = stats["ss_total"]
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = {
            key: np.where(tot > 0, stats[key] / tot, np.nan)
            for key in ("ss_tau", "ss_group", "ss_inter", "ss_seed")
        }
    num = runs[0].numbering
    pairs = [
        {
            "i": int(i), "j": int(j),
            "i_resid": num.resid(i), "j_resid": num.resid(j),
            "mean_C": _r(stats["mean"][p]),
            "n_valid": int(stats["n_valid"][p]),
            "share_lag": _r(shares["ss_tau"][p]),
            "share_group": _r(shares["ss_group"][p]),
            "share_interaction": _r(shares["ss_inter"][p]),
            "share_seed": _r(shares["ss_seed"][p]),
            "share_group_jackknife": _r(
                group_scale * shares["ss_group"][p]
            ),
            "ss_lag": _r(stats["ss_tau"][p]),
            "ss_lag_floor_p95": _r(floor[p]),
            "verdict": verdict[p],
        }
        for p, (i, j) in enumerate(zip(iu[0], iu[1]))
    ]
    p1 = CsvWriter(out / "ensemble_pairs.csv").write(
        pairs, note="C_ij over lag, replica group and seed; shares are of "
        "the total sum of squares; floor = 95th percentile of the lag term "
        f"with the lag labels shuffled ({n_perm} permutations); "
        f"share_group_jackknife = share_group x {group_scale:g}"
    )
    p2 = CsvWriter(out / "ensemble_residues.csv").write(
        residue_rows(runs, stats, iu, runs[0].n_res, verdict,
                     share_tau, noise, frac, top=top,
                     companion=companion, min_core=min_core),
        note=f"per residue; the verdict rests on its companions (co-"
        f"membership >= {companion}, at least {min_core} of them), the "
        f"median shares on its {top} strongest partners"
    )
    grid = [
        {"lag_ps": lags[t], "lag": _label(lags[t]), "group": groups[g],
         "run": str(run.path), "repeats": len(run.seeds),
         "seeds": " ".join(map(str, run.seeds)),
         "cores_per_repeat": " ".join(map(str, run.n_units))}
        for (t, g) in sorted(cells) for run in cells[(t, g)]
    ]
    p3 = CsvWriter(out / "ensemble_grid.csv").write(grid)
    return [p1, p2, p3], verdict, (lags, groups, seeds)


def membership_tables(run, outdir, cut=0.5, companion=0.9, min_size=4):
    """Write one run's per-residue and per-group membership tables.

    Returns (paths, groups).  See the module docstring for the columns
    and the consensus rule.
    """
    C, n_valid, assigned = stack_repeats(run.cores, run.n_res)
    R = len(run.cores)
    min_valid = max(1, int(np.ceil(0.5 * R)))
    rate = assigned.mean(axis=0)
    groups = consensus_groups(C, n_valid=n_valid, min_valid=min_valid,
                              assigned=rate, cut=cut, min_size=min_size)
    Cm = np.array(C, dtype=float)
    Cm[n_valid < min_valid] = np.nan
    np.fill_diagonal(Cm, np.nan)
    group_of = np.full(run.n_res, -1)
    for g, members in enumerate(groups):
        group_of[members] = g
    num = run.numbering
    rows = []
    for i in range(run.n_res):
        row = {"residue": i, "resid": num.resid(i), "chain": num.chain(i),
               "assigned_rate": _r(rate[i], 3)}
        for k, name in enumerate(CLASSES):
            row[f"frac_{name}"] = _r(float((run.classes[:, i] == k).mean()), 3)
        row["partner_stability"] = _r(float(run.stability[i]), 3)
        row["companions"] = int(np.nansum(Cm[i] >= companion))
        row["partners_c50"] = int(np.nansum(Cm[i] >= 0.5))
        g = int(group_of[i])
        row["consensus_group"] = g if g >= 0 else ""
        if g >= 0:
            others = [j for j in groups[g] if j != i]
            row["group_confidence"] = _r(float(np.nanmean(Cm[i, others])), 3)
        else:
            row["group_confidence"] = ""
        rows.append(row)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    name = run.path.resolve().name
    p1 = CsvWriter(out / f"{name}_membership_residues.csv").write(rows)
    grows = []
    for g, members in enumerate(groups):
        sub = Cm[np.ix_(members, members)]
        grows.append({
            "group": g, "size": len(members),
            "mean_comembership": _r(float(np.nanmean(sub)), 3),
            "residues": " ".join(map(str, members)),
            "resids": " ".join(str(num.resid(i)) for i in members),
        })
    p2 = CsvWriter(out / f"{name}_membership_groups.csv").write(grows)
    return [p1, p2], groups


def main(argv=None):
    """Membership as a field over lag and data (``pdu ensemble``)."""
    ap = argparse.ArgumentParser(
        prog="pdu ensemble", description=__doc__.split("\n\n")[0]
    )
    ap.add_argument("runs", nargs="+",
                    help="run folders made with --ensemble-repeats > 1")
    ap.add_argument("-o", "--outdir", required=True, help="table folder")
    ap.add_argument("--n-perm", type=int, default=200,
                    help="permutations for the lag-term floor (default 200)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-partners", type=int, default=10,
                    help="partners summarised per residue (default 10)")
    ap.add_argument("--companion", type=float, default=0.9,
                    help="a residue's companions share a core with it in "
                    "at least this fraction of the searches (default 0.9)")
    ap.add_argument("--consensus-cut", type=float, default=0.5,
                    help="consensus groups: merge while the average "
                    "co-membership is at least this (default 0.5)")
    ap.add_argument("--min-core", type=int, default=3,
                    help="companions needed before a residue is judged "
                    "(default 3)")
    ap.add_argument("--group-scale", type=float, default=1.0,
                    help="jackknife factor (n - d) / d when the replica "
                    "groups overlap, each leaving out d of n replicas; "
                    "4 for the submit script's groups (one fifth left out)")
    ap.add_argument("--basis", choices=("core", "extended"), default="core",
                    help="unit sets to use: strict cores (default) or "
                    "core plus ports")
    a = ap.parse_args(argv)
    have = [r for r in a.runs if (Path(r) / FILE).is_file()]
    missing = [r for r in a.runs if r not in have]
    for r in missing:
        print(f"skipped (no {FILE}): {r}")
    if not have:
        print("no run with a membership ensemble (made with "
              "--set ensemble-repeats=N)")
        return 1
    runs = [EnsembleRun(r, basis=a.basis) for r in have]
    for k, run in enumerate(runs, 1):
        paths, groups = membership_tables(
            run, a.outdir, cut=a.consensus_cut, companion=a.companion)
        sizes = " ".join(str(len(g)) for g in groups)
        print(f"[{k}/{len(runs)}] {run.path.name}: {len(run.cores)} repeats, "
              f"{len(groups)} consensus groups ({sizes or 'none'})")
        for p in paths:
            if p:
                print("wrote", p)
    if len(runs) < 2:
        print("one run: membership tables only (the lag / replica-group "
              "comparison needs two or more runs)")
        return 0
    paths, verdict, (lags, groups, seeds) = write_tables(
        runs, a.outdir, n_perm=a.n_perm, seed=a.seed,
        top=a.top_partners, group_scale=a.group_scale,
        companion=a.companion, min_core=a.min_core,
    )
    for p in paths:
        print("wrote", p)
    print(f"grid: {len(lags)} lags x {len(groups)} replica groups x "
          f"{len(seeds)} seeds ({len(runs)} runs), basis {a.basis}")
    counts = {v: int((verdict == v).sum()) for v in set(verdict.tolist())}
    print("pairs:", counts)
    return 0
