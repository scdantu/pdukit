"""Check a run's partition as a predictive decomposition (P1-P3).

    pdu admissible RUN --features feats_....npz -o tables/

Applies Thakre's three requirements to the units a run found, using the
run's own residue features (its feature cache):

P1  cohesion margin  root-mean-square held-out pair score inside a unit
                     minus that across its boundary, against random and
                     spatially compact same-size sets;
P2  interface ratio  edge effective dimension of environment -> unit and
                     unit -> environment (r) over that of unit -> unit (d),
                     at several declared resolutions eta;
P3  global           held-out loss of the units composed through their
                     interfaces, against the full-state predictor and the
                     residues-on-their-own predictor.

Canonical directions are fitted on half the replicas and scored on the
other half, then the halves swap; reported values average the two.

Not done here, and stated in the tables: the P1 null is not adjusted for
the search that found the units (repeating COG on null data per unit is
too costly), so its p-values are optimistic.

Tables: admissibility_units.csv (one row per unit), admissibility_summary
.csv (P3 and the controls), admissibility_pair_scores.csv (W).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from pdukit.io.features import FeatureCacheReader
from pdukit.io.results.reader import ResultsReader
from pdukit.io.tables import CsvWriter
from pdukit.numerics.cohesion import compact_regions
from pdukit.numerics.predictive import (
    cohesion_margin,
    composed_loss,
    edge_dimension,
    full_loss,
    lagged_covariances,
    operator_correlations,
    pair_scores,
)

ETAS = (0.03, 0.05, 0.10, 0.15, 0.20)


class Progress:
    """Timestamped progress lines with elapsed time and ETA, flushed."""

    def __init__(self, stream=None, quiet=False):
        """Start the clock."""
        self.t0 = time.perf_counter()
        self.stream = stream or sys.stdout
        self.quiet = quiet

    @staticmethod
    def _fmt(sec):
        sec = int(round(sec))
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"

    def say(self, msg):
        """Print one line: wall clock, elapsed, message."""
        if self.quiet:
            return
        now = time.strftime("%H:%M:%S")
        el = self._fmt(time.perf_counter() - self.t0)
        print(f"[{now} +{el}] ADM  {msg}", file=self.stream, flush=True)

    def step(self, label, done, total, t_start, every=None):
        """Report item ``done`` of ``total`` with an ETA for the loop."""
        every = every or max(1, total // 10)
        if done % every and done != total:
            return
        el = time.perf_counter() - t_start
        eta = el / done * (total - done) if done else 0.0
        self.say(f"{label}: {done}/{total}  ({self._fmt(el)} so far, "
                 f"ETA {self._fmt(eta)})")


def units_of(results):
    """Return a run's unit cores (0-based), else its final units."""
    ports = results.get("incoming_ports") or {}
    rows = ports.get("units")
    if rows:
        return [sorted(set(int(r) for r in u["core"])) for u in rows]
    return [sorted(set(int(r) for r in u["residues"]))
            for u in results.get("units_final", [])]


class AdmissibilityCheck:
    """P1-P3 for one run's units on its own features."""

    def __init__(self, run, features, etas=ETAS, ridge=1e-3, n_null=1000,
                 n_control=10, seed=0, lag=None, progress=None):
        """Load the run's units and features; build both replica folds."""
        self.log = progress or Progress(quiet=True)
        self.log.say(f"run {run}")
        res = ResultsReader.load(run)
        self.units = [u for u in units_of(res) if len(u) >= 2]
        if not self.units:
            raise ValueError(f"{run}: no units with two or more residues")
        self.log.say(f"{len(self.units)} units, sizes "
                     f"{sorted((len(u) for u in self.units), reverse=True)}")
        args = res.get("args", {})
        self.lag = int(lag if lag is not None else args.get("lag", 1))
        t = time.perf_counter()
        self.log.say(f"loading features {features}")
        data = FeatureCacheReader(features).load()
        F, segs = data["feats"], data["segments"]
        self.log.say(f"features {F.shape[0]} frames x {F.shape[1]} residues"
                     f" x {F.shape[2]} ({F.nbytes / 1e9:.1f} GB), "
                     f"{len(segs)} replicas, lag {self.lag}; loaded in "
                     f"{self.log._fmt(time.perf_counter() - t)}")
        if len(segs) < 2:
            raise ValueError("held-out scoring needs at least two replicas")
        self.adj = data["adjacency"]
        self.N, self.K = F.shape[1], F.shape[2]
        self.cols = [list(range(i * self.K, (i + 1) * self.K))
                     for i in range(self.N)]
        X = F.reshape(F.shape[0], -1)
        for a, b in segs:                      # centre every replica
            X[a:b] -= X[a:b].mean(0)
        folds = (segs[0::2], segs[1::2])
        self.cov = []
        for k, f in enumerate(folds):
            t = time.perf_counter()
            self.cov.append(lagged_covariances(X, f, self.lag)[:3])
            self.log.say(f"covariances fold {k + 1}/2 ({len(f)} replicas, "
                         f"D = {X.shape[1]}) in "
                         f"{self.log._fmt(time.perf_counter() - t)}")
        self.etas, self.ridge = tuple(etas), float(ridge)
        self.n_null, self.n_control = int(n_null), int(n_control)
        self.rng = np.random.default_rng(seed)

    def _both(self):
        """(train, test) in both directions."""
        return [(self.cov[0], self.cov[1]), (self.cov[1], self.cov[0])]

    def pair_scores(self):
        """Held-out W averaged over the two directions."""
        Ws = []
        for k, (tr, te) in enumerate(self._both()):
            t = time.perf_counter()
            label = f"P1 pair scores, direction {k + 1}/2, residues"
            Ws.append(pair_scores(
                tr, te, self.cols, self.ridge,
                progress=lambda i, n: self.log.step(label, i, n, t))[1])
        return 0.5 * (Ws[0] + Ws[1])

    def _ucols(self, S):
        return np.concatenate([self.cols[i] for i in S])

    def unit_rows(self, W):
        """P1 and P2 for every unit."""
        D = self.N * self.K
        nulls, compact = {}, {}
        rows = []
        t_units = time.perf_counter()
        for k, S in enumerate(self.units):
            s = len(S)
            cin, cout, m = cohesion_margin(W, S)
            if s not in nulls:
                nulls[s] = np.array([
                    cohesion_margin(W, self.rng.choice(self.N, s, False))[2]
                    for _ in range(self.n_null)])
                sets = compact_regions(self.adj, s, self.n_null, self.rng) \
                    if self.adj is not None else []
                compact[s] = np.array([cohesion_margin(W, c)[2]
                                       for c in sets])
            row = dict(unit=k, size=s, C_in=cin, C_out=cout, margin=m,
                       null_p95=float(np.percentile(nulls[s], 95)),
                       p_random=float((1 + np.sum(nulls[s] >= m))
                                      / (len(nulls[s]) + 1)))
            c = compact[s]
            row["p_compact"] = float((1 + np.sum(c >= m)) / (len(c) + 1)) \
                if len(c) else float("nan")
            sc = self._ucols(S)
            ec = np.setdiff1d(np.arange(D), sc)
            ops = {"in": (ec, sc), "out": (sc, ec), "self": (sc, sc)}
            sig = {name: [operator_correlations(tr, te, a, b, self.ridge)
                          for tr, te in self._both()]
                   for name, (a, b) in ops.items()}
            for eta in self.etas:
                v = {n: float(np.mean([edge_dimension(x, eta) for x in xs]))
                     for n, xs in sig.items()}
                r = max(v["in"], v["out"])
                tag = f"{eta:g}"
                row[f"r_in_{tag}"] = v["in"]
                row[f"r_out_{tag}"] = v["out"]
                row[f"d_{tag}"] = v["self"]
                row[f"Q_{tag}"] = r / v["self"] if v["self"] > 0 \
                    else float("nan")
            rows.append(row)
            self.log.say(
                f"P1/P2 unit {k + 1}/{len(self.units)} ({s} res): margin "
                f"{m:+.4f}, p_random {row['p_random']:.3f}, p_compact "
                f"{row['p_compact']:.3f}, r_in(0.15) "
                f"{row.get('r_in_0.15', float('nan')):.2f}")
            self.log.step("P1/P2 units", k + 1, len(self.units), t_units,
                          every=1)
        return rows

    def summary_rows(self, unit_rows):
        """P3: composed against full and independent, with a control."""
        out = []
        both = self._both()
        t = time.perf_counter()
        full = np.mean([full_loss(tr, te, self.ridge) for tr, te in both])
        self.log.say(f"P3 full-state loss {full:.4g} in "
                     f"{self.log._fmt(time.perf_counter() - t)}")
        t = time.perf_counter()
        single = [[i] for i in range(self.N)]
        indep = np.mean([composed_loss(single, self.cols, tr, te, None,
                                       self.ridge) for tr, te in both])
        self.log.say(f"P3 residues-on-their-own loss {indep:.4g} in "
                     f"{self.log._fmt(time.perf_counter() - t)}")
        sizes = [len(S) for S in self.units]
        levels = (None,) + self.etas
        t_eta = time.perf_counter()
        for n_done, eta in enumerate(levels, 1):
            tag = "none" if eta is None else f"{eta:g}"
            widths = None if eta is None else \
                [row[f"r_in_{eta:g}"] for row in unit_rows]
            comp = np.mean([composed_loss(self.units, self.cols, tr, te,
                                          widths, self.ridge)
                            for tr, te in both])
            ctrl = []
            for _ in range(self.n_control):
                perm = self.rng.permutation(self.N)
                parts, i = [], 0
                for s in sizes:
                    parts.append(sorted(perm[i:i + s].tolist()))
                    i += s
                    if i >= self.N:
                        break
                tr, te = both[0]
                ctrl.append(composed_loss(parts, self.cols, tr, te,
                                          widths[:len(parts)] if widths
                                          else None, self.ridge))
            gap = indep - full
            out.append(dict(
                interface_eta=tag, L_full=full, L_independent=indep,
                L_composed=comp, excess=comp - full,
                relative_excess=(comp - full) / full,
                gap_recovered=(indep - comp) / gap if gap else float("nan"),
                control_gap_recovered=float(np.mean(
                    [(indep - c) / gap for c in ctrl])) if gap and ctrl
                else float("nan"),
            ))
            self.log.say(
                f"P3 interfaces at eta {tag}: gap recovered "
                f"{out[-1]['gap_recovered']:.3f} (random partitions "
                f"{out[-1]['control_gap_recovered']:.3f})")
            self.log.step("P3 eta levels", n_done, len(levels), t_eta,
                          every=1)
        return out

    def write(self, outdir):
        """Compute everything and write the three tables; return paths."""
        out = Path(outdir)
        self.log.say("P1 held-out pair scores (two folds)")
        W = self.pair_scores()
        self.log.say(f"P1/P2 per unit ({len(self.units)} units, "
                     f"{self.n_null} random + compact nulls per size)")
        units = self.unit_rows(W)
        self.log.say(f"P3 composed predictors at {len(self.etas) + 1} "
                     f"interface levels, {self.n_control} random partitions "
                     "each")
        summary = self.summary_rows(units)
        note = ("held-out (two replica folds); P1 null is NOT adjusted for "
                "the search, so p-values are optimistic")
        p1 = CsvWriter(out / "admissibility_units.csv").write(
            units, note=note)
        p2 = CsvWriter(out / "admissibility_summary.csv").write(
            summary, note="P3: loss of the composed units vs the full-state "
            "and the residues-on-their-own predictors; control = random "
            "partitions with the same unit sizes")
        p3 = CsvWriter(out / "admissibility_pair_scores.csv").write(
            [{"residue": i, **{str(j): round(float(W[i, j]), 6)
                               for j in range(self.N)}}
             for i in range(self.N)])
        return [p1, p2, p3], units, summary


def main(argv=None):
    """Check a run's units against P1-P3 (``pdu admissible``)."""
    ap = argparse.ArgumentParser(
        prog="pdu admissible", description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="finished run folder (results.json)")
    ap.add_argument("--features", required=True,
                    help="the run's feature cache, feats_*.npz")
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--etas", default=",".join(f"{e:g}" for e in ETAS),
                    help="interface resolutions (default %(default)s)")
    ap.add_argument("--lag", type=int, default=None,
                    help="lag in feature frames (default: the run's)")
    ap.add_argument("--n-null", type=int, default=1000)
    ap.add_argument("--n-control", type=int, default=10)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--quiet", action="store_true",
                    help="no progress lines (results summary only)")
    a = ap.parse_args(argv)
    log = Progress(quiet=a.quiet)
    chk = AdmissibilityCheck(
        a.run, a.features, etas=[float(x) for x in a.etas.split(",")],
        ridge=a.ridge, n_null=a.n_null, n_control=a.n_control, lag=a.lag,
        progress=log)
    paths, units, summary = chk.write(a.outdir)
    log.say("done")
    for p in paths:
        print("wrote", p)
    m = [u["margin"] for u in units]
    print(f"{len(units)} units: margin median {np.median(m):+.4f}; "
          f"P1 p_compact < 0.05 for "
          f"{sum(u['p_compact'] < 0.05 for u in units)}/{len(units)}")
    for s in summary:
        print(f"  interfaces at eta {s['interface_eta']:>5}: "
              f"gap recovered {s['gap_recovered']:.3f} "
              f"(random partitions {s['control_gap_recovered']:.3f})")
    return 0
