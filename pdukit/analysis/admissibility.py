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
                     residues-on-their-own predictor, under three ways of
                     regularising the least-squares maps (fixed ridge,
                     ridge chosen by inner cross-validation, Ledoit-Wolf),
                     against the units with residue labels permuted.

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
    ComposedModel,
    cohesion_margin,
    covariances_from_sums,
    edge_dimension,
    fourth_moment,
    full_losses,
    lagged_sums,
    ledoit_wolf,
    operator_correlations,
    pair_scores,
)

ETAS = (0.03, 0.05, 0.10, 0.15, 0.20)
# P3 regularisation of the least-squares maps:
#   fixed  the --ridge value for every predictor (the 1.0.5a11 behaviour);
#   cv     each predictor's ridge chosen from RIDGES by its held-out loss
#          inside the training fold (fit on one half of its replicas,
#          score on the other, both ways), then refitted on the whole fold;
#   lw     Ledoit-Wolf shrinkage of the training covariance of the inputs.
REGULARISERS = ("fixed", "cv", "lw")
RIDGES = (1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0)
LW_JITTER = 1e-9


def inner_split(segments):
    """Two halves of a fold for choosing the ridge inside it.

    Alternate replicas when there are two or more; otherwise the first
    and second half of each replica in time.
    """
    segs = [tuple(int(x) for x in s) for s in segments]
    if len(segs) >= 2:
        return segs[0::2], segs[1::2]
    a, b = [], []
    for s, e in segs:
        m = (s + e) // 2
        a.append((s, m))
        b.append((m, e))
    return a, b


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


def _rtag(values):
    """Ridges or shrinkages of the two folds as 'a/b' (one if equal)."""
    v = [f"{x:.3g}" for x in values]
    return v[0] if len(set(v)) == 1 else "/".join(v)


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
                 n_control=10, seed=0, lag=None, progress=None,
                 regularisers=REGULARISERS, ridges=RIDGES):
        """Load the run's units and features; build both replica folds."""
        bad = set(regularisers) - set(REGULARISERS)
        if bad or not regularisers:
            raise ValueError(f"regularisers must be among {REGULARISERS}, "
                             f"got {list(regularisers)}")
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
        self.cov, self.inner, self.lw, self.lw_delta = [], [], [], []
        for k, f in enumerate(folds):
            t = time.perf_counter()
            halves = inner_split(f)
            sums = [lagged_sums(X, h, self.lag) for h in halves]
            Cxx, Cyy, Cxy, n, mx = covariances_from_sums(*sums)
            self.cov.append((Cxx, Cyy, Cxy))
            self.inner.append([covariances_from_sums(s)[:3] for s in sums])
            el = self.log._fmt(time.perf_counter() - t)
            self.log.say(f"covariances fold {k + 1}/2 ({len(f)} replicas, "
                         f"D = {X.shape[1]}, inner halves for the ridge "
                         f"choice) in {el}")
            if "lw" in regularisers:
                t = time.perf_counter()
                shrunk, delta = ledoit_wolf(
                    Cxx, n, fourth_moment(X, f, self.lag, mx))
                self.lw.append(shrunk)
                self.lw_delta.append(delta)
                self.log.say(f"Ledoit-Wolf fold {k + 1}/2: shrinkage "
                             f"{delta:.4f} in "
                             f"{self.log._fmt(time.perf_counter() - t)}")
        del sums
        self.regularisers = tuple(regularisers)
        self.ridges = tuple(float(r) for r in ridges)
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

    def _fit(self, make_loss, f):
        """Losses of one predictor on outer fold f, per regulariser.

        ``make_loss(train, test, ridges, Cxx_fit)`` returns held-out
        losses at each ridge.  Returns {regulariser: (loss, ridge used)}.
        """
        train, test = self._both()[f]
        out = {}
        if "fixed" in self.regularisers:
            out["fixed"] = (float(make_loss(train, test, [self.ridge],
                                            None)[0]), self.ridge)
        if "cv" in self.regularisers:
            a, b = self.inner[f]
            inner = (make_loss(a, b, self.ridges, None)
                     + make_loss(b, a, self.ridges, None))
            best = self.ridges[int(np.argmin(inner))]
            out["cv"] = (float(make_loss(train, test, [best], None)[0]),
                         best)
        if "lw" in self.regularisers:
            out["lw"] = (float(make_loss(train, test, [LW_JITTER],
                                         self.lw[f])[0]), LW_JITTER)
        return out

    def _partition_losses(self, units, widths_of):
        """Losses of one partition for each interface-width variant.

        ``widths_of(models)`` returns {variant: {eta: widths}} given the
        two outer fitted models.  Returns {variant: {(regulariser, eta
        tag): (mean loss over folds, [ridges]), ("width", eta tag): total
        interface width}}.
        """
        both = self._both()
        outer = [ComposedModel(units, self.cols, tr, self.ridge)
                 for tr, _ in both]
        inner = []
        if "cv" in self.regularisers:
            inner = [[ComposedModel(units, self.cols, h, self.ridge)
                      for h in self.inner[f]] for f in range(2)]
        variants = widths_of(outer)
        out = {}
        for name, widths in variants.items():
            res = {}
            for eta in (None,) + self.etas:
                w = None if eta is None else widths[eta]
                tag = "none" if eta is None else f"{eta:g}"
                res[("width", tag)] = 0.0 if w is None else float(
                    sum(int(round(x)) for x in w))
                per_fold = []
                for f in range(2):
                    test = both[f][1]
                    fold = {}
                    if "fixed" in self.regularisers:
                        fold["fixed"] = (float(outer[f].losses(
                            w, test, [self.ridge])[0]), self.ridge)
                    if "cv" in self.regularisers:
                        a, b = self.inner[f]
                        scores = (inner[f][0].losses(w, b, self.ridges)
                                  + inner[f][1].losses(w, a, self.ridges))
                        best = self.ridges[int(np.argmin(scores))]
                        fold["cv"] = (float(outer[f].losses(
                            w, test, [best])[0]), best)
                    if "lw" in self.regularisers:
                        fold["lw"] = (float(outer[f].losses(
                            w, test, [LW_JITTER], Cxx_fit=self.lw[f])[0]),
                            LW_JITTER)
                    per_fold.append(fold)
                for reg in self.regularisers:
                    res[(reg, tag)] = (
                        float(np.mean([pf[reg][0] for pf in per_fold])),
                        [pf[reg][1] for pf in per_fold])
            out[name] = res
        return out

    def summary_rows(self, unit_rows):
        """P3: composed against full and independent, with controls.

        Controls are the units with residue labels randomly permuted (same
        sizes, overlaps and coverage), each with its own interface widths
        measured like the units' (held-out environment -> unit
        correlations), scored on both folds like the units.
        """
        both = self._both()
        t = time.perf_counter()
        base = {}
        for name, make in (
                ("full", lambda tr, te, r, C: full_losses(tr, te, r, C)),
                ("independent", lambda tr, te, r, C: ComposedModel(
                    [[i] for i in range(self.N)], self.cols, tr, self.ridge,
                    max_width=0).losses(None, te, r, Cxx_fit=C))):
            fits = [self._fit(make, f) for f in range(2)]
            base[name] = {reg: (float(np.mean([x[reg][0] for x in fits])),
                                [x[reg][1] for x in fits])
                          for reg in self.regularisers}
            self.log.say(f"P3 {name} loss: " + ", ".join(
                f"{reg} {v[0]:.5g} (ridge {_rtag(v[1])})"
                for reg, v in base[name].items())
                + f" in {self.log._fmt(time.perf_counter() - t)}")
            t = time.perf_counter()
        for reg in ("cv",):
            if reg in self.regularisers:
                for name in base:
                    for r in base[name][reg][1]:
                        if r in (self.ridges[0], self.ridges[-1]):
                            self.log.say(f"WARNING: {name} cv ridge {r:g} "
                                         "is at the edge of the grid")

        unit_w = {eta: [row[f"r_in_{eta:g}"] for row in unit_rows]
                  for eta in self.etas}

        def unit_widths(_models):
            return {"units": unit_w}

        def control_widths(models):
            own = {eta: [] for eta in self.etas}
            for k in range(len(models[0].units)):
                sig = [m.heldout_sigmas(k, both[f][1])
                       for f, m in enumerate(models)]
                for eta in self.etas:
                    own[eta].append(float(np.mean(
                        [edge_dimension(s, eta) for s in sig])))
            # own: the control's interfaces measured like the units';
            # matched: the units' widths, the same interface budget
            return {"own": own, "matched": unit_w}

        controls = []
        for _ in range(self.n_control):
            perm = self.rng.permutation(self.N)
            controls.append([sorted(int(perm[i]) for i in S)
                             for S in self.units])
        n_parts = 1 + len(controls)
        self.log.say(f"P3 composed predictors: units + {len(controls)} "
                     f"permuted controls, {len(self.etas) + 1} interface "
                     f"levels, regularisers {', '.join(self.regularisers)}")
        t_parts = time.perf_counter()
        units_res = self._partition_losses(self.units, unit_widths)["units"]
        self.log.step("P3 partitions", 1, n_parts, t_parts, every=1)
        ctrl_res = []
        for c, parts in enumerate(controls, 2):
            ctrl_res.append(self._partition_losses(parts, control_widths))
            self.log.step("P3 partitions", c, n_parts, t_parts, every=1)

        out = []
        for reg in self.regularisers:
            full, rf = base["full"][reg]
            indep, ri = base["independent"][reg]
            gap = indep - full
            for eta in (None,) + self.etas:
                tag = "none" if eta is None else f"{eta:g}"
                comp, rc = units_res[(reg, tag)]
                g = (indep - comp) / gap if gap else float("nan")
                row = dict(
                    regulariser=reg, interface_eta=tag,
                    ridge_full=_rtag(rf), ridge_independent=_rtag(ri),
                    ridge_composed=_rtag(rc),
                    lw_shrinkage=_rtag(self.lw_delta) if reg == "lw"
                    else "",
                    L_full=full, L_independent=indep, L_composed=comp,
                    excess=comp - full, relative_excess=(comp - full) / full,
                    gap_recovered=g,
                    interface_width=units_res[("width", tag)],
                )
                for var, label in (("own", "control"),
                                   ("matched", "control_matched")):
                    cg = np.array([(indep - cr[var][(reg, tag)][0]) / gap
                                   for cr in ctrl_res]) \
                        if gap and ctrl_res else np.array([])
                    nan = float("nan")
                    row[f"{label}_gap_recovered"] = float(cg.mean()) \
                        if len(cg) else nan
                    row[f"{label}_gap_sd"] = float(cg.std(ddof=1)) \
                        if len(cg) > 1 else nan
                    row[f"{label}_gap_max"] = float(cg.max()) \
                        if len(cg) else nan
                    row[f"p_{label}"] = float(
                        (1 + np.sum(cg >= g)) / (len(cg) + 1)) \
                        if len(cg) else nan
                row["control_interface_width"] = float(np.mean(
                    [cr["own"][("width", tag)] for cr in ctrl_res])) \
                    if ctrl_res else float("nan")
                out.append(row)
                self.log.say(
                    f"P3 {reg:5s} eta {tag:>4}: gap recovered {g:.3f} "
                    f"(width {row['interface_width']:.0f}); controls own "
                    f"widths {row['control_gap_recovered']:.3f} (width "
                    f"{row['control_interface_width']:.0f}, p "
                    f"{row['p_control']:.3f}), matched widths "
                    f"{row['control_matched_gap_recovered']:.3f} (p "
                    f"{row['p_control_matched']:.3f})")
        return out

    def write(self, outdir):
        """Compute everything and write the three tables; return paths."""
        out = Path(outdir)
        self.log.say("P1 held-out pair scores (two folds)")
        W = self.pair_scores()
        self.log.say(f"P1/P2 per unit ({len(self.units)} units, "
                     f"{self.n_null} random + compact nulls per size)")
        units = self.unit_rows(W)
        summary = self.summary_rows(units)
        note = ("held-out (two replica folds); P1 null is NOT adjusted for "
                "the search, so p-values are optimistic")
        p1 = CsvWriter(out / "admissibility_units.csv").write(
            units, note=note)
        p2 = CsvWriter(out / "admissibility_summary.csv").write(
            summary, note="P3: held-out loss of the composed units vs the "
            "full-state and residues-on-their-own predictors, per "
            "regulariser (fixed ridge, cv = ridge chosen inside the "
            "training fold, lw = Ledoit-Wolf); controls = the units with "
            "residue labels permuted, scored on both folds, with their own "
            "interface widths (control_*) and with the units' widths "
            "(control_matched_*)")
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
    ap.add_argument("--ridge", type=float, default=1e-3,
                    help="ridge of the canonical directions, and of the "
                    "P3 maps under 'fixed' (default %(default)s)")
    ap.add_argument("--regularisers", default=",".join(REGULARISERS),
                    help="P3 regularisation of the least-squares maps: "
                    "fixed, cv, lw (default %(default)s)")
    ap.add_argument("--ridges", default=",".join(f"{r:g}" for r in RIDGES),
                    help="grid for the cv ridge choice (default "
                    "%(default)s)")
    ap.add_argument("--quiet", action="store_true",
                    help="no progress lines (results summary only)")
    a = ap.parse_args(argv)
    log = Progress(quiet=a.quiet)
    chk = AdmissibilityCheck(
        a.run, a.features, etas=[float(x) for x in a.etas.split(",")],
        ridge=a.ridge, n_null=a.n_null, n_control=a.n_control, lag=a.lag,
        progress=log,
        regularisers=[x for x in a.regularisers.split(",") if x],
        ridges=[float(x) for x in a.ridges.split(",")])
    paths, units, summary = chk.write(a.outdir)
    log.say("done")
    for p in paths:
        print("wrote", p)
    m = [u["margin"] for u in units]
    print(f"{len(units)} units: margin median {np.median(m):+.4f}; "
          f"P1 p_compact < 0.05 for "
          f"{sum(u['p_compact'] < 0.05 for u in units)}/{len(units)}")
    for s in summary:
        print(f"  {s['regulariser']:5s} eta {s['interface_eta']:>5}: "
              f"gap {s['gap_recovered']:.3f} | controls own widths "
              f"{s['control_gap_recovered']:.3f} (p {s['p_control']:.3f})"
              f" | matched widths {s['control_matched_gap_recovered']:.3f}"
              f" (p {s['p_control_matched']:.3f}) | ridges full "
              f"{s['ridge_full']}, composed {s['ridge_composed']}")
    return 0
