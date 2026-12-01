"""Stage: repeat the discovery with different growth seeds.

The expensive part of a run is the workspace and the calibration, which
do not depend on the seed at all: in the 27 Nov T4L finals they were 780
of the 1385 seconds.  Repeating only the discovery therefore costs
``repeats x 318 s`` instead of a whole run each time, and peak memory
does not rise because every repeat shares the one workspace.

Repeat 0 is the run that has already happened, so its tables on disk are
the run's own output and nothing changes when ``ensemble-repeats`` is 1.
Later repeats run on a shallow copy of the state with a writer that
discards tables, so only the co-membership is kept.
"""

from __future__ import annotations

import copy
import time

import numpy as np

from pdukit.numerics.ensemble import (
    CLASSES,
    partner_stability,
    stack_repeats,
)
from pdukit.runlog import log, set_phase


class _NullWriter:
    """Swallows the per-repeat tables (only repeat 0 is written)."""

    def __getattr__(self, name):
        """Return a no-op for any ``write_*`` the discovery stage calls."""
        def noop(*args, **kwargs):
            return None

        return noop


def cores_of(results, units, key="core"):
    """Return one discovery's unit sets (``core`` or ``extended``).

    Falls back to the run's units when the port stage did not run, in
    which case both keys give the same sets.
    """
    ports = results.get("incoming_ports") or {}
    rows = ports.get("units")
    if rows:
        return [[int(r) for r in u[key]] for u in rows]
    return [[int(r) for r in u] for u in units]


def classes_of(results, n_res):
    """Per-residue class code (index into CLASSES), -1 when unknown."""
    ports = results.get("incoming_ports") or {}
    rows = ports.get("residues") or {}
    out = np.full(n_res, -1, dtype=np.int8)
    items = rows.values() if isinstance(rows, dict) else rows
    for row in items:
        name = row.get("cls")
        if name in CLASSES:
            out[int(row["residue"])] = CLASSES.index(name)
    return out


class MembershipEnsembleStage:
    """Co-membership over repeated searches on the one workspace."""

    code = "ENS"

    def run(self, state):
        """Advance ``state`` by this stage."""
        args = state.args
        repeats = max(1, int(getattr(args, "ensemble_repeats", 1) or 1))
        if repeats < 2:
            return
        from pdukit.cog.stages.discover import DiscoverUnitsStage

        n_res = int(state.n_res)
        step = int(getattr(args, "ensemble_seed_step", 1000) or 1000)
        base = int(args.seed)
        seeds = [base + step * k for k in range(repeats)]
        cores = [cores_of(state.results, state.units)]
        extended = [cores_of(state.results, state.units, 'extended')]
        classes = [classes_of(state.results, n_res)]
        n_units = [len(cores[0])]
        start = time.perf_counter()
        log(
            f"membership ensemble: {repeats} searches on the same workspace "
            f"and calibration, growth seeds {seeds[0]}..{seeds[-1]} "
            f"(step {step})"
        )
        for k, seed in enumerate(seeds[1:], start=1):
            rep = self._repeat_state(state, seed)
            t0 = time.perf_counter()
            set_phase("GRO")
            DiscoverUnitsStage().run(rep)
            set_phase("ENS")
            cores.append(cores_of(rep.results, rep.units))
            extended.append(cores_of(rep.results, rep.units, 'extended'))
            classes.append(classes_of(rep.results, n_res))
            n_units.append(len(cores[-1]))
            log(
                f"repeat {k + 1}/{repeats} (seed {seed}): "
                f"{len(cores[-1])} cores, {time.perf_counter() - t0:.0f}s"
            )
        mean, valid, assigned = stack_repeats(cores, n_res)
        stability = partner_stability(cores, n_res)
        state.writer.write_ensemble(
            comembership=mean,
            n_valid=valid,
            assigned=assigned,
            classes=np.asarray(classes, dtype=np.int8),
            n_units=np.asarray(n_units, dtype=np.int16),
            seeds=np.asarray(seeds, dtype=np.int64),
            partner_stability=stability,
            cores=cores,
            extended=extended,
            meta=self._meta(state, seeds, step),
        )
        state.timings["membership_ensemble_seconds"] = (
            time.perf_counter() - start
        )
        iu = np.triu_indices(n_res, 1)
        pairs = mean[iu]
        finite = np.isfinite(pairs)
        undecided = (~finite).sum()
        firm = ((pairs >= 0.9) | (pairs <= 0.1)) & finite
        state.results["membership_ensemble"] = {
            "repeats": repeats,
            "seeds": seeds,
            "seed_step": step,
            "fixed_calibration": bool(
                getattr(args, "ensemble_fixed_calibration", True)
            ),
            "n_units_per_repeat": n_units,
            "assigned_fraction_per_repeat": [
                round(float(a.mean()), 4) for a in assigned
            ],
            "pairs_decided_fraction": round(float(firm.sum()
                                                  / max(finite.sum(), 1)), 4),
            "pairs_without_two_valid_repeats": int(undecided),
            "median_partner_stability": (
                round(float(np.nanmedian(stability)), 4)
                if np.isfinite(stability).any() else None
            ),
            "files": ["membership_ensemble.npz",
                      "membership_ensemble_cores.json"],
        }
        state.save()
        rec = state.results["membership_ensemble"]
        log(
            f"ensemble: {repeats} repeats, cores per repeat {n_units}, "
            f"{100 * rec['pairs_decided_fraction']:.0f}% of pairs always or "
            f"never together, median partner stability "
            f"{rec['median_partner_stability']} "
            f"({state.timings['membership_ensemble_seconds']:.0f}s)"
        )

    @staticmethod
    def _meta(state, seeds, step):
        """Return what places this run on the (tau, c) grid."""
        args = state.args
        return {
            "lag": int(args.lag),
            "frame_ps": float(getattr(args, "frame_ps", 0) or 0),
            "stride": int(getattr(args, "stride", 1) or 1),
            "discovery_replicas": list(map(int, state.disc)),
            "n_replicas": int(state.n_rep),
            "n_res": int(state.n_res),
            "seeds": list(map(int, seeds)),
            "seed_step": int(step),
            "classes": list(CLASSES),
        }

    @staticmethod
    def _repeat_state(state, seed):
        """Copy the state, sharing the workspace but writing nothing.

        The arrays (workspace, rho, graph, calibration) are shared by
        reference, so a repeat costs no extra memory; only the records a
        repeat would overwrite are replaced.
        """
        rep = copy.copy(state)
        rep.args = copy.copy(state.args)
        rep.args.seed = int(seed)
        rep.results = {"args": {"seed": int(seed)}}
        rep.writer = _NullWriter()
        rep.timings = {}
        rep.units = []
        rep.save = lambda: None
        return rep
