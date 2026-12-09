"""Strict incoming-only candidate growth; no output penalty.

Every accepted addition must decrease nu_in, or, with a size baseline,
the size-adjusted J_in = nu_in - b(size), where b is the median nu_in of
random compact sets of that size (``grow-size-adjust``).  Raw nu_in falls
for any set that covers most of the protein (the environment left outside
shrinks), so without the baseline a start can "close" only by swallowing
the protein.  Theta, features and soft counts come from FluxScorer
unchanged.
"""

from __future__ import annotations

import math

import numpy as np

from pdukit.model.numbering import current as numbering


def _measurement(result):
    """Keep the two directions separate and omit the legacy cost/J."""
    row = {}
    for key in ("nu_in", "nu_out", "theta_in", "theta_out"):
        value = float(result[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}: {value}")
        row[key] = value
    for direction in ("in", "out"):
        rho = [float(v) for v in result[f"rho_{direction}"]]
        if any(not math.isfinite(v) or v < 0 for v in rho):
            raise ValueError(f"invalid rho_{direction}")
        row[f"rho_{direction}"] = rho
        power = np.maximum(np.square(rho) - row[f"theta_{direction}"] ** 2, 0)
        total = float(power.sum())
        row[f"keff_{direction}"] = (
            total * total / float(np.square(power).sum())
            if total > 0
            else None
        )
    return row


class SizeBaseline:
    """Median nu_in of random compact sets by size.

    Interpolated linearly between the calibrated sizes and held flat
    outside them.
    """

    def __init__(self, table):
        """Store the {size: median nu_in} table."""
        items = sorted((int(k), float(v)) for k, v in table.items())
        if not items:
            raise ValueError("empty size baseline")
        self.table = dict(items)
        self._k = np.array([k for k, _ in items], dtype=float)
        self._v = np.array([v for _, v in items], dtype=float)

    def __call__(self, size):
        """Baseline nu_in at ``size`` residues."""
        return float(np.interp(float(size), self._k, self._v))


def size_baseline(calibration):
    """SizeBaseline from a calibration (``baseline[size].median_nu_in``)."""
    if not calibration or "baseline" not in calibration:
        raise ValueError(
            "grow-size-adjust needs the null calibration's size baseline"
        )
    table = {}
    for size, row in calibration["baseline"].items():
        value = row.get("median_nu_in") if isinstance(row, dict) else None
        if value is not None and math.isfinite(float(value)):
            table[int(size)] = float(value)
    return SizeBaseline(table)


def grow_incoming(
    scorer,
    adjacency,
    starts,
    *,
    max_size=120,
    min_size=3,
    min_gain=0.0,
    start_min_gain=0.0,
    numerical_tol=1e-12,
    baseline=None,
    on_log=None,
    done_runs=None,
    on_run=None,
):
    """Grow each supplied start by the best strictly improving addition.

    `start_min_gain` applies to the first addition only: a start must lower
    nu_in by more than it to grow at all (noise-level first steps stop).
    `starts` is a sequence of nonempty residue lists, normally singletons.
    All graph-frontier additions are evaluated, with residue index breaking
    exact ties. No forced bootstrap to min_size and no uphill/flat moves.
    Short stopped candidates remain in `runs`, but not in `units`.

    `baseline(size)`: if given, the gain is measured on the size-adjusted
    J_in = nu_in - baseline(size), i.e. the raw nu_in drop minus the drop a
    random set shows for the same one-residue growth.
    Identical final supports are deduplicated; overlaps are preserved.

    Resuming: `done_runs` are runs saved from an earlier, interrupted
    growth with the same scorer and starts (each start grows independently
    of the others, so a finished run is reused as it is); `on_run(runs)` is
    called after every finished start, so the caller can save them.
    """
    graph = np.asarray(adjacency, dtype=bool)
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        raise ValueError("adjacency must be square")
    n = len(graph)
    if (
        not math.isfinite(min_gain)
        or min_gain < 0
        or not math.isfinite(numerical_tol)
        or numerical_tol < 0
    ):
        raise ValueError(
            "gain and numerical tolerance must be finite and >= 0"
        )
    if min_size < 1 or max_size < min_size or max_size >= n:
        raise ValueError("require 1 <= min_size <= max_size < residue count")
    cache = {}

    def scores(supports):
        keys = [tuple(sorted(s)) for s in supports]
        missing = list(dict.fromkeys(k for k in keys if k not in cache))
        if missing:
            values = (
                scorer.score_batch([list(k) for k in missing])
                if hasattr(scorer, "score_batch")
                else [scorer(list(k)) for k in missing]
            )
            if len(values) != len(missing):
                raise ValueError("scorer returned wrong number of results")
            for key, value in zip(missing, values):
                cache[key] = _measurement(value)
        return [cache[k] for k in keys]

    log = on_log if on_log is not None else (lambda *_: None)
    debug = getattr(on_log, "debug", None) or (lambda *_: None)
    log(f"incoming growth: {len(starts)} starts, max size {max_size}")
    runs, units, seen = [], [], set()
    for run_id, initial in enumerate(starts):
        done = done_runs or []
        prior = done[run_id] if run_id < len(done) else None
        if prior is not None and prior.get("initial") == sorted(
            set(int(r) for r in initial)
        ):
            support = list(prior["final"])
            reason = prior["stop_reason"]
            history, proposals = prior["history"], prior["proposals"]
            current = {
                k: v
                for k, v in history[-1].items()
                if k not in ("step", "added_residue", "residues")
            }
        else:
            support = sorted(set(int(r) for r in initial))
            if not support or support[0] < 0 or support[-1] >= n:
                raise ValueError("start must contain valid residue indices")
            if len(support) > max_size:
                raise ValueError("start exceeds max_size")
            current = scores([support])[0]
            debug(
                f"seed {run_id + 1}/{len(starts)} res "
                f"{numbering().text(support)}  nu_in {current['nu_in']:.3f}  "
                f"nu_out {current['nu_out']:.3f}"
            )
            history = [
                {
                    "step": 0,
                    "added_residue": None,
                    "residues": support.copy(),
                    **current,
                }
            ]
            proposals = []
            while len(support) < max_size:
                near = np.flatnonzero(graph[support].any(axis=0))
                frontier = sorted(set(near) - set(support))
                if not frontier:
                    reason = "no_frontier"
                    break
                values = scores([support + [int(r)] for r in frontier])
                best = min(
                    range(len(frontier)),
                    key=lambda i: (values[i]["nu_in"], int(frontier[i])),
                )
                gain = current["nu_in"] - values[best]["nu_in"]
                if baseline is not None:
                    k = len(support)
                    gain -= baseline(k) - baseline(k + 1)
                needed = min_gain if len(history) > 1 else max(
                    min_gain, start_min_gain
                )
                accept = gain > max(needed, numerical_tol)
                for i, (residue, value) in enumerate(zip(frontier, values)):
                    proposals.append(
                        {
                            "step": len(history),
                            "parent_residues": support.copy(),
                            "candidate_residue": int(residue),
                            "parent_nu_in": current["nu_in"],
                            "gain_in": current["nu_in"] - value["nu_in"],
                            "accepted": bool(accept and i == best),
                            **value,
                        }
                    )
                if not accept:
                    reason = "no_incoming_improvement"
                    debug(
                        f"stop at size {len(support)}: best +res "
                        f"{numbering().get(frontier[best]).label()} "
                        f"changes {'J_in' if baseline else 'nu_in'} "
                        f"by {-gain:+.3f} "
                        f"({len(frontier)} frontier)"
                    )
                    break
                residue = int(frontier[best])
                support = sorted(support + [residue])
                current = values[best]
                debug(
                    f"size {len(support):3d} +res "
                    f"{numbering().get(residue).label():>6}  nu_in "
                    f"{current['nu_in']:.3f} (gain {gain:.3f})  nu_out "
                    f"{current['nu_out']:.3f}  frontier {len(frontier)}"
                )
                history.append(
                    {
                        "step": len(history),
                        "added_residue": residue,
                        "residues": support.copy(),
                        **current,
                    }
                )
            else:
                reason = "max_size"
        eligible = len(support) >= min_size
        key = tuple(support)
        note = ""
        if not eligible:
            note = "  (< min size)"
        elif key in seen:
            note = "  (duplicate)"
        report = log if eligible and key not in seen else debug
        report(
            f"seed {run_id + 1}/{len(starts)}  size {len(support):3d}  "
            f"nu_in {current['nu_in']:.3f}  nu_out {current['nu_out']:.3f}  "
            f"{reason}{note}  res {numbering().text(support)}"
        )
        if eligible and key not in seen:
            seen.add(key)
            units.append(
                {
                    "unit": len(units),
                    "residues": support.copy(),
                    "size": len(support),
                    "source_run": run_id,
                    "stop_reason": reason,
                    **current,
                }
            )
        runs.append(
            {
                "run": run_id,
                "initial": history[0]["residues"],
                "final": support.copy(),
                "eligible": eligible,
                "stop_reason": reason,
                "history": history,
                "proposals": proposals,
            }
        )
        if on_run is not None:
            on_run(runs)
    if done_runs:
        log(f"growth resumed: {min(len(done_runs), len(starts))} of "
            f"{len(starts)} starts taken from the checkpoint")
    log(
        f"growth done: {len(units)} candidates (>= {min_size} residues) from "
        f"{len(starts)} starts, {len(cache)} supports scored "
        f"(--log-level debug shows every seed and step)"
    )
    return {
        "objective": "nu_in",
        "reference_subtracted": False,
        "outgoing_used_for_selection": False,
        "min_gain": min_gain,
        "start_min_gain": start_min_gain,
        "numerical_tol": numerical_tol,
        "units": units,
        "runs": runs,
        "n_scored": len(cache),
    }

