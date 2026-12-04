"""Per-residue records a run writes beside results.json, read back.

``membership_ensemble.npz`` (with ``membership_ensemble_cores.json``) is
written when a run repeats its search with several growth seeds
(``--ensemble-repeats``); ``residue_affinity_summary.csv`` holds each
residue's best and second unit.  Both are optional: older runs have
neither, and the readers then return None.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class MembershipRecord:
    """Co-membership of a run's residues over its repeated searches.

    ``comembership[i, j]`` is the share of repeats in which residues i and
    j sit in the same core, counted only over repeats in which both are in
    a core (NaN when that never happens).
    """

    comembership: np.ndarray
    n_valid: np.ndarray
    assigned: np.ndarray
    classes: np.ndarray
    n_units: np.ndarray
    seeds: np.ndarray
    partner_stability: np.ndarray
    meta: dict
    cores: list = field(default_factory=list)


class MembershipReader:
    """Read ``membership_ensemble.npz`` and its cores from a run folder."""

    FILE = "membership_ensemble.npz"
    CORES = "membership_ensemble_cores.json"

    def __init__(self, rundir):
        """Remember the run folder."""
        self.rundir = Path(rundir)

    def exists(self):
        """Return True when the run wrote a membership ensemble."""
        return (self.rundir / self.FILE).is_file()

    def read(self):
        """Return the `MembershipRecord`, or None for a run without one."""
        if not self.exists():
            return None
        with np.load(self.rundir / self.FILE, allow_pickle=False) as z:
            record = MembershipRecord(
                comembership=z["comembership"].astype(float),
                n_valid=z["n_valid"],
                assigned=z["assigned"],
                classes=z["classes"],
                n_units=z["n_units"],
                seeds=z["seeds"],
                partner_stability=z["partner_stability"].astype(float),
                meta=json.loads(str(z["meta"])),
            )
        path = self.rundir / self.CORES
        if path.is_file():
            with path.open() as fh:
                record.cores = json.load(fh).get("cores", [])
        return record


class AffinityReader:
    """Read ``residue_affinity_summary.csv`` (one row per residue)."""

    FILE = "residue_affinity_summary.csv"

    def __init__(self, rundir):
        """Remember the run folder."""
        self.rundir = Path(rundir)

    def read(self, n_res):
        """Return ``{column: array of length n_res}``, or None.

        Values that are blank or not numbers read as NaN; the ``residue``
        column gives the row each value goes to.
        """
        path = self.rundir / self.FILE
        if not path.is_file():
            return None
        with path.open() as fh:
            rows = list(
                csv.DictReader(ln for ln in fh if not ln.startswith("#"))
            )
        if not rows:
            return None
        cols = [c for c in rows[0] if c != "residue"]
        out = {c: np.full(n_res, np.nan) for c in cols}
        for row in rows:
            i = int(row["residue"])
            if not 0 <= i < n_res:
                continue
            for c in cols:
                try:
                    out[c][i] = float(row[c])
                except (TypeError, ValueError):
                    pass
        return out
