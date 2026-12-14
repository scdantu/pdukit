"""RunView: one run's units, residue classes and scores, ready to show."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path

import numpy as np

from pdukit.errors import PduError
from pdukit.io.results.membership import AffinityReader, MembershipReader
from pdukit.io.results.reader import ResultsReader
from pdukit.numerics.unit_coupling import (
    consensus_groups,
    display_order,
    row_change,
    unit_links,
)
from pdukit.viz.pymol import read_ca

CLASS_ORDER = ("core", "shared", "port", "bridge", "loose")
CLASS_TEXT = {
    "core": "core: inside one unit",
    "shared": "shared: in two unit cores",
    "port": "port: couples a unit to the rest",
    "bridge": "bridge: between units",
    "loose": "not assigned",
}
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}  # fmt: skip


class ColourMode(str, Enum):
    """What colours the structure."""

    CLASSES = "Residue classes"
    UNITS = "Units (this run)"
    CONSENSUS = "Units (consensus over seeds)"
    STABILITY = "Partner stability over seeds"
    ASSIGNED = "Share of seeds in a core"
    MARGIN = "Affinity margin (best minus second unit)"
    CHANGE = "Co-membership change vs run B"


SCORE_MODES = (
    ColourMode.STABILITY,
    ColourMode.ASSIGNED,
    ColourMode.MARGIN,
    ColourMode.CHANGE,
)


def find_runs(paths):
    """Expand folders into run folders (those holding a results.json).

    A path that is itself a run is kept; any other folder contributes the
    run folders directly inside it, in name order.
    """
    runs = []
    for p in map(Path, paths):
        if (p / "results.json").is_file():
            runs.append(p)
        elif p.is_dir():
            runs += sorted(
                d for d in p.iterdir() if (d / "results.json").is_file()
            )
    if not runs:
        raise PduError(
            f"no run folders (with results.json) in {', '.join(paths)}"
        )
    return runs


def _lag_label(ps):
    if not ps:
        return "?"
    return f"{ps:g} ps" if ps < 1000 else f"{ps / 1000:g} ns"


class RunView:
    """One run, read for display: units, classes, scores, matrices.

    Residue index ``i`` is the i-th residue of the run; ``pdb_resi[i]``
    is its number in the structure file (what the 3D view selects on)
    and ``number[i]`` the number shown, which ``first_residue`` can shift
    (for example 140 for synaptotagmin C2A numbered from 1 in the file).
    """

    def __init__(self, rundir, structure, first_residue=None, threshold=0.5):
        """Read the run folder and match its residues to the structure."""
        self.rundir = Path(rundir)
        self.name = self.rundir.name
        self.structure = Path(structure)
        self.structure_text = self.structure.read_text()
        self.results = ResultsReader.load(self.rundir)
        self.n_res = int(self.results["data"]["n_residues"])
        self._read_structure(first_residue)
        self._read_units()
        self.membership = MembershipReader(self.rundir).read()
        self.affinity = AffinityReader(self.rundir).read(self.n_res) or {}
        self.threshold = threshold
        self.consensus = []
        if self.membership is not None:
            self.consensus = consensus_groups(
                self.membership.comembership,
                n_valid=self.membership.n_valid,
                min_valid=self.min_valid(),
                assigned=self.membership.assigned.mean(axis=0),
                cut=threshold,
            )
        rho = self.results.get("predictive_graph", {}).get("rho")
        self.rho = np.asarray(rho, dtype=float) if rho is not None else None

    # ---- reading ---------------------------------------------------------

    def _read_structure(self, first_residue):
        ca = read_ca(self.structure)
        if len(ca) != self.n_res:
            raise PduError(
                f"{self.structure} has {len(ca)} CA atoms but run "
                f"{self.name} has {self.n_res} residues; use the structure "
                "the run was made from"
            )
        self.chain = [c[0] for c in ca]
        self.pdb_resi = [c[1] for c in ca]
        self.resname = [c[3] for c in ca]
        self.xyz = np.array([c[2] for c in ca], dtype=float)
        if first_residue is None:
            self.number = [
                int(re.match(r"-?\d+", r).group()) for r in self.pdb_resi
            ]
        else:
            self.number = [first_residue + i for i in range(self.n_res)]

    def _read_units(self):
        ports = self.results.ports() or {"units": [], "residues": []}
        self.units = [
            {
                "id": int(u["unit"]),
                "core": [int(i) for i in u.get("core", [])],
                "ports": [int(i) for i in u.get("ports", [])],
                "cohesion": u.get("cohesion_core"),
                "nu_in": u.get("nu_in_core"),
                "nu_out": u.get("nu_out_core"),
            }
            for u in ports.get("units", [])
        ]
        self.classes = np.array(["loose"] * self.n_res, dtype=object)
        for row in ports.get("residues", []):
            self.classes[int(row["residue"])] = row["cls"]
        self.unit_of = np.full(self.n_res, -1)
        self.port_of = np.full(self.n_res, -1)
        for u in self.units:
            for i in u["core"]:
                if self.unit_of[i] < 0:
                    self.unit_of[i] = u["id"]
            for i in u["ports"]:
                if self.port_of[i] < 0:
                    self.port_of[i] = u["id"]

    # ---- labels and selection --------------------------------------------

    def label(self, i):
        """Return a residue label such as ``L99``."""
        return f"{AA3.get(self.resname[i], 'X')}{self.number[i]}"

    def labels(self):
        """Return the labels of all residues, in run order."""
        return [self.label(i) for i in range(self.n_res)]

    def parse(self, text):
        """Return residue indices for text like ``99, 103-107 L121``.

        Numbers are the displayed residue numbers; a leading amino-acid
        letter is ignored.  Unknown numbers are skipped.
        """
        where = {n: i for i, n in enumerate(self.number)}
        out = []
        for a, b in re.findall(r"[A-Za-z]?(-?\d+)(?:\s*-\s*(\d+))?", text):
            lo = int(a)
            hi = int(b) if b else lo
            out += [where[n] for n in range(lo, hi + 1) if n in where]
        return sorted(set(out))

    # ---- summaries -------------------------------------------------------

    def summary(self):
        """Return the headline numbers of the run as a dictionary."""
        a = self.results.get("args", {})
        lag_ps = float(a.get("lag") or 0) * float(a.get("frame_ps") or 0)
        if a.get("rse_mode") == "fixed":
            k = a.get("rse_components")
        else:
            k = (self.results.get("tica_spectrum") or {}).get("kept")
        out = {
            "lag": _lag_label(lag_ps),
            "K": k,
            "units": len(self.units),
            "seeds": 1,
        }
        m = self.membership
        if m is not None:
            n = np.asarray(m.n_units)
            out.update(
                seeds=int(n.size),
                cores_median=float(np.median(n)),
                cores_min=int(n.min()),
                cores_max=int(n.max()),
                in_core=float(np.mean(m.assigned)),
                stability=float(np.nanmedian(m.partner_stability)),
                consensus=len(self.consensus),
            )
        return out

    def table(self):
        """Return one row per residue as a pandas DataFrame."""
        import pandas as pd

        group = self.consensus_index()
        m = self.membership
        rows = {
            "residue": self.labels(),
            "class": list(self.classes),
            "unit": [u if u >= 0 else None for u in self.unit_of],
            "consensus unit": [g if g >= 0 else None for g in group],
        }
        if m is not None:
            rows["partner stability"] = np.round(m.partner_stability, 3)
            rows["share in a core"] = np.round(m.assigned.mean(axis=0), 3)
        if self.affinity:
            rows["affinity margin"] = np.round(self.margin(), 4)
            if "nu_effective_units" in self.affinity:
                rows["effective units"] = np.round(
                    self.affinity["nu_effective_units"], 2
                )
        return pd.DataFrame(rows)

    def units_table(self):
        """Return one row per unit of this run as a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "unit": u["id"],
                    "core size": len(u["core"]),
                    "ports": len(u["ports"]),
                    "cohesion": u["cohesion"],
                    "inflow (nu_in)": u["nu_in"],
                    "outflow (nu_out)": u["nu_out"],
                    "core": " ".join(
                        self.label(i) for i in sorted(u["core"])
                    ),
                }
                for u in self.units
            ]
        )

    # ---- scores ----------------------------------------------------------

    def consensus_index(self):
        """Return each residue's consensus group (-1 for none)."""
        out = np.full(self.n_res, -1)
        for g, members in enumerate(self.consensus):
            for i in members:
                if out[i] < 0:
                    out[i] = g
        return out

    def margin(self):
        """Return best minus second unit affinity (change in nu_in)."""
        a = self.affinity
        if "nu_best" not in a or "nu_second" not in a:
            return np.full(self.n_res, np.nan)
        return a["nu_best"] - a["nu_second"]

    def scores(self, mode, other=None):
        """Return the per-residue values a score colouring shows.

        NaN marks residues without a value.  ``other`` is run B for the
        change colouring and must have the same residues.
        """
        nan = np.full(self.n_res, np.nan)
        m = self.membership
        if mode == ColourMode.STABILITY:
            return m.partner_stability if m is not None else nan
        if mode == ColourMode.ASSIGNED:
            return m.assigned.mean(axis=0) if m is not None else nan
        if mode == ColourMode.MARGIN:
            return self.margin()
        if mode == ColourMode.CHANGE:
            return self.change(other)
        raise PduError(f"{mode!r} is not a score colouring")

    def change(self, other):
        """Per residue, mean |C_this - C_other| over its partners."""
        if (
            other is None
            or self.membership is None
            or other.membership is None
            or other.n_res != self.n_res
        ):
            return np.full(self.n_res, np.nan)
        return row_change(
            self.membership.comembership, other.membership.comembership
        )

    def matrix_order(self):
        """Residue order for the co-membership map (consensus groups)."""
        return display_order(self.consensus, self.n_res)

    def min_valid(self):
        """Repeats a pair must be seen in (half the seeds, at least 1)."""
        if self.membership is None:
            return 1
        return max(1, int(np.ceil(0.5 * len(self.membership.n_units))))

    def partners(self, i, cut=0.5, top=20):
        """Residues most often in a core with i (at least ``cut``).

        Only pairs seen in at least half the seeds count.  At most
        ``top`` of them, the most frequent first.
        """
        if self.membership is None:
            return []
        row = np.nan_to_num(self.membership.comembership[i], nan=0.0)
        row[self.membership.n_valid[i] < self.min_valid()] = 0.0
        row[i] = 0.0
        idx = np.flatnonzero(row >= cut)
        idx = idx[np.argsort(-row[idx], kind="stable")][:top]
        return [int(j) for j in idx]

    def links(self, groups, keep=1 / 3):
        """Strongest directed couplings between groups of residues.

        Returns ``[(a, b, value)]`` for the top ``keep`` share of the
        group pairs, from the mean of rho from a's members into b's.
        """
        if self.rho is None or len(groups) < 2:
            return []
        L = unit_links(self.rho, groups)
        pairs = [
            (a, b, float(L[a, b]))
            for a in range(len(groups))
            for b in range(len(groups))
            if a != b and np.isfinite(L[a, b])
        ]
        pairs.sort(key=lambda p: -p[2])
        return pairs[: max(1, int(round(keep * len(pairs))))]

    def centroid(self, members):
        """Return the mean CA position of some residues."""
        return self.xyz[list(members)].mean(axis=0)
