"""Residue numbering: the topology's own residue numbers beside the index.

Inside the pipeline every residue is a 0-based index into the selected
C-alpha atoms.  People think in the numbers of the structure file (T4L
Leu99, Syt1 C2A Lys189), so every table also carries ``resid`` and
``chain`` read from the topology at load time.  Nothing is hard-coded:
a run on a structure numbered from 140 reports 140, ..., by construction.

Planted and synthetic systems have no topology; they, and results written
before the numbering was recorded, fall back to ``resid = index + 1`` with
an empty chain.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResidueId:
    """One residue as the topology names it."""

    resid: int
    chain: str = ""
    resname: str = ""

    def label(self):
        """``A:99`` with a chain, ``99`` without."""
        return f"{self.chain}:{self.resid}" if self.chain else str(self.resid)


class Numbering:
    """Map 0-based residue indices to topology residue numbers and chains.

    ``Numbering(records)`` takes one record per residue, in index order,
    with ``resid`` and optional ``chain`` and ``resname``.  An index
    beyond the records (or a numbering built with ``fallback()``) is
    numbered ``index + 1`` with an empty chain.
    """

    def __init__(self, records=None, source="topology"):
        """Remember the records; ``source`` says where they came from."""
        self.ids = [
            ResidueId(
                int(r["resid"]),
                str(r.get("chain") or ""),
                str(r.get("resname") or ""),
            )
            for r in (records or [])
        ]
        self.source = source if records else "index + 1"

    @classmethod
    def fallback(cls):
        """Numbering without a topology: resid = index + 1, no chain."""
        return cls(None)

    @classmethod
    def from_any(cls, records, n_res=None):
        """Build from records that match ``n_res`` residues, else fall back."""
        if records and (n_res is None or len(records) == int(n_res)):
            return cls(records)
        return cls.fallback()

    def __len__(self):
        """Return how many residues have a recorded topology number."""
        return len(self.ids)

    def __bool__(self):
        """Return True: a numbering always works (it falls back to i + 1)."""
        return True

    def get(self, i):
        """Return the ResidueId of index ``i``."""
        i = int(i)
        if 0 <= i < len(self.ids):
            return self.ids[i]
        return ResidueId(i + 1)

    def resid(self, i):
        """Topology residue number of index ``i``."""
        return self.get(i).resid

    def chain(self, i):
        """Chain of index ``i`` ('' when the topology has none)."""
        return self.get(i).chain

    def resids(self, indices):
        """Topology residue numbers of a list of indices."""
        return [self.resid(i) for i in indices]

    def labels(self, indices):
        """``A:99``-style labels of a list of indices."""
        return [self.get(i).label() for i in indices]

    def text(self, indices):
        """Space-joined labels, for log lines."""
        return " ".join(self.labels(indices))

    def records(self, n_res=None):
        """One dict per residue: residue (index), resid, chain, resname."""
        n = len(self.ids) if n_res is None else int(n_res)
        return [
            {
                "residue": i,
                "resid": self.get(i).resid,
                "chain": self.get(i).chain,
                "resname": self.get(i).resname,
            }
            for i in range(n)
        ]

    def summary(self):
        """One line for the log: range of numbers per chain."""
        if not self.ids:
            return "residue numbering: none in the topology, resid = index + 1"
        chains = {}
        for r in self.ids:
            chains.setdefault(r.chain, []).append(r.resid)
        parts = [
            (f"chain {c} " if c else "") + f"{min(v)}-{max(v)} ({len(v)})"
            for c, v in chains.items()
        ]
        return (
            "residue numbering from the topology: "
            + ", ".join(parts)
            + "; tables carry resid and chain beside the 0-based residue"
        )

    def annotate(self, row, single=("residue",), lists=()):
        """Return a copy of ``row`` with topology numbers added.

        Each key in ``single`` holding one index gets ``<key>`` ->
        ``resid``/``chain`` (for ``residue``) or ``<key>_resid`` (others),
        placed right after it.  Each key in ``lists`` holding a list of
        indices (or a space-separated string of them) gets
        ``<key>_resid`` with the numbers.  Absent or empty keys are left out.
        """
        out = {}
        for k, v in row.items():
            out[k] = v
            if k in single and v not in (None, ""):
                try:
                    i = int(v)
                except (TypeError, ValueError):
                    continue
                if k == "residue":
                    out["resid"] = self.resid(i)
                    out["chain"] = self.chain(i)
                else:
                    out[f"{k}_resid"] = self.resid(i)
            elif k in lists and v not in (None, ""):
                idx = (
                    [int(x) for x in v.split()]
                    if isinstance(v, str)
                    else [int(x) for x in v]
                )
                out[f"{k}_resid"] = self.resids(idx)
        return out


_CURRENT = Numbering.fallback()


def set_current(numbering):
    """Make ``numbering`` the one log lines of this run use."""
    global _CURRENT
    _CURRENT = numbering if numbering is not None else Numbering.fallback()


def current():
    """Return the numbering the log lines of the current run use."""
    return _CURRENT


def insert_after(fields, key, new):
    """Field list with ``new`` names inserted after ``key`` (if present)."""
    out = []
    for f in fields:
        out.append(f)
        if f == key:
            out.extend(n for n in new if n not in fields)
    return out
