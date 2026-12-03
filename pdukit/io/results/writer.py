"""ResultsWriter: every file a run writes into its output directory.

``results.json`` is rewritten after every stage, so a job that runs out
of time keeps what it finished.  The other files are written when their
stage finishes:

    results.json            everything recorded so far (settings, data,
                            calibration, units, ...), with the
                            ``schema_version`` of its layout
    pdu_out.ppf             the resolved settings, as a parameter file
    calibration.json        thresholds and the size-matched baseline
    bootstrap_rho.npz       bootstrap draws of the pair coupling
    incoming_*.csv / .json  growth, merge, split and port tables
    residues.csv            residue index -> topology resid, chain, name
    residue_affinity*.csv   every residue's affinity to every unit
    membership_ensemble.*   co-membership over repeated searches
    global_mode_*.csv / ... mode recovery tables and report

The tables are written by the functions in `results.stage_files`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pdukit.io.ppf import PpfWriter
from pdukit.io.results import SCHEMA_VERSION, stage_files
from pdukit.io.results.jsonable import jsonable as _jsonable


class ResultsWriter:
    """Writes the files of one run into the directory ``out``."""

    def __init__(self, out, numbering=None):
        """Remember the output directory (it must exist).

        ``numbering`` (a `Numbering`, set once the data are loaded) adds
        topology ``resid``/``chain`` columns beside the 0-based residue
        index in every table; without it they read index + 1.
        """
        self.out = Path(out)
        self.numbering = numbering

    def write_residues(self, records):
        """Write ``residues.csv``: index, resid, chain, resname per residue."""
        from pdukit.io.tables import CsvWriter

        CsvWriter(self.out / "residues.csv").write(
            records, note="residue = 0-based index used inside pdukit; "
            "resid and chain as in the topology",
        )

    def save(self, results):
        """Rewrite ``results.json`` with everything recorded so far."""
        data = {"schema_version": SCHEMA_VERSION, **results}
        with (self.out / "results.json").open("w") as fh:
            json.dump(_jsonable(data), fh, indent=1, allow_nan=True)

    def write_ppf(self, text):
        """Write the resolved settings as ``pdu_out.ppf``."""
        PpfWriter.write(self.out / "pdu_out.ppf", text)

    def write_calibration(self, cal):
        """Write the calibration record as ``calibration.json``."""
        with (self.out / "calibration.json").open("w") as fh:
            json.dump(_jsonable(cal), fh, indent=1, allow_nan=True)

    def write_bootstrap(self, boot):
        """Save the bootstrap draws so port checks can be redone offline."""
        np.savez_compressed(
            self.out / "bootstrap_rho.npz",
            rho=np.asarray(boot, dtype=np.float32),
        )

    def write_incoming_tables(self, result):
        """Growth, candidate and proposal tables of the incoming growth."""
        stage_files.write_incoming_tables(
            self.out, result, numbering=self.numbering
        )

    def write_merge(self, merge):
        """Merge record and its tables."""
        stage_files.write_merge(self.out, merge, numbering=self.numbering)

    def write_split(self, result):
        """Split record and its tables."""
        stage_files.write_split(
            self.out, result, numbering=self.numbering
        )

    def write_classes(self, classes):
        """Core, port and bridge classes of the residues."""
        stage_files.write_classes(self.out, classes, numbering=self.numbering)

    def write_affinity(self, rows, summary):
        """Every residue's affinity to every unit, and a per-residue summary.

        ``residue_affinity.csv`` (residue x unit) and
        ``residue_affinity_summary.csv`` (one row per residue).
        """
        from pdukit.io.tables import CsvWriter
        from pdukit.model.numbering import Numbering

        num = self.numbering or Numbering.fallback()
        rows = [num.annotate(r) for r in rows]
        summary = [num.annotate(r) for r in summary]
        CsvWriter(self.out / "residue_affinity.csv").write(
            rows, note="change when the residue is in rather than out of the"
            " unit core; delta_nu_in < 0 and delta_cohesion > 0 = belongs",
        )
        flat = [
            {**r, "member_of": " ".join(map(str, r.get("member_of", [])))}
            for r in summary
        ]
        CsvWriter(self.out / "residue_affinity_summary.csv").write(flat)

    def write_ensemble(self, *, cores, extended, meta, **arrays):
        """Co-membership over the repeats of a membership ensemble.

        ``membership_ensemble.npz`` holds the mean co-membership, the
        number of repeats in which both residues were assigned, the
        per-repeat assignment and class codes, the seeds and the partner
        stability; ``membership_ensemble_cores.json`` keeps the ragged
        cores and the extended sets (core + ports) themselves, so
        either basis can be used afterwards.
        """
        np.savez_compressed(
            self.out / "membership_ensemble.npz",
            meta=json.dumps(meta), **arrays,
        )
        with (self.out / "membership_ensemble_cores.json").open("w") as fh:
            json.dump(
                {"meta": meta, "cores": cores, "extended": extended}, fh
            )

    def write_mode_recovery(self, report):
        """Global-mode recovery report and tables."""
        stage_files.write_mode_recovery(self.out, report)
