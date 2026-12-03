"""Topology residue numbers beside the 0-based index (1.0.5a6)."""

import csv
from pathlib import Path

import pytest

from pdukit.io.results import stage_files
from pdukit.model.numbering import Numbering, insert_after

PARAMS = Path(__file__).parents[1] / "params"


def _rows(path):
    with Path(path).open() as fh:
        return list(
            csv.DictReader(line for line in fh if not line.startswith("#"))
        )


def test_numbering_records_and_fallback():
    """Records map index -> resid/chain; anything else is index + 1."""
    num = Numbering([{"resid": 140, "chain": "B"}, {"resid": 141}])
    assert num.resid(0) == 140 and num.chain(0) == "B"
    assert num.resid(1) == 141 and num.chain(1) == ""
    assert num.resid(5) == 6  # beyond the records
    assert num.labels([0, 1]) == ["B:140", "141"]
    fb = Numbering.fallback()
    assert fb.resid(0) == 1 and fb.chain(0) == ""
    # records of the wrong length are not trusted
    assert Numbering.from_any([{"resid": 9}], n_res=3).resid(0) == 1


def test_annotate_adds_twins_beside_index():
    """resid/chain after ``residue``; ``<list>_resid`` for residue lists."""
    num = Numbering([{"resid": 10 + i, "chain": "A"} for i in range(5)])
    row = num.annotate(
        {"residue": 2, "residues": "0 4", "core": [1, 3], "x": 1},
        lists=("residues", "core"),
    )
    assert list(row)[:3] == ["residue", "resid", "chain"]
    assert row["resid"] == 12 and row["chain"] == "A"
    assert row["residues_resid"] == [10, 14]
    assert row["core_resid"] == [11, 13]
    assert insert_after(["a", "b", "c"], "b", ["b2"]) == ["a", "b", "b2", "c"]


def test_stage_tables_carry_resid(tmp_path):
    """The class table and the merge frequency table use the numbering."""
    num = Numbering([{"resid": 140 + i, "chain": "A"} for i in range(4)])
    stage_files.write_classes(
        tmp_path,
        {
            "residues": [{"residue": 3, "cls": "core", "unit": 0}],
            "units": [],
        },
        numbering=num,
    )
    row = _rows(tmp_path / "incoming_residue_classes.csv")[0]
    assert row["residue"] == "3" and row["resid"] == "143"
    assert row["chain"] == "A"


def test_run_on_renumbered_topology(tmp_path):
    """A structure numbered from 140 (chain B) is reported as 140..."""
    pytest.importorskip("MDAnalysis")
    from pdukit import Cog, Config, Ensemble

    ens = Ensemble.demo(tmp_path / "data", frames=600)
    top = Path(ens.topology)
    lines = []
    for line in top.read_text().splitlines():
        if line.startswith("ATOM"):
            resid = int(line[22:26]) + 139
            line = line[:21] + "B" + f"{resid:4d}" + line[26:]
        lines.append(line)
    renum = tmp_path / "renum.pdb"
    renum.write_text("\n".join(lines) + "\n")
    ens = Ensemble(ens.trajectories, renum, name="renum")
    cfg = Config.from_ppf(PARAMS / "tutorial.ppf")
    cfg.feature_cache = str(tmp_path / "cache")
    res = Cog(cfg).run(ens, out=tmp_path / "run")
    run = tmp_path / "run"
    rows = _rows(run / "residues.csv")
    assert len(rows) == 40
    assert rows[0]["resid"] == "140" and rows[0]["chain"] == "B"
    assert res.results["residues"][39]["resid"] == 179
    classes = _rows(run / "incoming_residue_classes.csv")
    assert classes
    for r in classes:
        assert int(r["resid"]) == int(r["residue"]) + 140
    # 1.0.5a6: readable cache names and the package version in the banner
    names = [p.name for p in (tmp_path / "cache").glob("feats_*.npz")]
    assert names and all(n.startswith("feats_renum_lag") for n in names)
    assert res.results.get("pdukit_version")
    first = (run / "pdu.log").read_text().splitlines()[0]
    assert "pdukit " in first and "COG" in first
