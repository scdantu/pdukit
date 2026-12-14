"""The pdu ensemble tables (pdukit.analysis.ensemble)."""

import csv
import json

import numpy as np
import pytest

from pdukit.analysis.ensemble import (
    EnsembleRun,
    assemble,
    build_grid,
    main,
    write_tables,
)
from pdukit.io.tables import CsvWriter  # noqa: F401  (writer availability)

N_RES = 8


def write_run(folder, *, cores, extended=None, lag=1, frame_ps=100.0,
              replicas=(0, 1), seeds=(0, 1000)):
    """Write the two files a run leaves for the ensemble analysis."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "lag": lag, "frame_ps": frame_ps, "stride": 1,
        "discovery_replicas": list(replicas), "n_replicas": len(replicas),
        "n_res": N_RES, "seeds": list(seeds), "seed_step": 1000,
        "classes": ["core", "shared", "port", "bridge", "loose"],
    }
    R = len(cores)
    assigned = np.zeros((R, N_RES), dtype=bool)
    for r, sets in enumerate(cores):
        for unit in sets:
            assigned[r, list(unit)] = True
    np.savez_compressed(
        folder / "membership_ensemble.npz",
        meta=json.dumps(meta),
        assigned=assigned,
        classes=np.where(assigned, 0, 4).astype(np.int8),
        n_units=np.array([len(c) for c in cores], dtype=np.int16),
        seeds=np.array(seeds, dtype=np.int64),
        partner_stability=np.ones(N_RES),
    )
    (folder / "membership_ensemble_cores.json").write_text(json.dumps(
        {"meta": meta, "cores": cores, "extended": extended or cores}
    ))
    return folder


TOGETHER = [[[0, 1, 2, 3], [4, 5, 6, 7]]] * 2
APART = [[[0, 1], [2, 3], [4, 5], [6, 7]]] * 2


def test_run_reads_its_place_on_the_grid(tmp_path):
    run = EnsembleRun(write_run(tmp_path / "a", cores=TOGETHER, lag=5))
    assert run.lag_ps == 500.0
    assert run.group == "0,1"
    assert run.n_res == N_RES and len(run.cores) == 2


def test_basis_extended_uses_the_wider_sets(tmp_path):
    folder = write_run(tmp_path / "a", cores=APART,
                       extended=[[[0, 1, 2, 3], [4, 5, 6, 7]]] * 2)
    assert EnsembleRun(folder, basis="core").cores == APART
    assert EnsembleRun(folder, basis="extended").cores[0][0] == [0, 1, 2, 3]


def test_two_runs_sharing_a_seed_are_rejected(tmp_path):
    runs = [EnsembleRun(write_run(tmp_path / n, cores=TOGETHER))
            for n in ("a", "b")]
    with pytest.raises(ValueError, match="share seeds"):
        build_grid(runs)


def test_seeds_split_over_two_jobs_make_one_cell(tmp_path):
    a = EnsembleRun(write_run(tmp_path / "a", cores=TOGETHER,
                              seeds=(0, 1000)))
    b = EnsembleRun(write_run(tmp_path / "b", cores=TOGETHER,
                              seeds=(2000, 3000)))
    lags, groups, cells = build_grid([a, b])
    assert len(lags) == 1 and len(groups) == 1
    assert len(cells[(0, 0)]) == 2
    X, V, (_, _, seeds, _, _) = assemble([a, b])
    assert seeds == [0, 1000, 2000, 3000] and V.all()


def test_assemble_places_seeds_by_value(tmp_path):
    a = EnsembleRun(write_run(tmp_path / "a", cores=TOGETHER, lag=1,
                              seeds=(0, 1000)))
    b = EnsembleRun(write_run(tmp_path / "b", cores=APART, lag=2,
                              seeds=(0, 2000)))
    X, V, (lags, groups, seeds, iu, cells) = assemble([a, b])
    assert lags == [100.0, 200.0] and groups == ["0,1"]
    assert seeds == [0, 1000, 2000]
    # pair (0, 2): together at the short lag, apart at the long one
    p = [k for k, (i, j) in enumerate(zip(iu[0], iu[1]))
         if (i, j) == (0, 2)][0]
    assert X[p, 0, 0, 0] == 1 and X[p, 1, 0, 0] == 0
    assert V[p, 0, 0, 2] == 0          # seed 2000 is absent from run a


def test_mismatched_residue_counts_are_rejected(tmp_path):
    a = EnsembleRun(write_run(tmp_path / "a", cores=TOGETHER))
    b = EnsembleRun(write_run(tmp_path / "b", cores=TOGETHER, lag=2))
    b.n_res = N_RES + 1
    with pytest.raises(ValueError, match="residues"):
        assemble([a, b])


def test_tables_name_a_lag_dependent_pair_adaptive(tmp_path):
    runs = [
        EnsembleRun(write_run(tmp_path / "a", cores=TOGETHER * 4, lag=1,
                              seeds=tuple(range(8)))),
        EnsembleRun(write_run(tmp_path / "b", cores=APART * 4, lag=2,
                              seeds=tuple(range(8)))),
    ]
    paths, verdict, _ = write_tables(runs, tmp_path / "t", n_perm=60)
    assert [p.name for p in paths] == [
        "ensemble_pairs.csv", "ensemble_residues.csv", "ensemble_grid.csv"
    ]
    rows = _read(paths[0])
    pair = _find(rows, "0", "2")          # together only at the short lag
    assert pair["verdict"] == "adaptive"
    assert float(pair["share_lag"]) > 0.9
    same = _find(rows, "0", "1")          # together at both lags
    assert same["verdict"] == "pinned" and float(same["mean_C"]) == 1.0


def test_residue_table_has_a_row_per_residue(tmp_path):
    runs = [
        EnsembleRun(write_run(tmp_path / "a", cores=TOGETHER * 4, lag=1,
                              seeds=tuple(range(8)))),
        EnsembleRun(write_run(tmp_path / "b", cores=TOGETHER * 4, lag=2,
                              seeds=tuple(range(8)))),
    ]
    paths, _, _ = write_tables(runs, tmp_path / "t", n_perm=20)
    rows = _read(paths[1])
    assert len(rows) == N_RES
    assert rows[0]["verdict"] == "chassis"
    # every residue is assigned in every repeat, so all 7 others are
    # observed partners: "never together" is evidence, "unassigned" is not
    assert int(rows[0]["n_partners"]) == N_RES - 1
    # but only its 3 unit-mates are companions, and a small tight core
    # must not be drowned by the four residues it is never with
    assert int(rows[0]["n_companions"]) == 3


def test_main_skips_runs_without_an_ensemble(tmp_path, capsys):
    write_run(tmp_path / "a", cores=TOGETHER)
    (tmp_path / "plain").mkdir()
    code = main([str(tmp_path / "a"), str(tmp_path / "plain"),
                 "-o", str(tmp_path / "t")])
    out = capsys.readouterr().out
    assert code == 0 and "skipped" in out and "one run" in out
    assert not (tmp_path / "t" / "ensemble_pairs.csv").exists()
    assert main([str(tmp_path / "plain"), "-o", str(tmp_path / "u")]) == 1


def test_main_writes_the_tables(tmp_path, capsys):
    write_run(tmp_path / "a", cores=TOGETHER * 4, lag=1,
              seeds=tuple(range(8)))
    write_run(tmp_path / "b", cores=APART * 4, lag=2, seeds=tuple(range(8)))
    code = main([str(tmp_path / "a"), str(tmp_path / "b"),
                 "-o", str(tmp_path / "t"), "--n-perm", "20"])
    assert code == 0
    out = capsys.readouterr().out
    assert "2 lags x 1 replica groups x 8 seeds" in out
    assert (tmp_path / "t" / "ensemble_pairs.csv").is_file()


def _read(path):
    import csv

    with open(path) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _find(rows, i, j):
    for row in rows:
        if row["i"] == i and row["j"] == j:
            return row
    raise AssertionError(f"pair {i},{j} not in the table")


def test_a_small_tight_core_is_still_a_chassis(tmp_path):
    """Four residues always together, four never: both are pinned pairs.

    Ranking a residue's ten strongest partners would mix its three
    companions with residues it is reliably apart from, so the verdict
    uses the companions alone.
    """
    runs = [
        EnsembleRun(write_run(tmp_path / "a", cores=TOGETHER * 4, lag=1,
                              seeds=tuple(range(8)))),
        EnsembleRun(write_run(tmp_path / "b", cores=TOGETHER * 4, lag=2,
                              seeds=tuple(range(8)))),
    ]
    paths, _, _ = write_tables(runs, tmp_path / "t", n_perm=20)
    rows = _read(paths[1])
    assert [r["verdict"] for r in rows] == ["chassis"] * N_RES
    assert int(rows[0]["companions_pinned"]) == 3


def test_too_few_companions_is_undecided_not_loose(tmp_path):
    """A residue alone in its core cannot be judged, which is not the
    same as being loose."""
    singles = [[[0, 1], [2], [3], [4], [5], [6], [7]]] * 8
    runs = [
        EnsembleRun(write_run(tmp_path / "a", cores=singles, lag=1,
                              seeds=tuple(range(8)))),
        EnsembleRun(write_run(tmp_path / "b", cores=singles, lag=2,
                              seeds=tuple(range(8)))),
    ]
    paths, _, _ = write_tables(runs, tmp_path / "t", n_perm=20)
    rows = _read(paths[1])
    assert rows[0]["verdict"] == "undecided"
    assert int(rows[0]["n_companions"]) == 1


def test_one_run_writes_membership_tables(tmp_path):
    """One run is enough for the per-residue and per-group tables."""
    cores = [[[0, 1, 2, 3], [4, 5, 6, 7]]] * 3 + [[[0, 1, 2], [4, 5, 6]]]
    folder = write_run(tmp_path / "solo", cores=cores,
                       seeds=(0, 1000, 2000, 3000))
    out = tmp_path / "tables"
    assert main([str(folder), "-o", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "solo_membership_residues.csv")))
    assert len(rows) == N_RES
    assert float(rows[3]["assigned_rate"]) == 0.75
    assert rows[0]["consensus_group"] != rows[4]["consensus_group"]
    groups = list(csv.DictReader(open(out / "solo_membership_groups.csv")))
    assert sorted(g["residues"] for g in groups) == ["0 1 2 3", "4 5 6 7"]
    assert not (out / "ensemble_pairs.csv").exists()
