"""The interactive viewer: readers, RunView, StructureScene, pdu view."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pdukit.io.results.membership import AffinityReader, MembershipReader
from pdukit.numerics.ensemble import partner_stability, stack_repeats
from pdukit.numerics.unit_coupling import (
    consensus_groups,
    consensus_units,
    display_order,
    row_change,
    unit_links,
)

N = 12
CORES = [[[0, 1, 2, 3, 4], [6, 7, 8, 9, 10]],
         [[0, 1, 2, 3], [5, 6, 7, 8, 9, 10]],
         [[0, 1, 2, 3, 4], [6, 7, 8, 9]]]


def _pdb(path, n=N, start=1):
    lines = []
    for i in range(n):
        x, y, z = 3.8 * i, 0.5 * (i % 2), 0.0
        lines.append(
            f"ATOM  {i + 1:5d}  CA  ALA A{start + i:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def make_run(folder, seed=0, cores=CORES):
    """Write a small run folder with every file the viewer reads."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    results = {
        "schema_version": 1,
        "data": {"n_residues": N},
        "args": {"lag": 5, "frame_ps": 100.0, "rse_mode": "fixed",
                 "rse_components": 4},
        "predictive_graph": {"rho": rng.random((N, N)).tolist()},
    }
    (folder / "results.json").write_text(json.dumps(results))
    ports = {
        "units": [
            {"unit": 0, "core": [0, 1, 2, 3, 4], "ports": [5],
             "cohesion_core": 0.9, "nu_in_core": 3.0, "nu_out_core": 1.0},
            {"unit": 1, "core": [6, 7, 8, 9, 10], "ports": [],
             "cohesion_core": 0.8, "nu_in_core": 2.0, "nu_out_core": 0.5},
        ],
        "residues": [{"residue": i, "cls": "core"} for i in range(5)]
        + [{"residue": 5, "cls": "port"}]
        + [{"residue": i, "cls": "core"} for i in range(6, 11)]
        + [{"residue": 11, "cls": "loose"}],
    }
    (folder / "incoming_ports.json").write_text(json.dumps(ports))
    C, n_valid, assigned = stack_repeats(cores, N)
    np.savez(
        folder / "membership_ensemble.npz",
        meta=json.dumps({"n_res": N, "lag": 5, "frame_ps": 100.0}),
        comembership=C, n_valid=n_valid, assigned=assigned,
        classes=np.zeros((len(cores), N), dtype=np.int8),
        n_units=np.array([len(c) for c in cores], dtype=np.int16),
        seeds=np.arange(len(cores)) * 1000,
        partner_stability=partner_stability(cores, N),
    )
    (folder / "membership_ensemble_cores.json").write_text(
        json.dumps({"cores": cores})
    )
    rows = ["residue,nu_best,nu_second,nu_effective_units"]
    rows += [f"{i},{0.1 + 0.01 * i},0.02,1.0" for i in range(N)]
    (folder / "residue_affinity_summary.csv").write_text(
        "# test\n" + "\n".join(rows) + "\n"
    )
    return folder


@pytest.fixture
def run(tmp_path):
    """A run folder and its structure."""
    return make_run(tmp_path / "runA"), _pdb(tmp_path / "prot.pdb")


# ---- readers and numerics -------------------------------------------------


def test_readers(run):
    folder, _ = run
    rec = MembershipReader(folder).read()
    assert rec.comembership.shape == (N, N)
    assert len(rec.cores) == 3
    aff = AffinityReader(folder).read(N)
    assert aff["nu_best"][3] == pytest.approx(0.13)
    assert MembershipReader(folder / "missing").read() is None
    assert AffinityReader(folder / "missing").read(N) is None


def test_consensus_and_order():
    C, n_valid, _ = stack_repeats(CORES, N)
    # residue 5 is in a core in one repeat only: it must not join
    groups = consensus_units(C, 0.9, 4, n_valid=n_valid, min_valid=2)
    assert groups == [[0, 1, 2, 3, 4], [6, 7, 8, 9, 10]]
    loose = consensus_units(C, 0.9, 4)
    assert [5, 6, 7, 8, 9, 10] in loose
    order = display_order(groups, N)
    assert sorted(order.tolist()) == list(range(N))


def test_consensus_groups_average_linkage():
    """The reported rule: average linkage on 1 - C, cut 0.5."""
    C, n_valid, assigned = stack_repeats(CORES, N)
    rate = assigned.mean(axis=0)
    groups = consensus_groups(C, n_valid=n_valid, min_valid=2,
                              assigned=rate, cut=0.5)
    assert groups == [[0, 1, 2, 3, 4], [6, 7, 8, 9, 10]]   # 5: one repeat only
    # one strong pair does not chain two blocks together
    B = np.zeros((8, 8))
    B[:4, :4] = B[4:, 4:] = 1.0
    B[3, 4] = B[4, 3] = 1.0
    assert consensus_groups(B, cut=0.5) == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_row_change_and_links():
    A, _, _ = stack_repeats(CORES, N)
    assert np.nanmax(row_change(A, A)) == 0.0
    rho = np.ones((N, N))
    L = unit_links(rho, [[0, 1], [2, 3]])
    assert L[0, 1] == 1.0 and np.isnan(L[0, 0])


# ---- RunView and the scene ------------------------------------------------


def test_runview(run):
    from pdukit.viz.viewer.model import ColourMode, RunView

    folder, pdb = run
    v = RunView(folder, pdb)
    s = v.summary()
    assert s["lag"] == "500 ps" and s["K"] == 4 and s["seeds"] == 3
    assert v.parse("3, 5-6 A9") == [2, 4, 5, 8]
    t = v.table()
    assert len(t) == N and "partner stability" in t.columns
    assert v.classes[5] == "port" and v.unit_of[0] == 0
    for mode in (ColourMode.STABILITY, ColourMode.ASSIGNED,
                 ColourMode.MARGIN):
        assert v.scores(mode).shape == (N,)
    assert np.isnan(v.scores(ColourMode.CHANGE)).all()
    assert v.partners(0)[:3] == [1, 2, 3]


def test_runview_numbering_and_mismatch(tmp_path, run):
    from pdukit.errors import PduError
    from pdukit.viz.viewer.model import RunView

    folder, pdb = run
    v = RunView(folder, pdb, first_residue=140)
    assert v.label(0) == "A140" and v.parse("141") == [1]
    with pytest.raises(PduError, match="CA atoms"):
        RunView(folder, _pdb(tmp_path / "short.pdb", n=5))


def test_scene_every_mode(tmp_path, run):
    from pdukit.viz.viewer.model import ColourMode, RunView
    from pdukit.viz.viewer.scene import SceneOptions, StructureScene

    folder, pdb = run
    a = RunView(folder, pdb)
    b = RunView(make_run(tmp_path / "runB", seed=1, cores=CORES[::-1]), pdb)
    for mode in ColourMode:
        opt = SceneOptions(mode=mode, selection=(2,), partners=(1, 3),
                           show_links=True, side_chains=True)
        page = StructureScene(a, opt, other=b).html()
        assert "$3Dmol.createViewer" in page and 'id="legend"' in page
    js = tmp_path / "3Dmol-min.js"
    js.write_text("/* local */")
    page = StructureScene(a, SceneOptions(), js=js).html()
    assert "/* local */" in page and "cdn.jsdelivr" not in page


def test_find_runs(tmp_path, run):
    from pdukit.errors import PduError
    from pdukit.viz.viewer.model import find_runs

    folder, _ = run
    assert find_runs([str(folder.parent)]) == [folder]
    with pytest.raises(PduError):
        find_runs([str(tmp_path / "empty")])


# ---- command and app --------------------------------------------------------


def test_view_command(run):
    from pdukit.cli.view import build_command, build_parser

    folder, pdb = run
    args = build_parser().parse_args(
        [str(folder), "--pdb", str(pdb), "--first-residue", "140"]
    )
    cmd = build_command(args)
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert Path(cmd[4]).is_file() and cmd[4].endswith("app.py")
    assert cmd[cmd.index("--first-residue") + 1] == "140"


def test_app_runs(tmp_path, run, monkeypatch):
    pytest.importorskip("plotly")
    testing = pytest.importorskip("streamlit.testing.v1")
    from pdukit.viz.viewer.model import ColourMode

    folder, pdb = run
    other = make_run(tmp_path / "runB", seed=1, cores=CORES[::-1])
    app = Path(__file__).resolve().parents[1] / "viz" / "viewer" / "app.py"
    monkeypatch.setattr(
        sys, "argv", ["app.py", str(folder), str(other), "--pdb", str(pdb)]
    )
    at = testing.AppTest.from_file(str(app), default_timeout=60)
    at.run()
    assert not at.exception
    at.text_input[0].set_value("2-4").run()
    assert not at.exception
    at.selectbox[1].set_value(str(other)).run()
    at.radio[0].set_value(ColourMode.CHANGE).run()
    assert not at.exception


# ---- colours and the PyMOL export ------------------------------------------


def test_palette_presets_and_json():
    from pdukit.errors import PduError
    from pdukit.viz.viewer.palette import PRESETS, Palette

    for pal in PRESETS.values():
        pal.check()
    pal = PRESETS["Okabe-Ito (colour-blind safe)"].copy(protein="#123456")
    back = Palette.from_json(pal.to_json())
    assert back.protein == "#123456" and back.units == pal.units
    assert back.unit(len(back.units)) == back.units[0]
    with pytest.raises(PduError, match="RRGGBB"):
        Palette.from_json(json.dumps({"protein": "grey"}))
    with pytest.raises(PduError, match="gradient"):
        Palette.from_json(json.dumps({"gradient": "rainbow"}))


def test_scene_uses_palette_in_html_and_pml(run):
    from pdukit.viz.viewer.model import ColourMode, RunView
    from pdukit.viz.viewer.palette import Palette
    from pdukit.viz.viewer.scene import SceneOptions, StructureScene

    folder, pdb = run
    v = RunView(folder, pdb)
    pal = Palette(protein="#ABCDEF", background="#000000",
                  units=["#111111", "#222222"])
    opt = SceneOptions(mode=ColourMode.UNITS, selection=(2,),
                       partners=(1,), show_links=True)
    scene = StructureScene(v, opt, palette=pal)
    page = scene.html()
    assert "#ABCDEF" in page and "#111111" in page and "#000000" in page
    pml = scene.pml()
    assert f"load {pdb.resolve()}, prot" in pml
    assert "set_color pdu_c0, [0.6706, 0.8039, 0.9373]" in pml  # ABCDEF
    assert "set_color pdu_bg, [0.0000, 0.0000, 0.0000]" in pml
    assert "cmd.load_cgo(g, 'pdu_links')" in pml
    assert 'label (prot and ((chain A and resi 3))) and name CA, "A3"' in pml


def test_pml_python_block_runs(run):
    """The CGO block of the .pml runs with a stand-in PyMOL."""
    import re
    import types

    from pdukit.viz.viewer.model import ColourMode, RunView
    from pdukit.viz.viewer.scene import SceneOptions, StructureScene

    folder, pdb = run
    opt = SceneOptions(mode=ColourMode.CONSENSUS, show_links=True)
    pml = StructureScene(RunView(folder, pdb), opt).pml()
    block = re.search(r"^python\n(.*?)^python end", pml, re.S | re.M)
    cgo = types.ModuleType("pymol.cgo")
    for i, name in enumerate(("COLOR", "CONE", "CYLINDER", "SPHERE")):
        setattr(cgo, name, float(i))
    loaded = {}
    pymol = types.ModuleType("pymol")
    pymol.cmd = types.SimpleNamespace(
        load_cgo=lambda g, name: loaded.__setitem__(name, g)
    )
    pymol.cgo = cgo
    saved = {k: sys.modules.get(k) for k in ("pymol", "pymol.cgo")}
    sys.modules.update({"pymol": pymol, "pymol.cgo": cgo})
    try:
        exec(block.group(1), {})
    finally:
        for k, mod in saved.items():
            if mod is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = mod
    assert all(isinstance(x, float) for x in loaded["pdu_links"])


def test_app_colour_panel(tmp_path, run, monkeypatch):
    pytest.importorskip("plotly")
    testing = pytest.importorskip("streamlit.testing.v1")

    folder, pdb = run
    app = Path(__file__).resolve().parents[1] / "viz" / "viewer" / "app.py"
    monkeypatch.setattr(sys, "argv", ["app.py", str(folder), "--pdb",
                                      str(pdb)])
    at = testing.AppTest.from_file(str(app), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.color_picker) >= 9
    at.color_picker[0].set_value("#FF00FF").run()
    assert not at.exception
    preset = [s for s in at.selectbox if s.label == "Preset"][0]
    preset.set_value("Okabe-Ito (colour-blind safe)").run()
    assert not at.exception
