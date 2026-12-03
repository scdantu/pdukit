"""1.0.5a7: resumable growth and the GPU linear-algebra library."""

import json
import sys
import types

import numpy as np
import pytest

from pdukit.cog.runinfo import set_gpu_linalg
from pdukit.cog.units.grow import grow_incoming


def _row(nu):
    return dict(nu_in=nu, nu_out=0.0, theta_in=0.01, theta_out=0.01,
                rho_in=[0.3], rho_out=[0.2])


class SumScorer:
    """nu_in falls as residues near a seed's 'home block' are added."""

    def __call__(self, support):
        s = sorted(support)
        home = s[0] // 4
        inside = sum(r // 4 == home for r in s)
        return _row(10.0 - inside + 0.5 * (len(s) - inside) + 0.01 * s[0])

    def score_batch(self, supports):
        return [self(s) for s in supports]


def _grow(**kw):
    graph = ~np.eye(12, dtype=bool)
    starts = [[0], [4], [8], [1]]
    return grow_incoming(SumScorer(), graph, starts, min_size=2,
                         max_size=6, **kw)


def test_resumed_growth_equals_a_fresh_one():
    """Runs reused from a checkpoint give the same units and runs."""
    full = _grow()
    saved = []
    _grow(on_run=lambda runs: saved.append(json.loads(json.dumps(runs))))
    assert len(saved) == 4 and len(saved[1]) == 2
    resumed = _grow(done_runs=saved[1])
    strip = [{k: v for k, v in u.items()} for u in full["units"]]
    assert resumed["units"] == strip
    assert [r["final"] for r in resumed["runs"]] == [
        r["final"] for r in full["runs"]
    ]


def test_mismatched_checkpoint_runs_are_ignored():
    """A saved run whose start differs is grown again, not reused."""
    full = _grow()
    bad = json.loads(json.dumps(full["runs"][:1]))
    bad[0]["initial"] = [7]
    bad[0]["final"] = [7, 99]
    again = _grow(done_runs=bad)
    assert again["units"] == full["units"]


def test_set_gpu_linalg(monkeypatch):
    """cuSOLVER is selected on CUDA; nothing happens without CUDA."""
    calls = []
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                preferred_linalg_library=lambda n: calls.append(n)
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert set_gpu_linalg("cusolver") == "cusolver" and calls == ["cusolver"]
    assert set_gpu_linalg("default") is None
    fake.cuda.is_available = lambda: False
    assert set_gpu_linalg("magma") is None


def test_pipeline_reuses_growth_checkpoint(tmp_path):
    """A second run into the same folder reuses the saved growth."""
    pytest.importorskip("MDAnalysis")
    from pathlib import Path

    from pdukit import Cog, Config, Ensemble

    params = Path(__file__).parents[1] / "params" / "tutorial.ppf"
    ens = Ensemble.demo(tmp_path / "data", frames=600)
    cfg = Config.from_ppf(params)
    cfg.feature_cache = str(tmp_path / "cache")
    first = Cog(cfg).run(ens, out=tmp_path / "run")
    assert (tmp_path / "run" / "growth_checkpoint.json").is_file()
    second = Cog(cfg).run(ens, out=tmp_path / "run")
    log = (tmp_path / "run" / "pdu.log").read_text()
    assert "growth reused from growth_checkpoint.json" in log
    assert [u for u in first.units] == [u for u in second.units]
