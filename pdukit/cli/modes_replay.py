"""Rerun global-mode recovery on a finished run (``pdu modes``).

    pdu modes RUN -o OUT [--features feats_....npz]

Rebuilds the run's workspace from its own settings (``RUN/pdu_out.ppf``:
same features, replicas, lag and ridge; the feature cache is reused) and
runs the mode-recovery stage on the run's final units
(``results.json`` -> ``units_final``).  Nothing else is recomputed: no
calibration, growth or ensemble.  Use it to apply a change to the
mode-recovery step to runs that already exist.

Run it where the run's feature cache is (normally the cluster).  With
``--features`` the given cache file is used as is, without checking it
against the trajectories, for a machine that has the cache but not the
trajectories.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pdukit.runlog import log


def _use_cache_file(path):
    """Make the feature source read ``path`` instead of keying the cache."""
    from pdukit.cog.features import FeatureSource

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"feature cache not found: {path}")
    FeatureSource._key = lambda self, window: ("given", {})
    FeatureSource._cache_path = lambda self, key, window: path
    FeatureSource.residues = lambda self: None


def _has_cuda():
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def replay(run, out, n_null=4, features=None, device=None):
    """Rebuild ``run``'s workspace and rerun mode recovery into ``out``."""
    from pdukit.cli.arguments import parse_run
    from pdukit.cog.pipeline import Pipeline
    from pdukit.cog.stages.discover import ReportModesStage
    from pdukit.cog.stages.prepare import (
        LoadFeaturesStage,
        PreprocessStage,
        ScanWindowStage,
        SplitReplicasStage,
    )
    from pdukit.cog.stages.search import BuildWorkspaceStage
    from pdukit.cog.state import RunState

    run, out = Path(run), Path(out)
    if features:
        _use_cache_file(features)
    res = json.loads((run / "results.json").read_text())
    units = [sorted(int(r) for r in u["residues"])
             for u in res.get("units_final", [])]
    if not units:
        raise SystemExit(f"{run}: results.json has no units_final")
    args = res.get("args", {})
    planted = bool(args.get("planted"))
    argv = ["-p", str(run / "pdu_out.ppf"), "-o", str(out)]
    # the trajectories, topology and cache folder were given on the
    # command line of the run, not in its ppf: take them from results.json
    if not planted:
        if not args.get("xtc") or not args.get("xtc_topology"):
            raise SystemExit(f"{run}: results.json names no trajectories")
        argv += ["-f", *args["xtc"], "-s", args["xtc_topology"]]
    sets = [f"n-null={int(n_null)}"]
    # n-null only sizes the shift null of the workspace, which mode
    # recovery does not use; a small value keeps memory and time down
    if args.get("feature_cache"):
        sets.append(f"feature-cache={args['feature_cache']}")
    if device:
        sets.append(f"device={device}")
    elif args.get("device") == "cuda" and not _has_cuda():
        log("the run used cuda; no GPU here, so the workspace is built "
            "on cpu")
        sets.append("device=cpu")
    cfg, _ = parse_run(argv + ["--set", *sets], prog="pdu modes",
                       planted=planted)
    state = RunState(cfg)
    t = time.perf_counter()
    Pipeline(state, stages=(LoadFeaturesStage, SplitReplicasStage,
                            ScanWindowStage, PreprocessStage,
                            BuildWorkspaceStage)).run()
    log(f"workspace rebuilt in {time.perf_counter() - t:.0f} s; "
        f"mode recovery on {len(units)} units from {run.name}")
    state.units = units
    ReportModesStage().run(state)
    return out


def main(argv=None):
    """``pdu modes RUN -o OUT``."""
    ap = argparse.ArgumentParser(prog="pdu modes",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="finished run folder")
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--features", default=None,
                    help="feature cache file to use as is (when the "
                    "trajectories are not on this machine)")
    ap.add_argument("--device", default=None,
                    help="cpu or cuda (default: the run's, cpu if no GPU)")
    ap.add_argument("--n-null", type=int, default=4,
                    help="shift-null size of the rebuilt workspace (unused "
                    "by mode recovery; default %(default)s)")
    a = ap.parse_args(argv)
    replay(a.run, a.outdir, a.n_null, a.features, a.device)
    return 0
