"""``pdu view``: open the interactive viewer (Streamlit) for runs.

    pdu view RUN_DIR [RUN_DIR ...] --pdb protein.pdb [--first-residue N]

A folder that is not itself a run contributes the run folders inside it.
Needs the ``view`` extra: ``pip install 'pdukit[view]'``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser():
    """Return the argument parser of ``pdu view``."""
    p = argparse.ArgumentParser(
        prog="pdu view",
        description="interactive viewer: units, residue classes and "
        "membership scores on the structure",
    )
    p.add_argument("runs", nargs="+",
                   help="run folders, or folders holding run folders")
    p.add_argument("--pdb", required=True,
                   help="structure the runs were made from")
    p.add_argument("--first-residue", type=int, default=None,
                   help="number the residues from N (default: as in the PDB)")
    p.add_argument("--js", default=None,
                   help="local 3Dmol-min.js to use offline instead of the CDN")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true",
                   help="do not open a browser tab")
    return p


def build_command(args):
    """Return the ``streamlit run`` command for parsed arguments."""
    app = Path(__file__).resolve().parents[1] / "viz" / "viewer" / "app.py"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.port", str(args.port),
        "--server.headless", "true" if args.no_browser else "false",
        "--",
        *[str(Path(r).resolve()) for r in args.runs],
        "--pdb", str(Path(args.pdb).resolve()),
    ]
    if args.first_residue is not None:
        cmd += ["--first-residue", str(args.first_residue)]
    if args.js:
        cmd += ["--js", str(Path(args.js).resolve())]
    return cmd


def main(argv=None):
    """Start the viewer; return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        import plotly  # noqa: F401
        import streamlit  # noqa: F401
    except ImportError:
        print("pdu view needs streamlit and plotly: "
              "pip install 'pdukit[view]'", file=sys.stderr)
        return 2
    return subprocess.call(build_command(args))
