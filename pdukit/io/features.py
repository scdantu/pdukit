"""Read a residue-feature cache written by a run (feats_*.npz)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class FeatureCacheReader:
    """The cached residue features of a run: frames x residues x K.

    The cache is written by the run itself (``feature-cache`` setting), so
    it already carries the run's stride, high-pass filter and K.
    """

    def __init__(self, path):
        """Remember the cache file."""
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"no feature cache at {self.path}: pass the feats_*.npz "
                "from the run's feature-cache folder"
            )

    def load(self):
        """Return dict(feats, segments, adjacency); adjacency may be None.

        ``feats`` is (frames, residues, K) float32; ``segments`` is a list
        of (start, stop) frame ranges, one per replica.
        """
        with np.load(self.path, allow_pickle=False) as z:
            feats = np.asarray(z["feats"], dtype=np.float32)
            segs = [tuple(map(int, s)) for s in z["segments"]]
            adj = np.asarray(z["adjacency"], bool) if "adjacency" in z \
                else None
        if feats.ndim != 3:
            raise ValueError(
                f"{self.path}: expected frames x residues x K, got shape "
                f"{feats.shape}"
            )
        return {"feats": feats, "segments": segs, "adjacency": adj}
