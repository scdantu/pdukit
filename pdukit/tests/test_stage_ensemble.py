"""The ensemble stage's bookkeeping (pdukit.cog.stages.ensemble)."""

import numpy as np

from pdukit.cog.stages.ensemble import (
    MembershipEnsembleStage,
    _NullWriter,
    classes_of,
    cores_of,
)

PORTS = {
    "incoming_ports": {
        "units": [
            {"core": [0, 1], "extended": [0, 1, 4]},
            {"core": [2, 3], "extended": [2, 3, 5]},
        ],
        "residues": {
            "0": {"residue": 0, "cls": "core"},
            "1": {"residue": 1, "cls": "shared"},
            "2": {"residue": 2, "cls": "core"},
            "3": {"residue": 3, "cls": "core"},
            "4": {"residue": 4, "cls": "port"},
            "5": {"residue": 5, "cls": "loose"},
        },
    }
}


def test_cores_and_extended_sets():
    assert cores_of(PORTS, []) == [[0, 1], [2, 3]]
    assert cores_of(PORTS, [], "extended") == [[0, 1, 4], [2, 3, 5]]


def test_units_are_used_when_the_port_stage_did_not_run():
    assert cores_of({}, [[7, 8]]) == [[7, 8]]
    assert cores_of({}, [[7, 8]], "extended") == [[7, 8]]


def test_class_codes_and_unknown_residues():
    codes = classes_of(PORTS, 8)
    assert codes[0] == 0 and codes[1] == 1 and codes[4] == 2 and codes[5] == 4
    assert codes[6] == -1 and codes[7] == -1


def test_class_codes_accept_a_list_of_rows():
    rows = {"residues": [{"residue": 0, "cls": "core"}]}
    assert classes_of({"incoming_ports": rows}, 2).tolist() == [0, -1]


def test_null_writer_swallows_every_table():
    w = _NullWriter()
    assert w.write_split({"anything": 1}) is None
    assert w.write_affinity([], []) is None


class _Args:
    seed = 7
    ensemble_repeats = 3


class _State:
    def __init__(self):
        self.args = _Args()
        self.results = {"keep": "me"}
        self.writer = object()
        self.timings = {"t": 1}
        self.units = [[0, 1]]
        self.ws = np.zeros(4)          # stands in for the big arrays

    def save(self):
        raise AssertionError("a repeat must not rewrite results.json")


def test_repeat_state_shares_arrays_but_not_records():
    state = _State()
    rep = MembershipEnsembleStage._repeat_state(state, 1007)
    assert rep.ws is state.ws              # the workspace is not copied
    assert rep.args.seed == 1007 and state.args.seed == 7
    assert rep.results != state.results and state.results == {"keep": "me"}
    assert isinstance(rep.writer, _NullWriter)
    assert rep.save() is None              # and does not touch the run
    assert rep.units == [] and state.units == [[0, 1]]


def test_one_repeat_is_a_no_op():
    state = _State()
    state.args.ensemble_repeats = 1
    assert MembershipEnsembleStage().run(state) is None
    assert "membership_ensemble" not in state.results


def test_zero_holdout_allows_a_replica_group():
    """``n-holdout = 0`` in the final ppfs must not block the groups."""
    import pytest

    from pdukit import Config
    from pdukit.errors import ConfigError

    base = [("planted", "1"), ("outdir", ".")]
    cfg = Config.build(sets=[*base, ("n-holdout", "0"),
                             ("discovery-replicas", "0,1,2")])
    assert cfg.discovery_replicas == "0,1,2" and cfg.n_holdout == 0
    with pytest.raises(ConfigError, match="n-holdout cannot be combined"):
        Config.build(sets=[*base, ("n-holdout", "2"),
                           ("discovery-replicas", "0,1,2")])


def test_feature_cache_temp_name_is_unique_per_process():
    """Array tasks at one lag build the same features at the same time.

    The rename into place is atomic, so the temporary name has to be
    unique too, or two tasks interleave their writes into one file.
    """
    import os
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "cog" / "features.py"
    body = src.read_text()
    line = next(ln for ln in body.splitlines() if "tmp = path" in ln)
    assert "getpid" in line, line
    name = Path("feats_abc.npz").with_suffix(f".{os.getpid()}.tmp.npz").name
    assert re.fullmatch(r"feats_abc\.\d+\.tmp\.npz", name)


class _SizeState:
    """Just enough state for the candidate-size cap."""

    def __init__(self, n_res, max_size=120, max_unit=120, frac=0.0):
        self.n_res = n_res
        self.args = type("A", (), dict(
            max_size=max_size, max_unit=max_unit, max_size_fraction=frac))()


def test_candidate_cap_is_a_share_of_the_protein():
    """max-size-fraction suits any length; max-size alone does not."""
    stage = MembershipEnsembleStage  # same module namespace
    from pdukit.cog.stages.discover import DiscoverUnitsStage

    d = DiscoverUnitsStage()
    assert d._max_size(_SizeState(164, frac=0.25)) == 41      # ceil(0.25*164)
    assert d._max_size(_SizeState(60, frac=0.25)) == 15
    # on a big domain the cap only bites if max-size allows it through
    assert d._max_size(_SizeState(500, max_size=200, max_unit=200,
                                  frac=0.25)) == 125
    assert d._max_size(_SizeState(500, frac=0.25)) == 120   # max-size wins
    assert stage is MembershipEnsembleStage


def test_candidate_cap_off_by_default_and_never_raises_the_limit():
    from pdukit.cog.stages.discover import DiscoverUnitsStage

    d = DiscoverUnitsStage()
    assert d._max_size(_SizeState(164)) == 120                # unchanged
    # a fraction larger than max-size must not loosen it
    assert d._max_size(_SizeState(164, max_size=20, frac=0.9)) == 20
    # and never larger than the protein minus one
    assert d._max_size(_SizeState(10, max_size=120, frac=0.0)) == 9


def test_candidate_cap_keeps_at_least_two_residues():
    from pdukit.cog.stages.discover import DiscoverUnitsStage

    assert DiscoverUnitsStage()._max_size(_SizeState(20, frac=0.01)) == 2
