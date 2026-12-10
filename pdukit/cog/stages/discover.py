"""Stages 8-9: discovery of the units, and global-mode recovery."""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from pdukit.cog.scoring.factory import cond_kwargs
from pdukit.cog.scoring.scorer import VERSION, FluxScorer
from pdukit.io.results.jsonable import jsonable
from pdukit.runlog import log, set_phase

CHECKPOINT = "growth_checkpoint.json"


def growth_key(state, starts, settings):
    """Return what a growth result depends on, as a short hash.

    The workspace (its fingerprint), the calibrated thresholds, the starts
    and the growth settings.  Same key -> growth is deterministic, so a
    saved result can stand in for running it again.
    """
    cal = state.cal or {}
    desc = {
        "version": VERSION,
        "fingerprint": (cal.get("config") or {}).get("fingerprint"),
        "theta_in": cal.get("theta_in"),
        "theta_out": cal.get("theta_out"),
        "n_res": int(state.n_res),
        "starts": [sorted(int(r) for r in s) for s in starts],
        **settings,
    }
    text = json.dumps(jsonable(desc), sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def load_checkpoint(out, key):
    """Return ``(result, runs)`` saved for ``key`` in ``out``.

    ``result`` is a finished growth (or None); ``runs`` the starts finished
    before an interruption (empty when nothing matches ``key``).
    """
    path = out / CHECKPOINT
    if not path.is_file():
        return None, []
    try:
        with path.open() as fh:
            saved = json.load(fh)
    except (OSError, ValueError):
        return None, []
    if saved.get("key") != key:
        return None, []
    return saved.get("result"), saved.get("runs") or []


def save_checkpoint(out, key, *, result=None, runs=None):
    """Save finished starts or a finished growth atomically, under ``key``."""
    path = out / CHECKPOINT
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    data = {"key": key}
    if result is not None:
        data["result"] = result
    else:
        data["runs"] = runs or []
    with tmp.open("w") as fh:
        json.dump(jsonable(data), fh)
    os.replace(tmp, path)


class DiscoverUnitsStage:
    """Strict incoming-only growth, saved before legacy post-processing."""

    code = "GRO"

    def run(self, state):
        """Advance ``state`` by this stage."""
        from pdukit.cog.units.grow import grow_incoming, size_baseline
        from pdukit.cog.units.seeds import _farthest_point_seeds, seed_groups

        args, probe = state.args, state.engine_probe
        scorer = FluxScorer(
            state.ws,
            unit_dim=args.unit_dim,
            env_dim=args.env_dim,
            **cond_kwargs(args),
            calibration=state.cal,
            backend=args.backend,
            schur=state.schur,
            combine=args.combine,
            engine=probe.engine,
            env_basis=probe.env_basis,
        )
        if args.incoming_starts:
            with open(args.incoming_starts) as stream:
                starts = json.load(stream)
        else:
            seeds = self._seed_residues(state)
            if seeds is None:
                seeds = _farthest_point_seeds(
                    state.search_adj,
                    self._n_seeds(state),
                    np.random.default_rng(args.seed),
                )
            starts = [[int(seed)] for seed in seeds]
            size = self._start_size(state)
            if size > 1:
                starts = seed_groups(
                    [s[0] for s in starts], state.rho_all, state.search_adj,
                    size,
                )
                log(
                    f"growth starts: each seed plus its {size - 1} strongest "
                    f"predictive partner(s); {len(starts)} distinct starts"
                )
            state.results["growth_starts"] = {
                "seed_group": int(args.seed_group),
                "size": int(size),
                "starts": starts,
            }
        start = time.perf_counter()
        settings = dict(
            max_size=self._max_size(state, len(starts)),
            min_size=args.min_size,
            min_gain=args.incoming_min_gain,
            start_min_gain=args.start_min_gain,
        )
        if getattr(args, "grow_size_adjust", False):
            settings["baseline"] = size_baseline(state.cal)
            log(
                "growth on size-adjusted nu_in (random-set median from the "
                "calibration: "
                + ", ".join(
                    f"{k} res {v:.2f}"
                    for k, v in settings["baseline"].table.items()
                )
                + ")"
            )
        key = growth_key(
            state,
            starts,
            {
                **{
                    k: (v.table if k == "baseline" else v)
                    for k, v in settings.items()
                },
                "unit_dim": args.unit_dim,
                "env_dim": args.env_dim,
                "combine": args.combine,
                **cond_kwargs(args),
            },
        )
        result, done = load_checkpoint(state.out, key)
        if result is not None:
            log(
                f"growth reused from {CHECKPOINT} (same workspace, "
                f"thresholds, starts and settings; key {key})"
            )
        else:
            if done:
                log(f"resuming growth: {len(done)} finished starts in "
                    f"{CHECKPOINT} (key {key})")
            result = grow_incoming(
                scorer,
                state.search_adj,
                starts,
                **settings,
                on_log=log,
                done_runs=done,
                on_run=lambda runs: save_checkpoint(
                    state.out, key, runs=runs
                ),
            )
            save_checkpoint(state.out, key, result=result)
        state.timings["incoming_growth_seconds"] = time.perf_counter() - start
        state.results["mode"] = "incoming-only growth"
        state.results["incoming_growth"] = result
        state.results["units_discovery"] = result["units"]
        state.results["postprocessing"] = {
            "executed": False,
            "mode": args.incoming_postprocess,
            "reason": "growth complete; selected postprocessing has not run",
        }
        state.units = [unit["residues"] for unit in result["units"]]
        # Monitor collectivity without changing the incoming-only growth rule.
        from pdukit.numerics.cohesion import cohesion

        if state.rho_all is None:
            raise ValueError(
                "incoming cohesion monitoring requires pairwise rho"
            )
        for run in result["runs"]:
            for row in run["history"]:
                if len(row["residues"]) >= 2:
                    row.update(cohesion(state.rho_all, row["residues"]))
        for unit in result["units"]:
            unit.update(cohesion(state.rho_all, unit["residues"]))
        state.writer.write_incoming_tables(result)
        # Save growth before post-processing: partial jobs stay inspectable.
        state.save()
        if args.incoming_postprocess == "split":
            self.split_incoming(state, scorer, result)
            set_phase("GRO")
        state.save()
        log(
            f"done: {len(result['runs'])} starts, {len(result['units'])} "
            f"candidates (>= {args.min_size} residues)"
        )

    def split_incoming(self, state, scorer, growth):
        """Find explicit cohesion boundaries after incoming-only growth."""
        from pdukit.cog.units.cohesion import block_bootstrap_rho
        from pdukit.cog.units.split import merge_overlapping, split_candidates

        args = state.args
        start = time.perf_counter()
        set_phase("MRG")
        measure = getattr(args, "merge_overlap_measure", None) or "overlap"
        merge = merge_overlapping(
            growth["units"], args.merge_overlap, scorer, measure=measure,
            n_res=state.n_res,
        )
        state.results["incoming_merge"] = merge
        state.writer.write_merge(merge)
        parents = [f["residues"] for f in merge["families"]]

        def fmt(v):
            return "n/a" if v is None else f"{v:.3f}"

        for i, c, ov in merge["joins"]:
            log(f"candidate {i} -> family {c}  overlap {ov:.2f}")
        for f in merge["families"]:
            log(
                f"family {f['family']}  members {f['members']}  sizes "
                f"{f['member_sizes']}  union {f['union_size']} "
                f"({100 * (f['union_fraction'] or 0):.0f}% of protein)  core "
                f"{len(f['core'])}  majority {len(f['majority'])}  -> "
                f"parent {f['size']} ({f['decision']})"
            )
            log.debug(
                f"family {f['family']} nu_in members "
                f"[{', '.join(fmt(v) for v in f['member_nu_in'])}]  union "
                f"{fmt(f['union_nu_in'])}"
            )
        log(
            f"merge {measure} >= {args.merge_overlap}: "
            f"{merge['n_candidates']} supports -> {merge['n_families']} "
            f"families; parents "
            + ", ".join(
                f"{f['size']} ({f['decision']})" for f in merge["families"]
            )
        )
        big = merge.get("largest_family")
        if big:
            log(
                f"largest family {big['family']}: {big['n_members']} of "
                f"{merge['n_candidates']} candidates, union "
                f"{big['union_size']} residues "
                f"({100 * (big['union_fraction'] or 0):.0f}% of the protein), "
                f"common core {big['core_size']}"
            )
        set_phase("SPL")
        boot, bootstrap_info = [], {}
        if args.split_test in {"both", "bootstrap"} and growth["units"]:
            boot, bootstrap_info = block_bootstrap_rho(
                state.ws,
                n_boot=args.cohesion_boot,
                min_blocks=args.cohesion_blocks,
                seed=state.cal_seed + 31,
                log=log,
            )
            if len(boot) < 2:
                raise ValueError(
                    "cannot estimate selected-cut bootstrap uncertainty; "
                    "use --split-test graph-null explicitly for "
                    "graph-only analysis"
                )
        result = split_candidates(
            state.rho_all,
            parents,
            scorer,
            method=args.split_method,
            min_size=max(2, args.min_size),
            markov_time=args.split_markov_time,
            test=args.split_test if parents else "none",
            n_null=args.split_null,
            alpha=args.split_alpha,
            bootstrap=boot,
            max_depth=args.split_max_depth,
            seed=args.seed + 51,
            on_log=log,
        )
        result["bootstrap"] = bootstrap_info
        state.results["incoming_split"] = result
        state.results["units_split"] = result["units"]
        state.results["postprocessing"] = {
            "executed": True,
            "mode": "split",
            "method": args.split_method,
            "growth_cohesion_veto": False,
            "mc": False,
            "merging": {
                "executed": True,
                "min_overlap": args.merge_overlap,
                "n_grown": merge["n_candidates"],
                "n_parents": merge["n_families"],
            },
        }
        state.units = [unit["residues"] for unit in result["units"]]
        state.timings["incoming_split_seconds"] = time.perf_counter() - start
        state.writer.write_split(result)
        state.save()
        # cores -> ports and bridges (residues left out of every core)
        from pdukit.cog.units.ports import classify_residues

        set_phase("POR")

        start = time.perf_counter()
        if not boot and state.units:
            # port tests need the bootstrap noise even when the split did
            # not use it
            boot, _ = block_bootstrap_rho(
                state.ws,
                n_boot=args.cohesion_boot,
                min_blocks=args.cohesion_blocks,
                seed=state.cal_seed + 31,
                log=log,
            )
        if boot:
            # saved so that port / cohesion checks can be redone offline
            state.writer.write_bootstrap(boot)
        classes = classify_residues(
            state.rho_all,
            state.units,
            bootstrap=boot,
            z=args.port_z,
            scorer=scorer,
            on_log=log,
        )
        state.results["incoming_ports"] = classes
        state.results["postprocessing"]["ports"] = {
            "executed": True,
            "z": args.port_z,
            "counts": classes["counts"],
            "mode_units": args.mode_units,
        }
        state.writer.write_classes(classes)
        state.timings["incoming_ports_seconds"] = time.perf_counter() - start
        self._membership_records(state, classes, scorer)
        if args.mode_units == "extended":
            state.units = [u["extended"] for u in classes["units"]]
            log("mode recovery on extended units (core + ports)")
        state.save()
        log(
            f"split ({args.split_method}): {len(parents)} parents -> "
            f"{len(state.units)} terminal supports, "
            f"{sum(node['split'] for node in result['nodes'])} cuts"
        )

    def _membership_records(self, state, classes, scorer):
        """Record residue affinities and how block-like the units are."""
        from pdukit.cog.units.affinity import residue_affinity
        from pdukit.numerics.cohesion import blockiness

        args = state.args
        cores = [u["core"] for u in classes["units"]]
        if not cores:
            return
        blk = blockiness(
            state.rho_all, cores, n_random=200,
            rng=np.random.default_rng(state.cal_seed + 71),
        )
        state.results["blockiness"] = blk
        log(
            f"blockiness of {blk['n_units']} cores: within/between coupling "
            f"{blk['ratio']:.2f}, auc {blk['auc']:.3f} (random same-size sets "
            f"{blk['null_auc_mean']:.3f} +- {blk['null_auc_sd']:.3f}, "
            f"z {blk['z']:.1f}, percentile {blk['percentile']:.0f})"
        )
        if not args.residue_affinity:
            state.save()
            return
        start = time.perf_counter()
        rows, summary = residue_affinity(state.rho_all, cores, scorer=scorer)
        state.writer.write_affinity(rows, summary)
        tag = "nu" if rows and "delta_nu_in" in rows[0] else "cohesion"
        eff = [s[f"{tag}_effective_units"] for s in summary
               if f"{tag}_effective_units" in s]
        state.results["residue_affinity"] = {
            "definition": "change when the residue is in rather than out of "
            "each unit core; affinity = -delta_nu_in and delta_cohesion; "
            "effective units = exp(entropy) of the positive affinities",
            "files": ["residue_affinity.csv", "residue_affinity_summary.csv"],
            "summary": summary,
        }
        state.timings["residue_affinity_seconds"] = (
            time.perf_counter() - start
        )
        log(
            f"residue affinity to {len(cores)} units: median effective "
            f"units {np.median(eff):.1f} ({tag}) "
            f"({state.timings['residue_affinity_seconds']:.0f}s)"
        )
        state.save()

    def _max_size(self, state, n_starts=0):
        """Largest candidate one start may grow to.

        ``max-size`` and ``max-unit`` are counts of residues, so the same
        value means something different on a 60-residue domain and a
        500-residue one.  ``max-size-fraction`` caps them at a share of
        the protein instead, the way ``seed-fraction`` caps the starts; the
        cap is never below the number of growth starts.
        """
        args = state.args
        n = min(int(args.max_size), int(args.max_unit), state.n_res - 1)
        frac = float(getattr(args, "max_size_fraction", 0.0) or 0.0)
        if frac > 0:
            capped = max(
                2, int(np.ceil(frac * state.n_res)), int(n_starts)
            )
            if capped < n:
                log(
                    f"largest candidate {capped} residues "
                    f"({frac:g} x {state.n_res}), below max-size {n}"
                )
            n = min(n, capped)
        return n

    def _n_seeds(self, state):
        """Return dec-seeds, capped at seed-fraction x residues.

        Raised to at least min-seed-fraction x residues when that is set.
        """
        n = min(int(state.args.dec_seeds), state.n_res)
        frac = float(state.args.seed_fraction)
        if frac > 0:
            n = min(n, max(1, int(np.ceil(frac * state.n_res))))
        floor = float(getattr(state.args, "min_seed_fraction", 0.0) or 0.0)
        if floor > 0:
            n = max(n, min(state.n_res, int(np.ceil(floor * state.n_res))))
        return n

    def _start_size(self, state):
        """Residues per growth start (``seed-group``; 0 = fill unit-dim)."""
        group = int(state.args.seed_group)
        if group >= 1:
            return group
        per_residue = int(state.feats.shape[2])
        return int(-(-int(state.args.unit_dim) // max(per_residue, 1)))

    def _seed_residues(self, state):
        """Residues that seed the growth (None = spread over the graph)."""
        args = state.args
        if args.seeding == "spread":
            return None
        return (
            np.random.default_rng(args.seed)
            .choice(
                state.n_res, self._n_seeds(state), replace=False
            )
            .tolist()
        )


class ReportModesStage:
    """Report local-basis combinations with channels off and on."""

    code = "MOD"

    def run(self, state):
        """Advance ``state`` by this stage."""
        from pdukit.cog.modes import recover_global_modes

        state.results["units_final"] = [
            dict(unit=i, residues=list(map(int, support)), size=len(support))
            for i, support in enumerate(state.units)
        ]
        if state.args.mode_recovery == "off":
            state.results["global_mode_recovery"] = {"status": "disabled"}
            state.save()
            return
        args = state.args
        subsets = None
        if args.recovery_subsets:
            with open(args.recovery_subsets) as stream:
                subsets = json.load(stream)
        if args.recovery_channel_ranks:
            log(
                "recovery-channel-ranks is ignored: rank-k channel budgets "
                "were removed in 1.0.5a12 (faulty; branch modes-rank-k); "
                "channels off and on are reported"
            )
        start = time.perf_counter()
        result = recover_global_modes(
            state.ws,
            state.units,
            n_modes=args.recovery_modes,
            local_dim=args.recovery_local_dim or args.unit_dim,
            policy=args.recovery_combinations,
            max_combinations=args.recovery_max_combinations,
            subsets=subsets,
            frame_ps=args.frame_ps,
        )
        state.results["global_mode_recovery"] = result
        state.timings["global_mode_recovery_seconds"] = (
            time.perf_counter() - start
        )
        state.writer.write_mode_recovery(result)
        state.save()
        log(
            f"global-mode recovery: {len(result['combinations'])} PDU "
            f"combinations, {len(result['modes'])} reference modes; "
            "channels off and on"
        )
