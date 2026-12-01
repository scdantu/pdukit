#!/bin/bash
# Membership ensemble: C_ij(tau, c, s) over lag, replica group and seed.
# Reuses the final ppfs and adds --set ensemble-repeats / discovery-replicas,
# so nothing about the protocol changes except how often the search is run.
#
#   bash pdukit/params/ensemble/submit_ensemble.sh t4l 1     # tier 1
#   bash pdukit/params/ensemble/submit_ensemble.sh t4l 2     # tier 2
#   bash pdukit/params/ensemble/submit_ensemble.sh t4l 3     # fixed-K control
#   bash pdukit/params/ensemble/submit_ensemble.sh t4l 4     # K sweep
#   bash pdukit/params/ensemble/submit_ensemble.sh syt 1
#   TAUS="0100ps 0500ps" CHUNKS=4 bash ... t4l 1             # split the seeds
#   SUBMIT=echo bash ... syt 2                               # show the jobs only
#
# Tier 1  every lag, all replicas, REPEATS seeds       -> a(tau) and eps(seed)
# Tier 2  TIER2_TAUS, GROUPS replica groups, T2_REPEATS -> b(c) and (ab)
# Tier 3  every lag with the per-residue tICA K HELD at FIXED_K (10) -> is the
#         coarsening of the units the protein, or the shrinking description?
#         Auto K falls 15, 14, 12, 10, 9, 7, 5 as tau grows, so in tiers 1 and 2
#         K and tau move together and cannot be told apart.
# Tier 4  K swept over SWEEP_K at each of SWEEP_TAUS, tau held -> how much of
#         membership is the description alone.
#
# Replica groups leave out one fifth of the replicas (T4L 8 of 10, Syt 73-74
# of 92): a delete-d jackknife keeps near-full power, so "less converged" is
# not confused with "less data" -- theta grows as 1/sqrt(n_eff), so disjoint
# fifths would weaken every group by 2.2x.  Both designs leave out a fifth,
# so the jackknife factor (n - d) / d = 4: pass --group-scale 4 to
# `pdu ensemble` to read b(c) as a full-data variance.
# Splitting the seeds with CHUNKS=n gives n jobs per cell, each with its own
# seeds; `pdu ensemble` puts them back in one cell.  Every cell uses the SAME
# seed values, so the lag contrast is paired within seed.
set -euo pipefail
P=pdukit/params/final
WHAT="${1:?t4l | syt}"
TIER="${2:-1}"   # 1 | 2 | 3 | 4
REPEATS="${REPEATS:-20}"
T2_REPEATS="${T2_REPEATS:-10}"
SEED_STEP="${SEED_STEP:-1000}"
TAUS="${TAUS:-0100ps 0200ps 0500ps 1ns 2ns 5ns 10ns}"
# tier 2 lags: T4L one per blockiness regime (strong / fading / gone);
# Syt stays block-like at every lag, so span the range instead.
case "$WHAT" in
  syt) TIER2_TAUS="${TIER2_TAUS:-0100ps 2ns 10ns}" ;;
  *)   TIER2_TAUS="${TIER2_TAUS:-0100ps 0500ps 2ns}" ;;
esac
CHUNKS="${CHUNKS:-1}"
FIXED_K="${FIXED_K:-10}"            # tier 3: modes per residue
T3_REPEATS="${T3_REPEATS:-10}"
SWEEP_K="${SWEEP_K:-5 8 10 12 15 20}"
SWEEP_TAUS="${SWEEP_TAUS:-0100ps 0500ps 2ns}"
T4_REPEATS="${T4_REPEATS:-10}"
SUBMIT="${SUBMIT:-sbatch}"   # SUBMIT=echo prints the jobs instead
OUTROOT="${OUTROOT:-${WORKINGDIR:-/projects/u6wf/scdantu/Projects/pdudynamics}/results}"
mkdir -p logs
big() { case "$1" in 0100ps|0200ps) echo "--exclusive --time=24:00:00" ;; *) echo "" ;; esac; }

# replica group g: the residues COG discovers on (0-based), one per system
group_of() {
  case "$1" in
    t4l)  # leave replicas 2g and 2g+1 out of 0..9
      python3 -c "g=$2; print(','.join(str(r) for r in range(10) if r//2!=g))" ;;
    syt)  # leave out fifth g of 0..91 (73-74 replicas kept)
      python3 -c "
g=$2; n=92; e=[round(n*k/5) for k in range(6)]
print(','.join(str(r) for r in range(n) if not e[g] <= r < e[g+1]))" ;;
  esac
}

submit() {  # tau, repeats, seed0, group label, discovery-replicas (may be empty)
  local tau="$1" reps="$2" seed0="$3" tag="$4" disc="$5" extra="${6:-}" args out
  args="ensemble-repeats=$reps ensemble-seed-step=$SEED_STEP seed=$seed0"
  [ -n "$disc" ] && args="$args discovery-replicas=$disc"
  [ -n "$extra" ] && args="$args $extra"
  # The settings go through the environment with --export=ALL, never
  # inside --export=NAME=VALUE: sbatch separates those with commas, so a
  # replica list (0,1,2) would be read as three more exports, and the
  # spaces between settings would split the argument.
  case "$WHAT" in
    t4l)
      # one job per variant: --array would share the one OUTDIR
      for v in ${VARIANTS:-GA L99A}; do
        out="$OUTROOT/ens_t4l_${v}_${tau}_${tag}_s${seed0}"
        echo "  t4l $v $tau $tag  repeats=$reps seed0=$seed0 replicas=[${disc:-all}]  -> $(basename "$out")"
        # shellcheck disable=SC2046
        PARAMS="$P/t4l_final_tau${tau}.ppf" VARIANT="$v" \
        PDU_ARGS="$args" OUTDIR="$out" \
          $SUBMIT $(big "$tau") --array=0 --export=ALL \
          pdukit/hpc/slurm/submit_incoming_lysozyme.slurm
      done ;;
    syt)
      out="$OUTROOT/ens_syt_${tau}_${tag}_s${seed0}"
      echo "  syt $tau $tag  repeats=$reps seed0=$seed0 replicas=[${disc:-all}]  -> $(basename "$out")"
      # shellcheck disable=SC2046
      PARAMS="$P/syt_final_tau${tau}.ppf" PDU_ARGS="$args" OUTDIR="$out" \
        $SUBMIT $(big "$tau") --export=ALL \
        pdukit/hpc/slurm/submit_incoming_synaptotagmin.slurm ;;
    *) echo "unknown: $WHAT (t4l | syt)" >&2; exit 1 ;;
  esac
}

case "$TIER" in
  1) for tau in $TAUS; do
       per=$(( REPEATS / CHUNKS ))
       for c in $(seq 0 $(( CHUNKS - 1 ))); do
         submit "$tau" "$per" $(( c * per * SEED_STEP )) full ""
       done
     done ;;
  2) for tau in $TIER2_TAUS; do
       for g in 0 1 2 3 4; do
         submit "$tau" "$T2_REPEATS" 0 "g$g" "$(group_of "$WHAT" "$g")"
       done
     done ;;
  3) for tau in $TAUS; do
       submit "$tau" "$T3_REPEATS" 0 "k$FIXED_K" "" \
         "rse-mode=fixed rse-components=$FIXED_K"
     done ;;
  4) for tau in $SWEEP_TAUS; do
       for k in $SWEEP_K; do
         submit "$tau" "$T4_REPEATS" 0 "k$k" "" \
           "rse-mode=fixed rse-components=$k"
       done
     done ;;
  *) echo "tier must be 1, 2, 3 or 4" >&2; exit 1 ;;
esac
