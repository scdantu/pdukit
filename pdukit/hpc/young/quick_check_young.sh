#!/bin/bash
# Quick check of pdukit on ONE GPU node, run directly (no sbatch), e.g. in
#   srun --nodes=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=64G \
#        --gres=gpu:1 --time=1:30:00 --pty bash -l
#   bash quick_check_young.sh                 # synthetic + T4L GA, 2 replicas
#   PART=synthetic bash quick_check_young.sh  # synthetic only (~10-15 min)
#   PART=md NREP=1 VAR=L99A bash quick_check_young.sh
#
# Part A, synthetic (known answer): three 100-residue systems from the
#   manuscript suite -- 'units' (9 planted units), 'mixed' (same dynamics, no
#   units) and 'nocomm' (9 uncoupled units) -- run with pdu bench on the GPU
#   and scored with pdu score-bench.  The GPU must reproduce the CPU
#   reference exactly (units 9/9, Jaccard 0.982; mixed 0 units; nocomm 7/9).
# Part B, MD: T4L (VAR, default GA) with NREP replicas (default 2) at 500 ps,
#   K 10, with lighter settings (16 starts, 32 null shifts, fewer bootstraps)
#   so it finishes in well under an hour.  The summary also checks that
#   growth and re-scoring now give the same nu_in for the same residue set
#   (the batched-GPU bug fixed in 1.0.5a9).
# Output: $OUTROOT/quick_<date>/ (runs, score tables, summary.txt).
set -euo pipefail

PROJECT="${PROJECT:-/home/mmm0724/Scratch/Projects/pdudynamics}"
MDDIR="${MDDIR:-$PROJECT/mddata}"
OUTROOT="${OUTROOT:-$PROJECT/results}"
PDU_ENV="${PDU_ENV:-$HOME/pypdu-ng-env.sh}"
PART="${PART:-all}"                  # all | synthetic | md
VAR="${VAR:-GA}"
NREP="${NREP:-2}"                    # 1-3 replicas
K="${K:-10}"
DEVICE="${DEVICE:-cuda}"              # cpu only for testing the script
PRESET="${PRESET:-final/t4l_final_tau0500ps}"
OUT="${OUT:-$OUTROOT/quick_$(date +%Y%m%d_%H%M)}"

# shellcheck disable=SC1090
[ -f "$PDU_ENV" ] && source "$PDU_ENV"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/summary.txt") 2>&1
if [ "$DEVICE" = cuda ]; then
  nvidia-smi -L || { echo "no GPU here: run this inside srun on a GPU node"; exit 1; }
fi
python -c "import pdukit, torch; print('pdukit', pdukit.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
echo "out $OUT"

# ---------------------------------------------------------------- part A
if [ "$PART" = all ] || [ "$PART" = synthetic ]; then
  echo; echo "== A. synthetic (100 residues, known answer) =="
  for d in units mixed nocomm; do
    t0=$SECONDS
    pdu bench -p synthetic100 -o "$OUT/syn_${d}_g0" --log-level quiet \
      --set bench-design="$d" bench-seed=0 lag=1 device="$DEVICE" \
      > "$OUT/syn_${d}_g0.log" 2>&1 \
      && echo "  $d: done in $(( SECONDS - t0 )) s" \
      || { echo "  $d: FAILED, see $OUT/syn_${d}_g0.log"; tail -5 "$OUT/syn_${d}_g0.log"; }
  done
  pdu score-bench "$OUT"/syn_*_g0 -o "$OUT/syn_scores" --n-random 300 \
    > "$OUT/syn_scores.log" 2>&1 || tail -5 "$OUT/syn_scores.log"
  python - "$OUT/syn_scores/synthetic_runs.csv" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
keys = ["n_planted", "n_found", "recovered", "mean_best_jaccard",
        "real_cores", "false_units", "unassigned_pct", "core_sizes"]
for r in rows:
    name = r.get("run") or r.get("design") or "?"
    print(f"  {name:12s} " + "  ".join(f"{k}={r.get(k, '')}" for k in keys))
print("  expected (CPU reference, identical to 21 Nov): units 9 found, 9"
      " recovered, Jaccard 0.982, 0 false, sizes 4 8 11 16 12 16 10 6 14;"
      " mixed 0 units, 100% unassigned; nocomm 10 found, 7 recovered,"
      " 3 false (uncoupled units need more starts)")
EOF
fi

# ---------------------------------------------------------------- part B
if [ "$PART" = all ] || [ "$PART" = md ]; then
  echo; echo "== B. T4L $VAR, $NREP replica(s), 500 ps, K $K (light settings) =="
  F=()
  for f in "$MDDIR"/CONV-PROD-R*-ATM-110_129-"$VAR".xtc; do
    n=$(basename "$f" | sed -E 's/^CONV-PROD-R0*([0-9]+)-.*/\1/')
    [ "$n" -le "$NREP" ] && F+=("$n:$f")
  done
  mapfile -t F < <(printf '%s\n' "${F[@]}" | sort -t: -k1,1n | cut -d: -f2-)
  [ "${#F[@]}" -gt 0 ] || { echo "no $VAR trajectories in $MDDIR"; exit 1; }
  TOP="$MDDIR/ATM-110_129-$VAR.pdb"; [ -f "$TOP" ] || TOP="$MDDIR/ATM-110_129-$VAR.tpr"
  RUN="$OUT/md_${VAR}_R${#F[@]}"
  t0=$SECONDS
  pdu run -p "$PRESET" -f "${F[@]}" -s "$TOP" -o "$RUN" --log-level info \
    --set device="$DEVICE" rse-mode=fixed rse-components="$K" \
          feature-cache="$OUTROOT/feature_cache" \
          dec-seeds=16 n-null=32 cohesion-boot=20 split-null=99 \
    > "$RUN.log" 2>&1 || { echo "  FAILED, see $RUN.log"; tail -15 "$RUN.log"; exit 1; }
  echo "  finished in $(( (SECONDS - t0) / 60 )) min"
  python - "$RUN" <<'EOF'
import csv, json, sys
from pathlib import Path
import numpy as np
run = Path(sys.argv[1])
r = json.load(open(run / "results.json"))
units = r["units_final"]
sizes = sorted((u["size"] for u in units), reverse=True)
print(f"  units {len(units)}  sizes {sizes}")
b = r.get("blockiness", {})
if b:
    print(f"  blockiness AUC {b['auc']:.3f} (random {b['null_auc_mean']:.3f}),"
          f" ratio {b['ratio']:.2f}")
rows = list(csv.DictReader(open(run / "incoming_split_units.csv")))
if rows:
    coh = [float(x["cohesion"]) for x in rows]
    nu = [float(x["nu_in"]) for x in rows]
    print(f"  cohesion median {np.median(coh):.2f} [{min(coh):.2f}-{max(coh):.2f}]"
          f"  nu_in median {np.median(nu):.2f} [{min(nu):.2f}-{max(nu):.2f}]")
cls = {}
for x in csv.DictReader(open(run / "incoming_residue_classes.csv")):
    cls[x["cls"]] = cls.get(x["cls"], 0) + 1
print(f"  residue classes {cls}")
cand = {tuple(sorted(map(int, x["residues"].split()))): float(x["nu_in"])
        for x in csv.DictReader(open(run / "incoming_candidates.csv"))}
split = json.load(open(run / "incoming_split.json"))
diffs = []
for i in split["roots"]:
    n = split["nodes"][i]
    g = cand.get(tuple(sorted(n["residues"])))
    if g is not None:
        diffs.append((n["size"], g, n["nu_in"]))
print("  same set, nu_in at growth vs re-scored (must agree after the fix):")
for s, g, v in sorted(diffs, reverse=True)[:6]:
    print(f"    size {s:3d}: {g:.3f} vs {v:.3f}  {'ok' if abs(g - v) < 1e-3 else 'DIFFERENT'}")
cs = sorted(len(k) for k in cand)
print(f"  growth candidate sizes {cs}")
EOF
fi
echo; echo "summary: $OUT/summary.txt"
