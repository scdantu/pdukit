#!/bin/bash
# T4L variants on UCL MMM Hub Young-ng (Slurm, A100 40 GB), with the
# pip-installed pdukit.  Run it on a Young-ng login node; it submits itself
# as a Slurm array (one task per variant) and makes the log folder first.
#
#   bash submit_t4l_young.sh                          GA and L99A, preset settings
#   VARIANTS="GA L99A IV QV" bash submit_t4l_young.sh
#   PRESET=final/t4l_final_tau1ns K=auto bash submit_t4l_young.sh
#   EXTRA="merge-overlap-measure=jaccard max-size-fraction=0.25" bash ...
#   REPEATS=5 bash submit_t4l_young.sh                override the preset's 10 repeats
#   REPLICAS=1-5 LEN=25us bash submit_t4l_young.sh    first five replicas
#   FORCE=1 bash ...                                  redo finished runs
#   DRY=1 bash ...                                    print the commands only
#
# Output: $OUTROOT/<variant>-R<n>-<LEN>-K<K>-Tau<tau>[-<TAG>]/  (results.json,
# residues.csv, pdu.log, tables); logs in $OUTROOT/logs; the feature cache
# (shared, readable names) in $OUTROOT/feature_cache.  Settings below can be
# exported before running; see plan/mmm-young-how-to-run-pdukit in the project.
set -euo pipefail

PROJECT="${PROJECT:-/home/mmm0724/Scratch/Projects/pdudynamics}"
MDDIR="${MDDIR:-$PROJECT/mddata}"
OUTROOT="${OUTROOT:-$PROJECT/results}"
PDU_ENV="${PDU_ENV:-$HOME/pypdu-ng-env.sh}"     # modules + venv (see below)
VARIANTS="${VARIANTS:-GA L99A}"
REPLICAS="${REPLICAS:-1-10}"                     # range of replica numbers
LEN="${LEN:-50us}"                               # label only: data per variant
PRESET="${PRESET:-final/t4l_final_tau0500ps}"
K="${K:-}"                                       # empty = the preset's value (recommended)
REPEATS="${REPEATS:-}"                           # empty = the preset's ensemble-repeats
EXTRA="${EXTRA:-}"                               # more key=value settings
TAG="${TAG:-}"                                   # suffix for the folder name
TIME="${TIME:-48:00:00}"
MEM="${MEM:-200G}"
CPUS="${CPUS:-16}"

# ---- on the login node: submit this script as an array ------------------
if [ -z "${SLURM_JOB_ID:-}" ]; then
  read -r -a V <<< "$VARIANTS"
  mkdir -p "$OUTROOT/logs"
  cmd=(sbatch --job-name="pdu_${PRESET##*/}${K:+_K$K}" --array="0-$(( ${#V[@]} - 1 ))"
       --nodes=1 --ntasks-per-node=1 --cpus-per-task="$CPUS" --mem="$MEM"
       --gres=gpu:1,tmpfs:20G --time="$TIME"
       --output="$OUTROOT/logs/%x-%A_%a.out"
       --export=ALL,PROJECT="$PROJECT",MDDIR="$MDDIR",OUTROOT="$OUTROOT",PDU_ENV="$PDU_ENV",VARIANTS="$VARIANTS",REPLICAS="$REPLICAS",LEN="$LEN",PRESET="$PRESET",K="$K",REPEATS="$REPEATS",TAG="$TAG",FORCE="${FORCE:-0}"
       "$0")
  [ -n "${EXTRA}" ] && export EXTRA
  if [ -n "${DRY:-}" ]; then
    printf '%q ' "${cmd[@]}"; echo
    exit 0
  fi
  "${cmd[@]}"
  exit 0
fi

# ---- inside the job -------------------------------------------------------
if [ -f "$PDU_ENV" ]; then
  # shellcheck disable=SC1090
  source "$PDU_ENV"
else
  module purge
  module load ucl-stack/2025-12
  module load python/3.11.9/gcc-12.3.0-avx2-ym6ns5x
  source /home/mmm0724/Scratch/applications/venv/pypdu-ng/bin/activate
fi

read -r -a V <<< "$VARIANTS"
VAR="${V[$SLURM_ARRAY_TASK_ID]}"
LO="${REPLICAS%-*}"; HI="${REPLICAS#*-}"

# trajectories CONV-PROD-R<n>-ATM-110_129-<variant>.xtc; R0001..R00010 have
# irregular zero padding, so select by the number, not the name
F=()
for f in "$MDDIR"/CONV-PROD-R*-ATM-110_129-"$VAR".xtc; do
  n=$(basename "$f" | sed -E 's/^CONV-PROD-R0*([0-9]+)-.*/\1/')
  if [ "$n" -ge "$LO" ] && [ "$n" -le "$HI" ]; then F+=("$n:$f"); fi
done
mapfile -t F < <(printf '%s\n' "${F[@]}" | sort -t: -k1,1n | cut -d: -f2-)
[ "${#F[@]}" -gt 0 ] || { echo "no trajectories for $VAR in $MDDIR"; exit 1; }

TOP="$MDDIR/ATM-110_129-$VAR.pdb"
[ -f "$TOP" ] || TOP="$MDDIR/ATM-110_129-$VAR.tpr"
[ -f "$TOP" ] || { echo "no topology for $VAR in $MDDIR"; exit 1; }

TAU=$(echo "$PRESET" | sed -nE 's/.*tau0*([0-9]+(ps|ns)).*/\1/p')
if [ -z "$K" ]; then
  PPF="$(python -c 'import os, pdukit; print(os.path.dirname(pdukit.__file__))')/params/$PRESET.ppf"
  K=$(sed -nE 's/^rse-components *= *(-?[0-9]+).*/\1/p' "$PPF" | head -1)
  [ "$K" = -1 ] && K=auto
  K_FROM_PRESET=1
fi
LABEL="$VAR-R${#F[@]}-$LEN-K$K-Tau${TAU:-x}${TAG:+-$TAG}"
OUT="$OUTROOT/$LABEL"
mkdir -p "$OUT" "$OUTROOT/feature_cache"

if [ -f "$OUT/results.json" ] && [ "${FORCE:-0}" != 1 ] \
   && grep -q '"units_final"\|"incoming_ports"' "$OUT/results.json" 2>/dev/null; then
  echo "finished already: $OUT (FORCE=1 to redo)"; exit 0
fi

# Science settings come from the preset; only explicit overrides are passed.
SET=(device=cuda feature-cache="$OUTROOT/feature_cache")
if [ -n "$K" ] && [ -z "${K_FROM_PRESET:-}" ]; then
  if [ "$K" = auto ]; then SET+=(rse-mode=auto rse-components=-1)
  else SET+=(rse-mode=fixed rse-components="$K"); fi
fi
[ -n "$REPEATS" ] && SET+=(ensemble-repeats="$REPEATS")
# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && { echo "!! EXTRA overrides the preset: $EXTRA"; SET+=($EXTRA); }

echo "variant $VAR  replicas ${#F[@]} ($REPLICAS)  topology $(basename "$TOP")"
echo "preset $PRESET  K $K${K_FROM_PRESET:+ (preset)}  repeats ${REPEATS:-preset}  extra: ${EXTRA:-none}"
echo "out $OUT"
nvidia-smi -L || true
python -c "import pdukit, torch; print('pdukit', pdukit.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

pdu run -p "$PRESET" -f "${F[@]}" -s "$TOP" -o "$OUT" --log-level info \
    --set "${SET[@]}"
