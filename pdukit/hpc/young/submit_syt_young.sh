#!/bin/bash
# Synaptotagmin-1 C2A on UCL MMM Hub Young-ng (Slurm, A100 40 GB), with the
# pip-installed pdukit.  Run it on a Young-ng login node; it submits itself
# as one Slurm job and makes the log folder first.  Same layout and settings
# style as submit_t4l_young.sh.
#
#   bash submit_syt_young.sh                         92 replicas, preset settings
#   TAG=ens10 bash submit_syt_young.sh               preset settings (10 repeats)
#   REPLICAS=1-46 bash submit_syt_young.sh           first half of the replicas
#   PRESET=final/syt_final_tau1ns bash ...           another preset
#   EXTRA="key=value ..." bash ...                   more settings
#   FORCE=1 bash ...                                 redo / resume a run
#   DRY=1 bash ...                                   print the sbatch command
#
# Data (as on Isambard): $SYTDIR/0cal_dynNN.1/hsynapto-protein-stride10.xtc
# (NN = 01..92, 100 ps frames, 20000 frames each) and the topology
# $SYTDIR/hsynapto-protein.pdb (128 residues).  Copy the syt-upload folder to
# $MDDIR first if it is not there:
#   rsync -av <isambard-or-mac>:.../mddata/syt-upload/ $MDDIR/syt-upload/
#
# Output: $OUTROOT/SYT-R<n>-K<K>-Tau<tau>[-<TAG>]/ (results.json, residues.csv,
# pdu.log, tables); logs in $OUTROOT/logs; feature cache in
# $OUTROOT/feature_cache.
set -euo pipefail

PROJECT="${PROJECT:-/home/mmm0724/Scratch/Projects/pdudynamics}"
MDDIR="${MDDIR:-$PROJECT/mddata}"
SYTDIR="${SYTDIR:-$MDDIR/syt-upload}"
OUTROOT="${OUTROOT:-$PROJECT/results}"
PDU_ENV="${PDU_ENV:-$HOME/pypdu-ng-env.sh}"
REPLICAS="${REPLICAS:-1-92}"
PRESET="${PRESET:-final/syt_final_tau0500ps}"
K="${K:-}"                                       # empty = the preset's value (recommended)
REPEATS="${REPEATS:-}"                           # empty = the preset's ensemble-repeats
EXTRA="${EXTRA:-}"
TAG="${TAG:-}"
TIME="${TIME:-48:00:00}"
MEM="${MEM:-200G}"
CPUS="${CPUS:-16}"

# ---- on the login node: check the data, then submit -----------------------
if [ -z "${SLURM_JOB_ID:-}" ]; then
  n=$(ls "$SYTDIR"/0cal_dyn*.1/hsynapto-protein-stride10.xtc 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || { echo "no Syt trajectories under $SYTDIR (see the header)"; exit 1; }
  [ -f "$SYTDIR/hsynapto-protein.pdb" ] || { echo "no $SYTDIR/hsynapto-protein.pdb"; exit 1; }
  echo "found $n Syt trajectories in $SYTDIR"
  mkdir -p "$OUTROOT/logs"
  cmd=(sbatch --job-name="pdu_${PRESET##*/}${K:+_K$K}"
       --nodes=1 --ntasks-per-node=1 --cpus-per-task="$CPUS" --mem="$MEM"
       --gres=gpu:1,tmpfs:20G --time="$TIME"
       --output="$OUTROOT/logs/%x-%j.out"
       --export=ALL,PROJECT="$PROJECT",MDDIR="$MDDIR",SYTDIR="$SYTDIR",OUTROOT="$OUTROOT",PDU_ENV="$PDU_ENV",REPLICAS="$REPLICAS",PRESET="$PRESET",K="$K",REPEATS="$REPEATS",TAG="$TAG",FORCE="${FORCE:-0}"
       "$0")
  [ -n "${EXTRA}" ] && export EXTRA
  if [ -n "${DRY:-}" ]; then
    printf '%q ' "${cmd[@]}"; echo
    exit 0
  fi
  "${cmd[@]}"
  exit 0
fi

# ---- inside the job ---------------------------------------------------------
if [ -f "$PDU_ENV" ]; then
  # shellcheck disable=SC1090
  source "$PDU_ENV"
else
  module purge
  module load ucl-stack/2025-12
  module load python/3.11.9/gcc-12.3.0-avx2-ym6ns5x
  source /home/mmm0724/Scratch/applications/venv/pypdu-ng/bin/activate
fi

LO="${REPLICAS%-*}"; HI="${REPLICAS#*-}"
F=()
for f in "$SYTDIR"/0cal_dyn*.1/hsynapto-protein-stride10.xtc; do
  n=$(basename "$(dirname "$f")" | sed -E 's/^0cal_dyn0*([0-9]+)\.1$/\1/')
  if [ "$n" -ge "$LO" ] && [ "$n" -le "$HI" ]; then F+=("$n:$f"); fi
done
mapfile -t F < <(printf '%s\n' "${F[@]}" | sort -t: -k1,1n | cut -d: -f2-)
[ "${#F[@]}" -gt 0 ] || { echo "no trajectories in $SYTDIR for $REPLICAS"; exit 1; }
TOP="$SYTDIR/hsynapto-protein.pdb"

TAU=$(echo "$PRESET" | sed -nE 's/.*tau0*([0-9]+(ps|ns)).*/\1/p')
if [ -z "$K" ]; then
  PPF="$(python -c 'import os, pdukit; print(os.path.dirname(pdukit.__file__))')/params/$PRESET.ppf"
  K=$(sed -nE 's/^rse-components *= *(-?[0-9]+).*/\1/p' "$PPF" | head -1)
  [ "$K" = -1 ] && K=auto
  K_FROM_PRESET=1
fi
LABEL="SYT-R${#F[@]}-K$K-Tau${TAU:-x}${TAG:+-$TAG}"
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

echo "Syt C2A  replicas ${#F[@]} ($REPLICAS)  topology $(basename "$TOP")"
echo "preset $PRESET  K $K${K_FROM_PRESET:+ (preset)}  repeats ${REPEATS:-preset}  extra: ${EXTRA:-none}"
echo "out $OUT"
nvidia-smi -L || true
python -c "import pdukit, torch; print('pdukit', pdukit.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

pdu run -p "$PRESET" -f "${F[@]}" -s "$TOP" -o "$OUT" --log-level info \
    --set "${SET[@]}"
