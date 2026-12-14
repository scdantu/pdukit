#!/bin/bash
# Whole mdCATH on UCL MMM Hub Young-ng (Slurm, A100 40 GB), pip-installed
# pdukit.  Disk is scarce, so each domain is handled as
#     download .h5 -> convert one temperature to XTC -> delete .h5
#     -> pdu run -> delete the XTC trajectories
# and only the results, the topology and the residue-feature cache are kept
# (about 10 MB per domain).  Transient files go to the job's node-local
# tmpfs ($TMPDIR), not to Scratch.
#
# Run on a Young-ng login node:
#   PREPARE=1 bash submit_mdcath_young.sh   once: domain list (needs network)
#   ROWS=1 bash submit_mdcath_young.sh      test: first domain only
#   DRY=1 bash submit_mdcath_young.sh       print the sbatch command only
#   bash submit_mdcath_young.sh             all domains
#   bash submit_mdcath_young.sh status      done / failed / to do
#
# GPU nodes without internet: submit with ONLINE=0 and keep the stager running
# on the login node (it downloads only the files running tasks ask for):
#   nohup bash stage_mdcath_young.sh > $PROJECT/mdcath/stager.log 2>&1 &
#
# A finished domain (run/results.json with units) is skipped, so resubmitting
# the same command only does what is missing.  FORCE=1 redoes finished ones.
#
# Layout under $OUT (default $PROJECT/results/mdcath_T320_K8):
#   <domain>/topology.pdb, conversion.json      kept
#   <domain>/run/                               pdu output (results.json, pdu.log, tables)
#   <domain>/features/feats_*.npz               residue features (for pdu admissible later)
#   _status/<job>_<task>.tsv                    domain, ok|FAILED|nodata, seconds, time
# Install once in the venv: python -m pip install "pdukit[xtc,mdcath]==1.0.5a12" huggingface_hub mdtraj
set -euo pipefail

PROJECT="${PROJECT:-/home/mmm0724/Scratch/Projects/pdudynamics}"
MDC="${MDC:-$PROJECT/mdcath}"                       # domain list, staged .h5 (ONLINE=0)
LIST="${LIST:-$MDC/mdcath_all.tsv}"
CACHE="${CACHE:-$MDC/h5}"                            # used only with ONLINE=0
OUT="${OUT:-$PROJECT/results/mdcath_T320_K8}"
PDU_ENV="${PDU_ENV:-$HOME/pypdu-ng-env.sh}"
PRESET="${PRESET:-final/mdcath_final}"
TEMPERATURE="${TEMPERATURE:-320}"
K="${K:-8}"                                          # fixed K (decision 10 Dec 2026)
DEVICE="${DEVICE:-cuda}"
ONLINE="${ONLINE:-1}"                                # 1 = tasks download themselves
WAIT_MIN="${WAIT_MIN:-120}"                          # ONLINE=0: minutes to wait for a staged file
PER_TASK="${PER_TASK:-20}"                           # domains per array task
MAXRUN="${MAXRUN:-16}"                               # array tasks (GPUs) at once
ROWS="${ROWS:-}"                                     # empty = every domain in LIST
OFFSET="${OFFSET:-0}"                                # data rows to skip
KEEP_FAILED="${KEEP_FAILED:-0}"                      # 1 = keep XTC of failed domains
TIME="${TIME:-12:00:00}"
MEM="${MEM:-64G}"
CPUS="${CPUS:-8}"
TMPFS="${TMPFS:-20G}"
EXTRA="${EXTRA:-}"                                   # more key=value settings (flagged !!)

domains() {  # data rows of LIST, first column, header and comments skipped
  grep -v '^[[:space:]]*\(#\|$\)' "$LIST" | grep -v '^domain[[:space:]]' | awk -F'\t' '{print $1}'
}
finished() { grep -qs '"units_final"\|"incoming_ports"' "$OUT/$1/run/results.json"; }

activate() {
  if [ -f "$PDU_ENV" ]; then
    # shellcheck disable=SC1090
    source "$PDU_ENV"
  else
    module purge
    module load ucl-stack/2025-12
    module load python/3.11.9/gcc-12.3.0-avx2-ym6ns5x
    source /home/mmm0724/Scratch/applications/venv/pypdu-ng/bin/activate
  fi
  PKG="$(python -c 'import os, pdukit; print(os.path.dirname(pdukit.__file__))')"
}

# ---- login node ------------------------------------------------------------
if [ -z "${SLURM_JOB_ID:-}" ]; then
  if [ "${PREPARE:-0}" = 1 ]; then
    activate
    export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"  # your login token, if any (huggingface-cli login)
    export HF_HOME="$MDC/hf_home" HF_HUB_DISABLE_XET=1
    mkdir -p "$MDC"
    python - "$MDC" <<'PY'
import sys
from huggingface_hub import hf_hub_download
hf_hub_download("compsciencelab/mdCATH", "mdCATH_domains.txt",
                repo_type="dataset", local_dir=sys.argv[1])
PY
    curl -sSfL -o "$MDC/cath-domain-list.txt" \
      https://download.cathdb.info/cath/releases/latest-release/cath-classification-data/cath-domain-list.txt
    python "$PKG/hpc/mdcath/select_domains.py" --all \
      --mdcath-list "$MDC/mdCATH_domains.txt" --cath-list "$MDC/cath-domain-list.txt" -o "$LIST"
    echo "domains: $(domains | wc -l) in $LIST"
    exit 0
  fi
  [ -f "$LIST" ] || { echo "no domain list $LIST: run PREPARE=1 first" >&2; exit 1; }
  if [ "${1:-}" = status ]; then
    n=0; ok=0
    while read -r d; do n=$((n + 1)); finished "$d" && ok=$((ok + 1)); done < <(domains)
    failed=$(cat "$OUT"/_status/*.tsv 2>/dev/null | awk -F'\t' '$2!="ok"{print $1}' | sort -u \
             | while read -r d; do finished "$d" || echo "$d"; done | wc -l)
    echo "domains $n  done $ok  failed (not since redone) $failed  to do $((n - ok))"
    echo "kept on disk: $(du -sh "$OUT" 2>/dev/null | cut -f1)  staged .h5: $(ls "$CACHE"/data/*.h5 2>/dev/null | wc -l)"
    exit 0
  fi
  N="${ROWS:-$(domains | wc -l)}"
  NT=$(( (N + PER_TASK - 1) / PER_TASK ))
  [ "$ROWS" = 1 ] && PER_TASK=1 && NT=1
  mkdir -p "$OUT/logs" "$OUT/_status"
  cmd=(sbatch --job-name="pdu_mdcath_K$K" --array="1-$NT%$MAXRUN"
       --nodes=1 --ntasks-per-node=1 --cpus-per-task="$CPUS" --mem="$MEM"
       --gres="gpu:1,tmpfs:$TMPFS" --time="$TIME"
       --output="$OUT/logs/%x-%A_%a.out"
       --export=ALL,PROJECT="$PROJECT",MDC="$MDC",LIST="$LIST",CACHE="$CACHE",OUT="$OUT",PDU_ENV="$PDU_ENV",PRESET="$PRESET",TEMPERATURE="$TEMPERATURE",K="$K",DEVICE="$DEVICE",ONLINE="$ONLINE",WAIT_MIN="$WAIT_MIN",PER_TASK="$PER_TASK",OFFSET="$OFFSET",KEEP_FAILED="$KEEP_FAILED",FORCE="${FORCE:-0}"
       "$0")
  [ -n "$EXTRA" ] && export EXTRA
  echo "$N domains, $PER_TASK per task -> $NT tasks, at most $MAXRUN at once; ONLINE=$ONLINE"
  if [ -n "${DRY:-}" ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
  "${cmd[@]}"
  exit 0
fi

# ---- inside the job ----------------------------------------------------------
activate
TASK="$SLURM_ARRAY_TASK_ID"
FIRST=$(( (TASK - 1) * PER_TASK + 1 + OFFSET )); LAST=$(( TASK * PER_TASK + OFFSET ))
mapfile -t DOMS < <(domains | sed -n "${FIRST},${LAST}p")
[ "${#DOMS[@]}" -gt 0 ] || { echo "no rows $FIRST-$LAST"; exit 0; }
SCRATCH_TMP="${TMPDIR:-/tmp}/pdu_mdcath_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH_TMP" "$OUT/_status" "$CACHE/want"
trap 'rm -rf "$SCRATCH_TMP"' EXIT
# keep Hugging Face caches in the job's tmpfs (the xet chunk cache can reach GBs)
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"  # your login token, if any (huggingface-cli login)
export HF_HOME="$SCRATCH_TMP/hf" HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1
STATUS="$OUT/_status/${SLURM_ARRAY_JOB_ID}_${TASK}.tsv"
echo "task $TASK rows $FIRST-$LAST (${#DOMS[@]} domains) host $(hostname) tmp $SCRATCH_TMP"
python -c "import pdukit, torch; print('pdukit', pdukit.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())" || true
nvidia-smi -L || true

SET=(device="$DEVICE" rse-mode=fixed rse-components="$K")
# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && { echo "!! EXTRA overrides the preset: $EXTRA"; SET+=($EXTRA); }

h5_of() { echo "$1/data/mdcath_dataset_$2.h5"; }
request() { [ "$ONLINE" = 1 ] || touch "$CACHE/want/$1"; }   # ask the stager

get_h5() {  # prints the path of the domain's .h5, or fails
  local d="$1" f
  if [ "$ONLINE" = 1 ]; then
    python - "$SCRATCH_TMP" "$d" <<'PY' >/dev/null || return 1
import sys
from huggingface_hub import hf_hub_download
hf_hub_download("compsciencelab/mdCATH", f"data/mdcath_dataset_{sys.argv[2]}.h5",
                repo_type="dataset", local_dir=sys.argv[1])
PY
    h5_of "$SCRATCH_TMP" "$d"; return 0
  fi
  request "$d"; f=$(h5_of "$CACHE" "$d")
  for _ in $(seq 0 $(( WAIT_MIN * 2 ))); do
    [ -s "$f" ] && [ ! -e "$f.part" ] && { echo "$f"; return 0; }
    sleep 30
  done
  return 1
}

run_domain() {
  local d="$1" dir="$OUT/$1" x="$SCRATCH_TMP/$1" h5 rc=0
  mkdir -p "$dir" "$x"
  h5=$(get_h5 "$d") || { echo "[$d] no .h5"; return 2; }
  python "$PKG/hpc/mdcath/mdcath_to_xtc.py" "$d" --h5 "$h5" --temperature "$TEMPERATURE" \
      --dt-ns 1.0 -o "$x" > "$x/convert.log" 2>&1 || rc=1
  rm -f "$h5"                                   # the .h5 is never needed again
  [ "$rc" = 0 ] || { cat "$x/convert.log"; return 1; }
  cp "$x/topology.pdb" "$x/conversion.json" "$dir/"
  mapfile -t XTC < <(ls "$x"/rep_*.xtc | sort -V)
  echo "[$d] $(python -c "import json;i=json.load(open('$x/conversion.json'));print(i['n_residues'],'residues', i['frames_per_replicate'])")"
  pdu run -p "$PRESET" -f "${XTC[@]}" -s "$dir/topology.pdb" -o "$dir/run" --log-level info \
      --set "${SET[@]}" feature-cache="$dir/features" || rc=1
  if [ "$rc" = 0 ] || [ "$KEEP_FAILED" != 1 ]; then rm -rf "$x"; else mv "$x" "$dir/xtc_failed"; fi
  return "$rc"
}

NFAIL=0
for i in "${!DOMS[@]}"; do
  D="${DOMS[$i]}"
  if [ "${FORCE:-0}" != 1 ] && finished "$D"; then echo "[$D] done already"; continue; fi
  [ -n "${DOMS[$((i + 1))]:-}" ] && request "${DOMS[$((i + 1))]}"   # stager fetches the next one meanwhile
  T0=$(date +%s); echo "---- [$D] $(date +%T)"
  if run_domain "$D"; then S=ok; else rc=$?; S=FAILED; [ "$rc" = 2 ] && S=nodata; NFAIL=$((NFAIL + 1)); fi
  printf '%s\t%s\t%s\t%s\n' "$D" "$S" "$(( $(date +%s) - T0 ))" "$(date +%FT%T)" >> "$STATUS"
  echo "[$D] $S"
done
echo "task $TASK done: ${#DOMS[@]} domains, $NFAIL not ok"
