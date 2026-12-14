#!/bin/bash
# Download mdCATH .h5 files for GPU tasks that cannot reach the internet
# (submit_mdcath_young.sh with ONLINE=0).  Run on a Young-ng login node:
#   nohup bash stage_mdcath_young.sh > $PROJECT/mdcath/stager.log 2>&1 &
# A running task asks for a domain by touching $CACHE/want/<domain> (the
# current one and the next one), so at most two files per running task are on
# disk; the task deletes each .h5 right after converting it.  The stager stops
# by itself after IDLE_MIN minutes with nothing asked for.
set -euo pipefail
PROJECT="${PROJECT:-/home/mmm0724/Scratch/Projects/pdudynamics}"
MDC="${MDC:-$PROJECT/mdcath}"
CACHE="${CACHE:-$MDC/h5}"
PDU_ENV="${PDU_ENV:-$HOME/pypdu-ng-env.sh}"
IDLE_MIN="${IDLE_MIN:-60}"
# shellcheck disable=SC1090
source "$PDU_ENV"
mkdir -p "$CACHE/want" "$CACHE/data"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"  # your login token, if any (huggingface-cli login)
export HF_HOME="$MDC/hf_home" HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1
idle=0
while [ "$idle" -lt $(( IDLE_MIN * 2 )) ]; do
  mapfile -t W < <(ls -tr "$CACHE/want" 2>/dev/null)
  [ "${#W[@]}" -eq 0 ] && { idle=$((idle + 1)); sleep 30; continue; }
  idle=0
  for d in "${W[@]}"; do
    f="$CACHE/data/mdcath_dataset_$d.h5"
    if [ ! -s "$f" ]; then
      touch "$f.part"
      if python - "$CACHE" "$d" <<'PY'
import sys
from huggingface_hub import hf_hub_download
hf_hub_download("compsciencelab/mdCATH", f"data/mdcath_dataset_{sys.argv[2]}.h5",
                repo_type="dataset", local_dir=sys.argv[1])
PY
      then echo "$(date +%T) staged $d ($(du -h "$f" | cut -f1))"
      else echo "$(date +%T) FAILED $d"; fi
      rm -f "$f.part"
    fi
    rm -f "$CACHE/want/$d"
  done
done
echo "$(date +%T) nothing asked for in $IDLE_MIN min; stopping"
