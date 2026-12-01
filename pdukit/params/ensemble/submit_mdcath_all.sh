#!/bin/bash
# Every mdCATH domain with the per-residue tICA K held fixed.
#
#   bash pdukit/params/ensemble/submit_mdcath_all.sh          # all domains, K = 8
#   MAXJOBS=40 bash ...                                       # smaller QOS limit
#   FIXED_K=10 TEMPERATURE=413 bash ...
#   FROM=2001 N=2000 bash ...                                 # one slice of the list
#   SELECTED=mdcath_todo.txt bash ...                         # only the domains with no result yet:
#     cat mdcath/data/domains_no_result.txt \
#         mdcath/data/domains_not_in_summary.txt | sort -u > mdcath_todo.txt
#   SUBMIT=echo bash ...                                      # show the jobs
#
# Every element of an array counts against the QOS submit limit, so one task
# per domain is refused with QOSMaxSubmitJobPerUserLimit.  MAXJOBS is the most
# array elements to submit at once; PER_TASK follows from it, and each task
# works through its domains in turn.  Jobs already queued count too, so lower
# MAXJOBS when something else is pending.  Check the limit with:
#   sacctmgr -n show assoc user=$USER format=User,QOS,MaxSubmitJobs
#   sacctmgr -n show qos format=Name,MaxSubmitJobsPU,MaxJobsPU
#
# AssocGrpCPUMinutesLimit is a different thing: the allocation, not a job
# count.  Slurm charges the REQUESTED wall time times every core on the node,
# whether the job uses them or not, so --time is the knob that matters: 12 h
# on a 288-core node reserves 207,360 CPU-minutes PER TASK.  TIME is 2 h here
# because a task writes each domain as it finishes, so a task cut short by the
# limit loses only the domain in flight.  Check what is left with:
#   sacctmgr -n show assoc user=$USER format=Account,GrpTRESMins,GrpTRESRunMins
#   sshare -U -u $USER
#
# LAG is in FRAMES and mdCATH frames are 1 ns apart (confirmed on 1ztdA00,
# 21 Oct 2026; mdcath_to_xtc.py writes them with --dt-ns 1 and the preset has
# frame-ps = 1000).  The shortest lag this data allows is therefore 1 frame =
# 1 ns.  100 ps would need the trajectories re-extracted at finer spacing,
# which the published dataset does not provide.
#
# Uses submit_mdcath_array.slurm.  FORCE=1 is the default here and matters:
# 4567 of the 5398 domains already have a checked run from the auto-K campaign,
# and that script SKIPS a domain whose run was already checked unless FORCE=1.
# Left at its default this campaign would quietly have done only the ~831
# domains that failed or were never run.  Conversion is guarded separately (it
# converts only when topology.pdb is missing), so rerunning the 4567 costs no
# downloads; the rest are downloaded and converted as they come up.  Each run
# goes in its own pdu_incoming_<jobid> folder, so the auto-K results stay.
# Slurm caps array size (often 1001), so PER_TASK domains share one task.
set -euo pipefail
FIXED_K="${FIXED_K:-8}"
LAG="${LAG:-1}"                       # frames; 1 frame = 1 ns here
TEMPERATURE="${TEMPERATURE:-320}"
MAXJOBS="${MAXJOBS:-100}"             # array elements per submission (QOS limit)
FORCE="${FORCE:-1}"                   # 1 = rerun domains already done at auto K
FROM="${FROM:-1}"                     # first row of the domain list to run
CONCURRENT="${CONCURRENT:-40}"        # tasks running at once
TIME="${TIME:-02:00:00}"              # REQUESTED time: the budget is charged on this
CORES="${CORES:-288}"                 # cores per node, for the budget estimate
SUBMIT="${SUBMIT:-sbatch}"
WORKINGDIR="${WORKINGDIR:-/projects/u6wf/scdantu/Projects/pdudynamics}"
SELECTED="${SELECTED:-$WORKINGDIR/mdcath/data/mdcath_all.tsv}"
[ -f "$SELECTED" ] || { echo "domain list not found: $SELECTED" >&2; exit 1; }

ROWS=$(grep -cv '^[[:space:]]*\(#\|$\)' "$SELECTED")
ROWS=$(( ROWS - 1 ))                  # the header
TOTAL="${N:-$(( ROWS - FROM + 1 ))}"
[ "$TOTAL" -gt 0 ] || { echo "nothing to do: FROM=$FROM of $ROWS rows" >&2; exit 1; }
PER_TASK="${PER_TASK:-$(( (TOTAL + MAXJOBS - 1) / MAXJOBS ))}"
TASKS=$(( (TOTAL + PER_TASK - 1) / PER_TASK ))
echo "mdCATH: $TOTAL domains, K = $FIXED_K (fixed), lag = $LAG frame(s) = $LAG ns, T = ${TEMPERATURE} K"
echo "  $TASKS array tasks x $PER_TASK domains, $CONCURRENT at a time, list $SELECTED"
[ "$FROM" -gt 1 ] && echo "  rows $FROM-$(( FROM + TOTAL - 1 )) of $ROWS"
[ "$FORCE" = 1 ] && echo "  FORCE=1: domains already run at auto K are redone (no re-download)" \
                 || echo "  FORCE=0: domains with a checked run are SKIPPED"
_H=${TIME%%:*}
echo "  budget if every task runs the full $TIME on $CORES cores: about"
echo "  $(( TASKS * _H * 60 * CORES )) CPU-minutes ($TASKS x $_H h x $CORES); compare with"
echo "    sacctmgr -n show assoc user=\$USER format=Account,GrpTRESMins,GrpTRESRunMins"
if [ "$TASKS" -gt "$MAXJOBS" ]; then
  echo "  $TASKS tasks is over MAXJOBS=$MAXJOBS: raise PER_TASK or lower MAXJOBS" >&2
  exit 1
fi
echo "  if sbatch answers QOSMaxSubmitJobPerUserLimit, lower MAXJOBS (jobs"
echo "  already queued count too) and check with:"
echo "    sacctmgr -n show assoc user=\$USER format=User,QOS,MaxSubmitJobs"

SELECTED="$SELECTED" TEMPERATURE="$TEMPERATURE" PER_TASK="$PER_TASK" \
FORCE="$FORCE" OFFSET="$(( FROM - 1 ))" \
PARAMS="pdukit/params/final/mdcath_final.ppf" \
PDU_ARGS="rse-mode=fixed rse-components=$FIXED_K lag=$LAG" \
  $SUBMIT --array="1-${TASKS}%${CONCURRENT}" --time="$TIME" --export=ALL \
  pdukit/hpc/mdcath/submit_mdcath_array.slurm
