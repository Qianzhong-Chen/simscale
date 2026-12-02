#!/usr/bin/env bash
# Poll dgx01 every 3 min; whenever 2 GPUs are fully idle (0 compute processes, < 1 GB), launch the next queued v2
# run on them with launch_dgx01_v2.sh (which re-checks). Runs listed as "RUN:RUNID:OUTNAME:VAR". Max 2 v2 runs live.
#   bash autolaunch_v2.sh "r3_combined:r3_combined_v2:scene_object_real:scene_v4" "r1_scenario:r1_scenario_v2:scene_real:scene_v4"
set -uo pipefail
SSH="ssh -o ConnectTimeout=60 -o BatchMode=yes xdof-dgx01"
R=/nfs_exp/david_chen/policy_improve_20261117_v2/data
for spec in "$@"; do
  IFS=: read RUN RUNID OUTNAME VAR <<< "$spec"
  for i in $(seq 1 240); do
    # [t] keeps pgrep from matching the ssh shell that carries this very command (that self-match blocked every launch)
    live=$($SSH "pgrep -u david_chen -fc 'scripts/[t]rain.py pi05_yam_dish_pim_l_'" 2>/dev/null); live=${live:-9}
    idle=$($SSH 'for g in 0 1 2 3 4 5 6 7; do n=$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | grep -c .); u=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " "); [ "$n" = 0 ] && [ "$u" -lt 1024 ] && printf "%s " $g; done' 2>/dev/null)
    set -- $idle
    if [ "${live:-9}" -lt 2 ] && [ $# -ge 2 ]; then
      G="$1,$2"
      out=$($SSH "RUN=$RUN RUNID=$RUNID OUTNAME=$OUTNAME VAR=$VAR GPUS=$G bash $R/tools_v2/launch_dgx01_v2.sh 2>&1 | tail -4" 2>&1)
      echo "$(date '+%F %T') $RUNID on GPUs $G: $out"
      echo "$out" | grep -q "launched pid" && break
    fi
    echo "$(date '+%T') waiting: live=$live idle=[$idle]"
    sleep 180
  done
done
echo "autolaunch done $(date '+%F %T')"
