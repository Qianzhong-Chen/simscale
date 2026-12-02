#!/usr/bin/env bash
# Round-3 placement on Lambda: wait for H100 capacity, then start one r3_cluster.sh per instance.
# Rules (pim 2026-11-20 01:46, budget = the user's ~$130):
#   - C on a 4x H100 (started first, it is the longest);
#   - A and B on a 2x H100 each; A + B together on a 4x only when no 2x is offered and C is placed;
#   - an 8x (all three) only if lambda_r3/ALLOW_8X exists (pim must OK it: it passes $130).
# PEND: the arms still to place (default "A B C"). Polls every 60 s; after starting a cluster it waits 3 min.
#   PEND="A B C" bash r3_place.sh
set -uo pipefail
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda_r3
SKYPY=/home/david_chen/lab42/.venv/bin/python
PEND=${PEND:-A B C}
# both 4x H100s from us-south-2 had GPUs 0-1 thermal-throttled (pim-r3c, pim-r3c2): ignore 4x capacity there and never
# launch a 4x there
export R3_EXCLUDE=${R3_EXCLUDE:-4x:us-south-2}
EXCL_4X=${EXCL_4X:-us-south-2}
say() { echo "$(date '+%F %T') place: $*"; }
pend_a=0; pend_b=0; pend_c=0
[[ " $PEND " == *" A "* ]] && pend_a=1; [[ " $PEND " == *" B "* ]] && pend_b=1; [[ " $PEND " == *" C "* ]] && pend_c=1
SUF=${SUF:-2}   # cluster-name suffix for this placement round (pim-r3c2, pim-r3a2, ...)
last=""
start() {  # start <cluster> <ngpu> <arms>
  local ex=""; [[ $2 == 4 ]] && ex=$EXCL_4X
  say "PLACE $1 H100:$2 arms [$3] (capacity: ${cap:-none}; excluded regions: ${ex:-none})"
  CL=$1 NGPU=$2 ARMS="$3" EXCLUDE_REGIONS=$ex PIM_TRAIN_DIR=$P setsid bash $P/r3_cluster.sh > $L/cluster_$1.log 2>&1 < /dev/null &
  sleep 180
}
say "start: pending [$PEND]"
while (( pend_a + pend_b + pend_c > 0 )); do
  cap=$(cd /tmp && timeout 60 $SKYPY $P/lambda_capacity.py 2>/dev/null | tail -1)
  [[ "$cap" != "$last" ]] && say "capacity now: [${cap}]"; last=$cap
  has() { [[ " $cap " == *" $1 "* ]]; }
  if (( pend_a && pend_b && pend_c )) && has 8x && ! has 4x && [[ -f $L/ALLOW_8X ]]; then
    start pim-r3x$SUF 8 "A B C"; pend_a=0; pend_b=0; pend_c=0
  elif (( pend_c )) && has 4x; then
    start pim-r3c$SUF 4 C; pend_c=0
  elif (( pend_a )) && has 2x; then
    start pim-r3a$SUF 2 A; pend_a=0
  elif (( pend_b )) && has 2x; then
    start pim-r3b$SUF 2 B; pend_b=0
  elif (( pend_a && pend_b && ! pend_c )) && has 4x && ! has 2x; then
    start pim-r3ab$SUF 4 "A B"; pend_a=0; pend_b=0
  else
    sleep 60
  fi
done
say "all pending arms placed"
