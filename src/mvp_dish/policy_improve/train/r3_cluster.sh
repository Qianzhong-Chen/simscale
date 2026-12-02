#!/usr/bin/env bash
# One round-3 cluster end to end: launch under the 20-min watchdog (launch_watchdog.sh + launch_lambda_r3.sh), then
# the finisher (finish_r3.sh: pushes, /nfs_us copies, sky down). Started by r3_place.sh.
#   CL=pim-r3c NGPU=4 ARMS=C bash r3_cluster.sh
set -uo pipefail
: "${CL:?}" "${NGPU:?}" "${ARMS:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda_r3
echo "$(date '+%F %T') r3_cluster $CL H100:$NGPU arms [$ARMS] start"
out=$(LAUNCHER=launch_lambda_r3.sh UP_MARK=INSTANCE_UP RUN=r3 CL=$CL NGPU=$NGPU ARMS="$ARMS" LOG=$L/watchdog_${CL}.log \
  PIM_TRAIN_DIR=$P bash $P/launch_watchdog.sh | tail -1)
echo "$(date '+%F %T') $out"
teardown() {  # sky down + a TEARDOWN line in place.log (pim 2026-11-20: log every teardown with its time)
  ~/.local/bin/sky down -y $CL 2>&1 | grep -v -i "key\|token\|secret" | tail -1
  echo "$(date '+%F %T') TEARDOWN $CL: $1" | tee -a $L/place.log
}
if [[ "$out" != "WATCHDOG_OK $CL" ]]; then
  echo "R3_CLUSTER_FAIL $CL (launch; see $L/watchdog_${CL}*.log)"
  if ~/.local/bin/sky status $CL 2>/dev/null | grep -qw "$CL"; then
    # the instance came up and the launcher failed after that: GPU fail-fast -> down now; else 20 min to look first
    if cat $L/watchdog_${CL}_try*.log 2>/dev/null | grep -q GPU_THROTTLED; then
      teardown "launch failed: GPU_THROTTLED (fail-fast)"
    else
      sleep $(( ${FAIL_GRACE_MIN:-20} * 60 ))
      [[ -f $L/KEEP_$CL ]] && { echo "KEEP_$CL present; $CL left up (autostop 120 min applies)"; exit 1; }
      teardown "launch failed after the instance came up (see the watchdog logs)"
    fi
  fi
  exit 1
fi
CL=$CL ARMS="$ARMS" PIM_TRAIN_DIR=$P bash $P/finish_r3.sh
rc=$?
echo "$(date '+%F %T') r3_cluster $CL finisher rc=$rc"
exit $rc
