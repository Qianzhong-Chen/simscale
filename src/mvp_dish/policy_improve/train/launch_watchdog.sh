#!/usr/bin/env bash
# Run launch_lambda_ft.sh under a stall watchdog. 2026-11-19: the SkyPilot API server lost both FT2/FT3 launch
# requests at 06:42 ("request_task is None") and the --retry-until-up clients then hung silently for 6 h.
# Each attempt runs a frozen copy of the launcher (never edit a running script) in its own process group, logging to
# <LOG stem>_tryN.log. While the instance is not up yet ("pull 10k" not logged), sky prints a retry line every ~30 s,
# so a log silent for STALL_MIN (20) min is a stall; after that, 60 min. On a stall or a launch-phase failure: kill the
# process group, cancel this cluster's launch requests on the API server, relaunch (same cluster name; a cluster that
# came up in between is adopted). A failure after the instance is up (pull mismatch, dataloader check) stops here.
#   RUN=ft2_real_expert CL=pim-ft2b INIT_S3=... DS_READY_LOG=... LOG=<watchdog log> bash launch_watchdog.sh
#   round 3: LAUNCHER=launch_lambda_r3.sh UP_MARK=INSTANCE_UP RUN=r3 CL=pim-r3c NGPU=4 ARMS=C LOG=... bash launch_watchdog.sh
set -uo pipefail
: "${RUN:?}" "${CL:?}" "${LOG:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"  # run frozen copies from the lambda log dir
STALL_MIN=${STALL_MIN:-20}; MAX_TRY=${MAX_TRY:-30}
LAUNCHER=${LAUNCHER:-launch_lambda_ft.sh}; UP_MARK=${UP_MARK:-pull 10k}   # UP_MARK: launcher line once the instance is up
SKY=~/.local/bin/sky
say() { echo "$(date '+%F %T') watchdog $CL: $*" >> "$LOG"; }
cancel_requests() {
  local ids; ids=$(timeout 120 $SKY api status -v 2>/dev/null | awk -v c="$CL" '$3=="sky.launch" && $4==c && ($NF=="RUNNING" || $NF=="PENDING") {print $1}')
  [[ -n "$ids" ]] && { say "cancel launch requests: $(echo $ids)"; timeout 120 $SKY api cancel $ids > /dev/null 2>&1; }
  true
}
for n in $(seq 1 $MAX_TRY); do
  tl="${LOG%.log}_try$n.log"
  frozen="$(dirname "$LOG")/${LAUNCHER%.sh}_${CL}_try$n.sh"
  cp "$P/$LAUNCHER" "$frozen"
  say "try $n: $frozen -> $tl"
  PIM_TRAIN_DIR=$P setsid bash "$frozen" > "$tl" 2>&1 &
  pid=$!
  stalled=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    lim=$STALL_MIN; grep -q "$UP_MARK" "$tl" && lim=60
    age=$(( ($(date +%s) - $(stat -c %Y "$tl")) / 60 ))
    if (( age >= lim )); then
      stalled=1; say "try $n: log silent ${age} min (limit $lim); kill process group $pid"
      kill -TERM -- -$pid 2>/dev/null; sleep 10; kill -KILL -- -$pid 2>/dev/null
      break
    fi
  done
  wait $pid 2>/dev/null; rc=$?
  if (( stalled == 0 && rc == 0 )); then say "try $n: launcher finished rc=0 (training submitted)"; echo "WATCHDOG_OK $CL"; exit 0; fi
  if (( stalled == 0 )) && grep -q "$UP_MARK" "$tl"; then
    say "try $n: launcher failed rc=$rc after the instance came up; stop (see $tl)"; echo "WATCHDOG_FAIL $CL rc=$rc"; exit 1
  fi
  say "try $n: launch phase ended (rc=$rc, stalled=$stalled); cancel requests, relaunch in 60 s"
  cancel_requests; sleep 60
done
say "gave up after $MAX_TRY tries"; echo "WATCHDOG_FAIL $CL tries"; exit 1
