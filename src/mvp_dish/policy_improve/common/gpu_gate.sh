#!/usr/bin/env bash
# GPU gate for pim-* sessions (owner: policy_improve_manager; do not edit, ask the manager).  v4
#
# Usage:  src/mvp_dish/policy_improve/common/gpu_gate.sh <need_gb> <label> -- <command> [args...]
#   e.g.  gpu_gate.sh 10 pim-object-rs -- bash my_isaac_job.sh      # Isaac client of the shared server
#         gpu_gate.sh 8  pim-shared-server-10k -- bash serve.sh     # the shared 10k policy server (8121)
#
# v4 (2026-11-16 night): pim jobs may run CONCURRENTLY (the user: run both collections on the 5090).
# - A job starts only when ALL hold, checked twice 30 s apart under a short start lock:
#     free GPU memory >= need_gb + 4 GB headroom;
#     fewer than PIM_MAX_JOBS (default 3: one shared server + two Isaac clients) live pim jobs;
#     no Isaac / policy-server / eval process (anyone's) started in the last 5 min (memory still ramping).
# - The lock is held only while checking, never while the job runs; the job is registered in
#   /var/tmp/pim_gpu_jobs/ and unregistered on exit. A still-running v1-v3 job (which holds
#   /var/tmp/pim_gpu.lock for its whole run) counts as one live job.
# - If not fitting: retry every 2 min; heartbeat log every 10 min; warning after 60 min.
# - Logs to policy_improve/gpu_gate.log on NFS. Stop any server your command started before it exits,
#   unless it is the agreed shared server.
set -euo pipefail

if [[ $# -lt 3 ]]; then sed -n '2,20p' "$0"; exit 2; fi
need_gb=$1; label=$2; shift 2
[[ "${1:-}" == "--" ]] && shift

START_LOCK=/var/tmp/pim_gpu_v4.lock
OLD_LOCK=/var/tmp/pim_gpu.lock
JOBS_DIR=/var/tmp/pim_gpu_jobs
MAX_JOBS=${PIM_MAX_JOBS:-3}
HEADROOM=4
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/gpu_gate.log
PATTERN='isaac|kit/|serve_batched_policy|serve_policy|eval_matched|run_reset_policy_verifier|run_openpi_sim|record_runner|runner_snapshot|probe_drive|groot'
RETRY_S=120
WARN_AFTER_S=3600
mkdir -p "$JOBS_DIR"

log() { echo "$(date -Is) [$label] $*" | tee -a "$LOG" >&2; }

recent_gpu_proc() {
  ps -eo etimes=,args= | grep -E "$PATTERN" | grep -v -E 'grep|gpu_gate' \
    | awk '$1 < 300 { found = 1 } END { exit !found }'
}

free_gb() {
  local used total
  read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits \
    | head -1 | tr -d ',')
  echo $(( (total - used) / 1024 ))
}

live_jobs() {
  local n=0 f pid
  for f in "$JOBS_DIR"/*; do
    [[ -e "$f" ]] || continue
    pid=${f##*/}; pid=${pid%%.*}
    if kill -0 "$pid" 2>/dev/null; then n=$((n + 1)); else rm -f "$f"; fi
  done
  # a v1-v3 job holds the old lock for its whole run
  if [[ -e "$OLD_LOCK" ]] && ! flock -n "$OLD_LOCK" true 2>/dev/null; then n=$((n + 1)); fi
  echo "$n"
}

fits() {  # sets f, n, recent
  f=$(free_gb); n=$(live_jobs); recent=$(recent_gpu_proc && echo yes || echo no)
  (( f >= need_gb + HEADROOM )) && (( n < MAX_JOBS )) && [[ "$recent" == no ]]
}

log "queued v4 (need ${need_gb} GB + ${HEADROOM} headroom, max ${MAX_JOBS} pim jobs): $*"
t0=$(date +%s); warned=0; last_msg=""; last_log=0
while true; do
  exec 9>>"$START_LOCK"
  flock 9
  if fits; then
    sleep 30
    if fits; then
      touch "$JOBS_DIR/$$.$label"
      flock -u 9; exec 9>&-
      break
    fi
  fi
  flock -u 9; exec 9>&-
  msg="not fitting: free ${f} GB (need $((need_gb + HEADROOM))), live pim jobs ${n}/${MAX_JOBS}, GPU process started <5 min ago: ${recent}"
  now=$(date +%s)
  if [[ "$msg" != "$last_msg" ]] || (( now - last_log >= 600 )); then
    log "$msg; retrying every ${RETRY_S} s (waited $(( now - t0 )) s)"; last_log=$now
  fi
  last_msg=$msg
  if (( warned == 0 && $(date +%s) - t0 > WARN_AFTER_S )); then
    log "WARNING: waited > $((WARN_AFTER_S / 60)) min; consider a smaller need (fewer envs)"; warned=1
  fi
  sleep "$RETRY_S"
done
trap 'rm -f "$JOBS_DIR/$$.$label"' EXIT
log "start (free ${f} GB, live pim jobs before start ${n}, waited $(( $(date +%s) - t0 )) s)"
start=$(date +%s)
set +e
"$@"
rc=$?
set -e
log "end rc=${rc} after $(( $(date +%s) - start )) s"
exit "$rc"
