#!/usr/bin/env bash
# One worker of the combo RS collection (pim-object, 2026-11-18). Workers on different hosts share ONE unit queue on
# NFS (<plan>/queue, claimed by an atomic rename) so no scene runs twice, and stop claiming once the scan-gated kept
# time of finished units plus an estimate for running units reaches the target.
#
#   bash combo_worker.sh whimsy          # Isaac client on whimsy, the policy server on whimsy localhost:COMBO_PORT
#   bash combo_worker.sh us05            # Isaac client on the us05 5090 via an ssh tunnel to whimsy's server
#   bash combo_worker.sh dgx02 <a|b>     # one dgx02 GPU slot, driven over ssh (object/dgx02/collect_dgx02.sh)
#
# Env: COMBO_COMMIT (required: every unit runs from a clean checkout at this commit), COMBO_SET (rs_combo_v1),
# COMBO_TARGET_S (6840 = 1.9 h), COMBO_UNIT_EST_S (800 expected kept sim-s per unit), COMBO_PORT (8131),
# COMBO_MAX_ENVS (14), COMBO_GATE_GB (10: the gpu_gate memory request of one client unit), COMBO_WT (checkout to run
# from; default ~/yamlab_mvp on whimsy, /home/david_chen/yamlab_runs/combo_<commit8> on us05).
# Clients: each unit is its own gpu_gate job with a 4 h timeout, then scan_gate over the host's record dir
# (<set output>/<host>) and a tally into <plan>/done/. us05 never jumps a queued alphanist job, measures the
# alphanist run's total_transitions_per_second before its first unit and stops claiming when it falls below 90 %;
# with COMBO_US05_EXCLUSIVE=1 it waits while any alphanist job runs or is queued.
# State: <plan>/{queue,claimed,done,failed}/, log <plan>/worker_<name>.log.
set -uo pipefail
MODE=${1:?whimsy|us05|dgx02}; SLOT=${2:-}
SET=${COMBO_SET:-rs_combo_v1}
TARGET_S=${COMBO_TARGET_S:-6840}
UNIT_EST_S=${COMBO_UNIT_EST_S:-800}
PORT=${COMBO_PORT:-8131}
MAX_ENVS=${COMBO_MAX_ENVS:-14}
GATE_GB=${COMBO_GATE_GB:-10}
COMMIT=${COMBO_COMMIT:?set COMBO_COMMIT}
HERE=$(dirname "$(readlink -f "$0")")
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/$SET
PLAN=$OUT/plan
SC=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/object/scenes/$SET
ALPHANIST_METRICS=${COMBO_ALPHANIST_METRICS:-}
WORKER=$MODE${SLOT:+_$SLOT}
LOG=$PLAN/worker_$WORKER.log
PY=~/miniforge3/envs/yam_lab/bin/python
mkdir -p "$PLAN"/{claimed,done,failed}
log() { echo "$(date -Is) [$WORKER] $*" >> "$LOG"; }
for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY socks_proxy SOCKS_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY; do unset "$v"; done

done_s() { python3 -c "import json,glob,sys; print(int(sum(json.load(open(f))['kept_s'] for f in glob.glob(sys.argv[1]+'/done/*.json'))))" "$PLAN"; }
running_n() { for f in "$PLAN"/claimed/*.txt; do [[ -e "$f" ]] || continue; b=$(basename "$f" .txt); [[ -e "$PLAN/done/$b.json" || -e "$PLAN/failed/$b.txt" ]] || echo x; done | wc -l; }
claim() {  # prints the claimed unit; returns 1 when the target is (about to be) reached or the queue is empty
  local d r u
  exec 8>>"$PLAN/claim.lock"; flock 8
  while true; do
    d=$(done_s); r=$(running_n)
    if (( d + r * UNIT_EST_S >= TARGET_S )); then flock -u 8; log "stop: done ${d}s + ${r} running x ${UNIT_EST_S}s >= ${TARGET_S}s"; return 1; fi
    u=$(ls "$PLAN"/queue/unit_*.txt 2>/dev/null | head -1)
    [[ -n "$u" ]] || { flock -u 8; log "stop: queue empty (done ${d}s)"; return 1; }
    # the rename is atomic on the NFS server: if another host's worker took the unit first, mv fails; try the next
    mv "$u" "$PLAN/claimed/${WORKER}__$(basename "$u")" 2>/dev/null && break
  done
  flock -u 8
  basename "$u" .txt
}
unclaim() { mv "$PLAN/claimed/${WORKER}__$1.txt" "$PLAN/queue/$1.txt"; }
finish() {  # unit, tally json
  python3 -c "import json,sys; d=json.loads(sys.argv[1]); d.update(worker=sys.argv[2], unit=sys.argv[3], commit=sys.argv[4]); open(sys.argv[5],'x').write(json.dumps(d)+'\n')" \
    "$2" "$WORKER" "$1" "$COMMIT" "$PLAN/done/${WORKER}__$1.json" && log "done $1: $2"
}
fail() { cp "$PLAN/claimed/${WORKER}__$1.txt" "$PLAN/failed/${WORKER}__$1.txt"; log "FAILED $1: $2"; }

alphanist_queued() {  # an alphanist gpu_gate that is still waiting (no registered job file for its pid)
  local pid
  for pid in $(pgrep -f "^bash [^ ]*gpu_gate.sh [0-9]+ pim-alphanist"); do
    ls /var/tmp/pim_gpu_jobs/"$pid".* >/dev/null 2>&1 || return 0
  done
  return 1
}
alphanist_busy() {  # an alphanist gpu_gate job registered (running) or queued
  local f pid
  for f in /var/tmp/pim_gpu_jobs/*alphanist*; do [[ -e "$f" ]] || continue; pid=${f##*/}; pid=${pid%%.*}; kill -0 "$pid" 2>/dev/null && return 0; done
  alphanist_queued
}
alphanist_rate() {  # median total_transitions_per_second over the last N metric lines
  python3 -c "import json,statistics,sys; v=[json.loads(l)['total_transitions_per_second'] for l in open(sys.argv[1]).readlines()[-int(sys.argv[2]):]]; print(int(statistics.median(v)))" "$ALPHANIST_METRICS" "$1"
}

run_client() {  # host-specific setup done; runs units until stop
  local wt=$1 rec=$OUT/$MODE gate u ids rc sg t base now
  [[ "$(git -C "$wt" rev-parse HEAD)" == "$(git -C "$wt" rev-parse "$COMMIT")" ]] || { log "$wt not at $COMMIT"; exit 2; }
  [[ -z "$(git -C "$wt" status --porcelain -uno)" ]] || { log "$wt has tracked changes"; exit 2; }
  gate=$wt/src/mvp_dish/policy_improve/common/gpu_gate.sh
  # IsaacLab logs to $TMPDIR/isaaclab/logs (tempfile.gettempdir()); on a shared host that folder may belong to
  # another user (whimsy: zwh), so use a private TMPDIR then
  if [[ -e /tmp/isaaclab && ! -w /tmp/isaaclab/logs ]]; then
    export TMPDIR=/tmp/${USER}_combo_tmp; mkdir -p "$TMPDIR"; log "/tmp/isaaclab/logs not writable: TMPDIR=$TMPDIR"
  fi
  if [[ $MODE == us05 && -n "$ALPHANIST_METRICS" ]]; then base=$(alphanist_rate 100); log "alphanist baseline ${base} transitions/s"; fi
  while true; do
    if [[ $MODE == us05 ]]; then
      # COMBO_US05_EXCLUSIVE=1: run only while no alphanist job runs or waits (a concurrent client slowed the
      # alphanist run to ~69 % on 2026-11-18); otherwise only never jump a queued alphanist job
      while alphanist_queued || { [[ -n "${COMBO_US05_EXCLUSIVE:-}" ]] && alphanist_busy; }; do
        log "waiting: an alphanist job is $([[ -n "${COMBO_US05_EXCLUSIVE:-}" ]] && echo "running or queued" || echo queued) at gpu_gate"; sleep 300
      done
      if [[ -n "${base:-}" ]] && [[ -n "$(ls "$PLAN"/done/us05__*.json 2>/dev/null)" ]]; then
        now=$(alphanist_rate 20)
        if (( now * 10 < base * 9 )); then log "stop: alphanist at ${now}/s < 90% of ${base}/s"; break; fi
        log "alphanist at ${now}/s (baseline ${base}/s)"
      fi
    fi
    timeout 10 bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null || { log "no policy server on 127.0.0.1:$PORT; stopping"; exit 3; }
    u=$(claim) || break
    ids=$(tr '\n' ' ' < "$PLAN/claimed/${WORKER}__$u.txt"); t=$(date +%s)
    log "start $u ($(wc -w <<<"$ids") scenes, max envs $MAX_ENVS, gate ${GATE_GB} GB, port $PORT)"
    # shellcheck disable=SC2086
    (cd "$wt" && "$gate" "$GATE_GB" "pim-object-combo-$MODE" -- timeout 14400 "$PY" \
      src/mvp_dish/policy_improve/common/recorder/record_drive.py --record-dir "$rec" --scenes-dir "$SC" \
      --episodes $ids --repeats 1 --max-envs "$MAX_ENVS" --port "$PORT" --source RS --write all --export --run-name "$u") \
      > "$PLAN/${WORKER}__$u.driver.log" 2>&1
    rc=$?
    "$PY" "$wt/src/mvp_dish/policy_improve/common/scan_gate.py" "$rec" --report "$rec/runs/$u/scan_gate.json" \
      > "$PLAN/${WORKER}__$u.scan.log" 2>&1
    sg=$?
    log "$u driver rc=$rc scan_gate exit $sg after $(( $(date +%s) - t )) s"
    if [[ $rc != 0 ]]; then fail "$u" "driver rc=$rc (see ${WORKER}__$u.driver.log)"; exit 4; fi
    finish "$u" "$(python3 "$wt/src/mvp_dish/policy_improve/object/combo_units.py" tally "$rec" --run "$u" --scan "$rec/runs/$u/scan_gate.json")"
  done
}

run_us05() {  # tunnel 127.0.0.1:PORT -> whimsy:PORT for the whole run
  local wt=${COMBO_WT:-/home/david_chen/yamlab_runs/combo_${COMMIT:0:8}} tun
  [[ -d "$wt" ]] || git -C "$HERE" worktree add --detach "$wt" "$COMMIT" >> "$LOG" 2>&1 || { log "worktree add failed"; exit 2; }
  ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "127.0.0.1:$PORT:127.0.0.1:$PORT" whimsy &
  tun=$!
  trap 'kill $tun 2>/dev/null' EXIT
  sleep 5
  kill -0 "$tun" 2>/dev/null || { log "ssh tunnel to whimsy:$PORT failed"; exit 3; }
  log "tunnel 127.0.0.1:$PORT -> whimsy:$PORT (ssh pid $tun)"
  run_client "$wt"
}

run_dgx02() {
  local host=xdof-dgx02 drepo=/data/david_chen/yamlab
  local droot=${PIM_DGX_OUTROOT:?set PIM_DGX_OUTROOT (dgx02 output root)}
  local drec=$droot/mvp_dish/policy_improve/object/$SET/gpu_$SLOT dplan=$droot/mvp_dish/policy_improve/object/$SET/plan
  local u rlog res code polls
  rsh() { timeout 120 ssh -o ConnectTimeout=60 -o BatchMode=yes "$host" "$@"; }
  [[ "$(rsh "git -C $drepo rev-parse HEAD")" == "$(git -C "$HERE" rev-parse "$COMMIT")" ]] || { log "dgx02 checkout not at $COMMIT"; exit 2; }
  while true; do
    u=$(claim) || break
    rlog=$dplan/${WORKER}__$u.log
    rsh "mkdir -p $dplan && cat > $dplan/$u.txt" < "$PLAN/claimed/${WORKER}__$u.txt" || { unclaim "$u"; log "ssh failed; retry in 30 min"; sleep 1800; continue; }
    rsh "setsid nohup bash -c 'PIM_DGX_OUTROOT=$droot bash $drepo/src/mvp_dish/policy_improve/object/dgx02/collect_dgx02.sh $SET gpu_$SLOT $u $dplan/$u.txt; echo EXIT \$?' > $rlog 2>&1 < /dev/null &" \
      || { unclaim "$u"; log "launch failed; retry in 30 min"; sleep 1800; continue; }
    log "launched $u on dgx02 (log $rlog)"
    code=""; polls=0
    while [[ -z "$code" ]]; do
      sleep 300; polls=$((polls + 1))
      res=$(rsh "grep -m1 '^EXIT ' $rlog" 2>/dev/null) && code=${res#EXIT }
      (( polls > 120 )) && { code=timeout_poll; break; }  # 10 h without an EXIT line (collect has an 8 h timeout)
    done
    log "$u exit $code"
    case $code in
      7) unclaim "$u"; log "no free dgx02 GPU (or cap); unit returned; retry in 30 min"; sleep 1800; continue ;;
      20|21|22) res=$(rsh "python3 $drepo/src/mvp_dish/policy_improve/object/combo_units.py tally $drec --run $u --scan $drec/runs/${u}_dgx02/scan_gate.json") \
               && finish "$u" "$res" || { fail "$u" "tally failed after exit $code"; exit 4; } ;;
      *) fail "$u" "collect exit $code (see $rlog on dgx02)"; exit 4 ;;
    esac
  done
}

log "start (set $SET, target ${TARGET_S}s, commit $COMMIT, host $(hostname -s))"
case $MODE in
  whimsy) run_client "${COMBO_WT:-$HOME/yamlab_mvp}" ;;
  us05) run_us05 ;;
  dgx02) [[ $SLOT == a || $SLOT == b ]] || { echo "slot a|b"; exit 2; }; run_dgx02 ;;
  *) echo "mode whimsy|us05|dgx02"; exit 2 ;;
esac
log "exit (done $(done_s)s)"
