#!/usr/bin/env bash
# us05 end-of-run teardown for a Lambda online-RL run (pim, 2026-11-20: down as soon as the final sync is on NFS,
# don't wait for the 120-min autostop). Waits for <run>.DONE (run_train.sh writes it only when torchrun exits 0),
# then syncs the whole run dir (all expert checkpoints included) + console log to NFS, checks every remote file is on
# NFS at the same size and that metrics.jsonl has its done row, and only then runs `sky down -y`.
# Never tears down a run that stopped without DONE (crash: the instance stays for inspection; autostop still applies).
#   CL=pim-orl RUN=<run> UP_AT="2026-11-20 04:16:34" bash finish.sh
# Last line: TORN_DOWN <time> cost=<usd> | NO_DONE <why> | VERIFY_FAILED <what> | DOWN_FAILED
set -uo pipefail
: "${CL:?}" "${RUN:?}" "${UP_AT:?}"
RATE=${RATE:-4.36}
SKY=~/.local/bin/sky
R=/home/ubuntu/pim/runs
LOCAL=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/$RUN
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/lambda_logs/finish_$RUN.log
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
rsh() { ssh -o ConnectTimeout=30 -o BatchMode=yes "$CL" "$@"; }
mkdir -p "$LOCAL/ckpt"

log "waiting for $RUN.DONE on $CL"
miss=0; last_ok=$(date +%s)
while true; do
  st=$(rsh "test -f $R/$RUN.DONE && echo done || { pgrep -fc '[t]rain_multi.py' || true; }" 2>/dev/null)
  now=$(date +%s)
  if [[ "$st" == done ]]; then break; fi
  if [[ -n "$st" ]]; then
    last_ok=$now
    if [[ "$st" == 0 ]]; then miss=$((miss + 1)); else miss=0; fi
    (( miss >= 3 )) && { log "NO_DONE trainer gone without DONE (instance left up)"; exit 1; }
  elif (( now - last_ok >= 1800 )); then
    log "NO_DONE no ssh for 30 min"; exit 1
  fi
  sleep 120
done
log "DONE seen; final sync"

for i in 1 2 3; do
  rsync -a --timeout=600 "$CL:$R/$RUN/" "$LOCAL/" && rsync -a --timeout=300 "$CL:$R/$RUN.console.log" "$LOCAL/" \
    && rsync -a --timeout=60 "$CL:$R/$RUN.DONE" "$LOCAL/" && break
  log "sync attempt $i failed"; sleep 60
done

rsh "cd $R/$RUN && find . -type f -printf '%P %s\n'; cd $R && find . -maxdepth 1 -type f -name '$RUN.*' -printf '../%P %s\n'" \
  > "$LOCAL/.remote_files.txt" 2>/dev/null || { log "VERIFY_FAILED cannot list remote files"; exit 1; }
n=0; bad=0
while read -r rel size; do
  n=$((n + 1))
  lf="$LOCAL/$rel"; [[ "$rel" == ../* ]] && lf="$LOCAL/${rel#../}"
  [[ -f "$lf" && $(stat -c %s "$lf") == "$size" ]] || { bad=$((bad + 1)); echo "missing/size: $rel" >> "$LOG"; }
done < "$LOCAL/.remote_files.txt"
grep -q '"kind": "done"' "$LOCAL/metrics.jsonl" 2>/dev/null || { log "VERIFY_FAILED no done row in metrics.jsonl"; exit 1; }
(( n > 0 && bad == 0 )) || { log "VERIFY_FAILED $bad of $n remote files not on NFS at the same size"; exit 1; }
ck=$(ls "$LOCAL"/ckpt/*.safetensors 2>/dev/null | wc -l)
log "verified $n files on NFS ($ck checkpoints); sky down -y $CL"

$SKY down -y "$CL" 2>&1 | grep -v -i "key\|token\|secret" | tail -3 | tee -a "$LOG"
if $SKY status "$CL" 2>&1 | grep -q "^$CL "; then log "DOWN_FAILED $CL still listed"; exit 1; fi
down=$(date '+%F %T')
h=$(python3 -c "import datetime as d,sys; f='%Y-%m-%d %H:%M:%S'; print(round((d.datetime.strptime(sys.argv[2],f)-d.datetime.strptime(sys.argv[1],f)).total_seconds()/3600,2))" "$UP_AT" "$down")
log "TORN_DOWN $down up_hours=$h cost=\$$(python3 -c "print(round($h*$RATE,2))") (rate \$$RATE/h, up $UP_AT)"
