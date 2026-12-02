#!/usr/bin/env bash
# us05 watcher for a Lambda online-RL run (one-shot: exits with one line saying why, so the caller re-arms it).
# Every 5 min: GPU memory/util per card, disk, RAM, trainer alive (over ssh) -> <run>/resources.log; and the synced
# metrics.jsonl (sync_back.sh) for new eval rows, the done row, failed runner processes, or no progress.
#   CL=pim-orl RUN=<run> bash watch.sh
# Exit lines: EVAL <update> | DONE | ALERT <what> | STALL <min> | DOWN <min>
set -uo pipefail
: "${CL:?}" "${RUN:?}"
LOCAL=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/$RUN
M=$LOCAL/metrics.jsonl
STATE=$LOCAL/.watch_state
GPU_ALERT_MIB=${GPU_ALERT_MIB:-46500}; DISK_ALERT=${DISK_ALERT:-85}; RAM_ALERT_GB=${RAM_ALERT_GB:-24}
STALL_MIN=${STALL_MIN:-50}; DOWN_MIN=${DOWN_MIN:-20}
mkdir -p "$LOCAL"
evals0=$(cat "$STATE" 2>/dev/null || echo 0)
last_ok=$(date +%s)
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
while true; do
  snap=$(ssh -o ConnectTimeout=30 -o BatchMode=yes "$CL" '
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr "\n" ";"
    echo -n " disk="; df -P /home | awk "NR==2 {print \$5}" | tr -d "%\n"
    echo -n " ram_avail_gb="; free -g | awk "NR==2 {print \$7}" | tr -d "\n"
    echo -n " trainer="; pgrep -fc "train_multi.py" | tr -d "\n"
    echo -n " isaac="; pgrep -fc "run_reset_policy_verifier.py" | tr -d "\n"
    echo -n " done="; ls /home/ubuntu/pim/runs/'"$RUN"'.DONE > /dev/null 2>&1 && echo -n 1 || echo -n 0' 2>/dev/null)
  now=$(date +%s)
  if [[ -n "$snap" ]]; then
    last_ok=$now
    echo "$(date '+%F %T') $snap" >> "$LOCAL/resources.log"
    maxmem=$(echo "$snap" | tr ';' '\n' | awk -F', ' 'NF>=2 {if ($2>m) m=$2} END {print m+0}')
    disk=$(echo "$snap" | sed -n 's/.*disk=\([0-9]*\).*/\1/p'); ram=$(echo "$snap" | sed -n 's/.*ram_avail_gb=\([0-9]*\).*/\1/p')
    trainer=$(echo "$snap" | sed -n 's/.*trainer=\([0-9]*\).*/\1/p'); done_=$(echo "$snap" | sed -n 's/.*done=\([0-9]\).*/\1/p')
    (( maxmem >= GPU_ALERT_MIB )) && { echo "ALERT gpu memory ${maxmem} MiB >= ${GPU_ALERT_MIB}"; exit 0; }
    (( ${disk:-0} >= DISK_ALERT )) && { echo "ALERT disk ${disk}%"; exit 0; }
    (( ${ram:-999} < RAM_ALERT_GB )) && { echo "ALERT ram available ${ram} GB"; exit 0; }
    if [[ "${done_:-0}" == 1 ]]; then echo "DONE"; exit 0; fi
    if [[ "${trainer:-0}" == 0 ]]; then echo "ALERT trainer not running (no DONE marker)"; exit 0; fi
  elif (( (now - last_ok) / 60 >= DOWN_MIN )); then
    echo "DOWN $(( (now - last_ok) / 60 )) min without ssh"; exit 0
  fi
  if [[ -f "$M" ]]; then
    evals=$(grep -c '"kind": "eval"' "$M")
    if (( evals > evals0 )); then
      echo "$evals" > "$STATE"
      echo "EVAL $(grep '"kind": "eval"' "$M" | tail -1 | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["update"])')"
      exit 0
    fi
    read -r fu fails < <(grep '"kind": "update"' "$M" | tail -1 | python3 -c 'import json,sys; t=sys.stdin.read().strip(); r=json.loads(t) if t else {}; print(r.get("update", -1), r.get("rollout/failed_processes", 0))')
    if (( ${fails:-0} > 0 )) && [[ "$fu" != "$(cat "$STATE.fail" 2>/dev/null)" ]]; then
      echo "$fu" > "$STATE.fail"; echo "ALERT failed runner processes in update $fu: $fails"; exit 0
    fi
    age=$(( (now - $(stat -c %Y "$M")) / 60 ))
    (( age >= STALL_MIN )) && { echo "STALL ${age} min without new metrics"; exit 0; }
  fi
  sleep 300
done
