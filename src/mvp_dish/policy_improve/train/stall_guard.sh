#!/usr/bin/env bash
# Watch one dgx01 training process. Armed after the first "Progress on" line; if the train log then gets no new
# output for LIMIT seconds (default 600, e.g. a stalled checkpoint save), stop OUR process group only and write
# STALLED.txt next to the checkpoints. Exits when the training process ends.
#   stall_guard.sh <train pid> <train log> <out dir>
PID=$1; LOG=$2; OUT=$3; LIMIT=${LIMIT:-600}
armed=0
while kill -0 "$PID" 2>/dev/null; do
  [[ $armed == 0 ]] && grep -q "Progress on" "$LOG" 2>/dev/null && { armed=1; echo "armed $(date -Is)"; }
  if [[ $armed == 1 ]]; then
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if (( age > LIMIT )); then
      PG=$(ps -o pgid= -p "$PID" | tr -d ' ')
      users=$(ps -o user= -g "$PG" | sort -u | tr -d '\n ')
      if [[ "$users" == "$(whoami)" ]]; then kill -TERM -"$PG"; sleep 30; kill -KILL -"$PG" 2>/dev/null; fi
      { echo "STALLED: no train-log output for ${age}s; stopped our process group $PG (users: $users) at $(date -Is)"; tail -5 "$LOG"; } > "$OUT/STALLED.txt"
      echo "stalled, stopped $(date -Is)"; exit 1
    fi
  fi
  sleep 60
done
echo "train process ended $(date -Is)"
