#!/usr/bin/env bash
# us05 side of a Lambda online-RL run: every 5 min rsync the run dir back to NFS (expert checkpoints: newest only), and
# keep the W&B mirror (grpo/wandb_mirror.py) running on the synced copy. Ends after the run's DONE marker is synced.
#   CL=pim-orl RUN=<run name> bash sync_back.sh
set -uo pipefail
: "${CL:?}" "${RUN:?}"
R=/home/ubuntu/pim/runs
LOCAL=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl
G=/home/david_chen/yamlab/src/mvp_dish/policy_improve/online_rl/grpo
mkdir -p "$LOCAL/$RUN/ckpt"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
MIRROR=""
while true; do
  rsync -a --timeout=300 --exclude 'ckpt/' --exclude '*.safetensors' "$CL:$R/$RUN/" "$LOCAL/$RUN/" 2>&1 | tail -2
  rsync -a --timeout=300 "$CL:$R/$RUN.console.log" "$LOCAL/$RUN/" 2>/dev/null
  latest=$(ssh -o ConnectTimeout=30 "$CL" "ls -t $R/$RUN/ckpt/*.safetensors 2>/dev/null | head -1")
  [[ -n "$latest" && ! -f "$LOCAL/$RUN/ckpt/$(basename "$latest")" ]] && rsync -a --timeout=600 "$CL:$latest" "$LOCAL/$RUN/ckpt/"
  if [[ -z "$MIRROR" ]] || ! kill -0 "$MIRROR" 2>/dev/null; then
    if [[ -f "$LOCAL/$RUN/config.json" ]] && ! grep -q '"kind": "done"' "$LOCAL/$RUN/metrics.jsonl" 2>/dev/null; then
      "$HOME/venvs/online_rl/bin/python" "$G/wandb_mirror.py" --run-dir "$LOCAL/$RUN" >> "$LOCAL/$RUN/wandb_mirror.log" 2>&1 &
      MIRROR=$!
    fi
  fi
  if ssh -o ConnectTimeout=30 "$CL" "test -f $R/$RUN.DONE" 2>/dev/null; then
    rsync -a --timeout=300 --exclude 'ckpt/' "$CL:$R/$RUN/" "$LOCAL/$RUN/"
    rsync -a --timeout=300 "$CL:$R/$RUN.console.log" "$LOCAL/$RUN/" 2>/dev/null
    echo "$(date '+%F %T') DONE synced"
    [[ -n "$MIRROR" ]] && wait "$MIRROR"
    break
  fi
  sleep 300
done
