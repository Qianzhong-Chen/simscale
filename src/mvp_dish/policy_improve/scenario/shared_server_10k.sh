#!/usr/bin/env bash
# The shared pi05 10k policy server for pim collections on the workstation 5090 (port 8121, owner pim-scenario).
# Long-lived; clients (pim-scenario and pim-object Isaac jobs) connect to ws://127.0.0.1:8121. It serves requests
# one at a time (openpi WebsocketPolicyServer runs infer synchronously per connection), so two clients interleave.
# Start through the gate as its own job:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 8 pim-shared-server-10k -- \
#     src/mvp_dish/policy_improve/scenario/shared_server_10k.sh
# Stop: kill the PID recorded in $LOGDIR/server.pid (only pim-scenario stops it, after both collections end).
set -uo pipefail
PORT=8121
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
CKPT=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
LOGDIR=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/shared_server
mkdir -p "$LOGDIR"
cd "$REPO"
echo "$(date -Is) start port=$PORT ckpt=$CKPT export=$EXP host=$(hostname)" >> "$LOGDIR/server_events.log"
echo $$ > "$LOGDIR/server.pid"
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
  exec ~/openpi/.venv/bin/python src/mvp_dish/policy/vla/scripts/serve_batched_policy.py --port=$PORT \
  policy:checkpoint --policy.config=pi05_yam_delivery_variable_dish_full --policy.dir=$CKPT \
  >> "$LOGDIR/server.log" 2>&1
