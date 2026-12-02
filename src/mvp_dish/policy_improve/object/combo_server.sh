#!/usr/bin/env bash
# The one pi05 10k batched policy server of a combo RS collection (pim-object, 2026-11-18): serve_batched_policy.py
# (each runner request carries all of its envs and is answered in one batched model call) from the openpi 30c9b45
# export, XLA no-preallocation. Listens on 0.0.0.0:<port>; clients on other hosts reach it through an ssh tunnel.
#   gpu_gate.sh 8 pim-object-combo-server -- timeout 16h bash combo_server.sh <port>
# Log + pid: <set output>/plan/server_<host>_<port>.{log,pid}. Stop: kill the pid in the .pid file.
set -uo pipefail
PORT=${1:?port (8130-8199)}
SET=${COMBO_SET:-rs_combo_v1}
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
CKPT=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
D=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/$SET/plan
H=$(hostname -s)
for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY socks_proxy SOCKS_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY; do unset "$v"; done
mkdir -p "$D"
echo $$ > "$D/server_${H}_$PORT.pid"
echo "$(date -Is) start host=$H port=$PORT ckpt=$CKPT export=$EXP commit=$(git -C "$REPO" rev-parse HEAD)" >> "$D/server_events.log"
cd "$REPO"
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
  exec ~/openpi/.venv/bin/python src/mvp_dish/policy/vla/scripts/serve_batched_policy.py --port="$PORT" \
  policy:checkpoint --policy.config=pi05_yam_delivery_variable_dish_full --policy.dir="$CKPT" \
  >> "$D/server_${H}_$PORT.log" 2>&1
