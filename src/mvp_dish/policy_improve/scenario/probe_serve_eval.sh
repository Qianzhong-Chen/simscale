#!/usr/bin/env bash
# pim-scenario reproduction/yield probe: serve the pi05 10k checkpoint (durable openpi export, port 8121), run the
# matched eval on the NEW baseline instrument (probe_drive.py: probe runner snapshot, gripper v2, 1/240 s; repeats 1,
# 15 envs per batch) on each given scene set, stop the server.
# Run through the GPU gate:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 14 pim-scenario-probe -- \
#     src/mvp_dish/policy_improve/scenario/probe_serve_eval.sh <run_tag> <scene_set_dir> [<scene_set_dir> ...]
# Output: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/probe/<run_tag>/<set_name>/
set -uo pipefail

TAG=${1:?run tag}; shift
PORT=8121
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
CKPT=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/probe/$TAG
mkdir -p "$OUT"
stamp() { echo "$(date -Is) $*" | tee -a "$OUT/timing.log"; }

cd "$REPO"
stamp "server start"
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
  ~/openpi/.venv/bin/python src/mvp_dish/policy/vla/scripts/serve_batched_policy.py --port=$PORT \
  policy:checkpoint --policy.config=pi05_yam_delivery_variable_dish_full --policy.dir=$CKPT \
  > "$OUT/server.log" 2>&1 &
SERVER=$!
cleanup() { kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; stamp "server stopped"; }
trap cleanup EXIT INT TERM

for _ in $(seq 1 120); do
  kill -0 "$SERVER" 2>/dev/null || { stamp "server died"; exit 3; }
  grep -q "Serving batched policy on" "$OUT/server.log" && break
  sleep 5
done
grep -q "Serving batched policy on" "$OUT/server.log" || { stamp "server not ready"; exit 4; }
sleep 10; stamp "server ready"

rc=0
for SET in "$@"; do
  name=$(basename "$SET")
  stamp "eval start $name"
  ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/scenario/probe_drive.py \
    --run-dir "$OUT/$name" --scenes-dir "$SET" --repeats 1 --max-envs 15 --port $PORT \
    > "$OUT/$name.driver.log" 2>&1 || rc=$?
  n_sum=$(ls "$OUT/$name"/*/summary_result.json 2>/dev/null | wc -l)
  n_plan=$(python3 -c "import json;print(len(json.load(open('$OUT/$name/plan.json'))['batches']))" 2>/dev/null)
  stamp "eval end $name rc=$rc batches_done=$n_sum/$n_plan"
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader >> "$OUT/timing.log"
exit $rc
