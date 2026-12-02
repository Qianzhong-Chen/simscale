#!/usr/bin/env bash
# pim-scenario smoke test (planning phase).
# Serves the pi05 10k dish checkpoint from the durable openpi 30c9b45 export on port 8121, runs
# eval_matched.py --smoke (1 env per scene, 3 s per object) on the given matched scenes, then stops the
# server. Run it through the GPU gate:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 15 pim-scenario-smoke -- \
#     src/mvp_dish/policy_improve/scenario/smoke_serve_eval.sh <run_name> <episode ids...>
# Outputs: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/smoke/<run_name>/
set -uo pipefail

RUN=${1:?run name}; shift
EPISODES=("$@")
PORT=8121
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
CKPT=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
SCENES=${SCENES:-/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins}
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/smoke/$RUN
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
trap cleanup EXIT

ready=0
for _ in $(seq 1 120); do
  if ! kill -0 "$SERVER" 2>/dev/null; then stamp "server died"; exit 3; fi
  if grep -q "Serving batched policy on" "$OUT/server.log"; then ready=1; break; fi
  sleep 5
done
[[ $ready == 1 ]] || { stamp "server not ready after 600 s"; exit 4; }
sleep 10; stamp "server ready"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv >> "$OUT/timing.log"

cd "$REPO/src/mvp_dish/real2sim/us_mix_dish_real"
stamp "eval start"
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/yam_lab/bin/python eval_matched.py --run-name "$OUT/eval" --smoke \
  --episodes "${EPISODES[@]}" --port $PORT --scenes-dir "$SCENES" > "$OUT/eval_driver.log" 2>&1
rc=$?
stamp "eval end rc=$rc"
nvidia-smi --query-gpu=memory.used --format=csv,noheader >> "$OUT/timing.log"
exit $rc
