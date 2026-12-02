#!/usr/bin/env bash
# Isaac rendered env-steps/s at 30 envs, dense vs sparse rendering, with a CPU stand-in policy (no GPU policy).
# Run through the gate (Isaac 30 envs ~11.5 GB):
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 12 pim-online-rl-isaac -- \
#     bash src/mvp_dish/policy_improve/online_rl/smoke/run_isaac_throughput.sh [sim_seconds] [chunk_steps]
set -euo pipefail
SIM_S=${1:-10}
CHUNK=${2:-10}
ROOT=/home/david_chen/yamlab
HERE=$ROOT/src/mvp_dish/policy_improve/online_rl/smoke
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
OUT=${OUT:-/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/smoke/isaac_throughput_$(date +%Y%m%d_%H%M%S)}
MODES=${MODES:-"sparse dense"}
PORT=8124
ISAAC_PY=$HOME/miniforge3/envs/yam_lab/bin/python
SERVER_PID=""
cleanup() { if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi; }
trap cleanup EXIT

mkdir -p "$OUT"
[[ -f "$OUT/scenes.json" ]] || "$ISAAC_PY" "$HERE/prep_isaac_scenes.py" "$OUT"
for MODE in $MODES; do
  PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src "$HOME/openpi/.venv/bin/python" \
    "$HERE/fake_policy_server.py" --port $PORT --chunk-steps "$CHUNK" --dump-dir "$OUT/$MODE/obs" \
    > "$OUT/server_$MODE.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 60); do (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep 1; done
  echo "$(date -Is) start $MODE chunk=$CHUNK sim=${SIM_S}s"
  t0=$(date +%s)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$OUT/gpu_mem_$MODE.log" &
  MEM_PID=$!
  (cd "$ROOT" && OMNI_KIT_ACCEPT_EULA=YES "$ISAAC_PY" src/mvp_dish/policy/vla/scripts/run_reset_policy_verifier.py \
      --num-envs 30 --scenes-file "$OUT/scenes.json" --camera-config "$OUT/camera_config.json" \
      --initial-joints "$OUT/initial_joints.json" --no-adaptive-time-limit --time-limit "$SIM_S" \
      --chunk-steps "$CHUNK" --render-mode "$MODE" --settle-drift-action warn --port $PORT \
      --output-dir "$OUT/$MODE" > "$OUT/runner_$MODE.log" 2>&1) || echo "runner $MODE exit $?"
  kill "$MEM_PID" 2>/dev/null || true
  echo "$(date -Is) end $MODE process_wall=$(( $(date +%s) - t0 ))s" | tee -a "$OUT/process_wall.txt"
  cleanup; SERVER_PID=""
  nvidia-smi --query-gpu=memory.used --format=csv,noheader >> "$OUT/process_wall.txt"
done
echo "$OUT"
