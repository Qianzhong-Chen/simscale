#!/usr/bin/env bash
# pi05 chunk-inference timing on the local GPU. Run through the gate (~7 GB params + activations):
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 10 pim-online-rl-infer -- \
#     bash src/mvp_dish/policy_improve/online_rl/smoke/run_infer_timing.sh
set -euo pipefail
HERE=/home/david_chen/yamlab/src/mvp_dish/policy_improve/online_rl/smoke
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/smoke/infer_timing_$(date +%Y%m%d_%H%M%S).json
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "${OUT%.json}_gpu_mem.log" &
MEM_PID=$!
trap 'kill $MEM_PID 2>/dev/null || true' EXIT
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src "$HOME/openpi/.venv/bin/python" \
  "$HERE/time_pi05_inference.py" --out "$OUT" "$@"
echo "$OUT"
