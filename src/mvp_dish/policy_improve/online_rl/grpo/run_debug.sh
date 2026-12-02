#!/usr/bin/env bash
# Flow-GRPO debug run on us05 (1 Isaac env + pi0.5 PyTorch actor on the 5090). Run through the gate with a timeout:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 24 pim-online-rl-debug -- \
#     timeout 6h bash src/mvp_dish/policy_improve/online_rl/grpo/run_debug.sh [debug_run.py args]
# Python env: ~/venvs/online_rl (openpi deps + torch 2.7.1+cu128 for sm_120, transformers patched with openpi's
# transformers_replace). JAX stays on CPU so it never takes GPU memory. Elsewhere set OPENPI_DIR (the openpi workdir,
# e.g. $YAMLAB_ASSETS/mvp_dish/policy_improve/train/openpi_30c9b45_pim_lambda_v1) and OPENPI_PY.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXP=${OPENPI_DIR:-/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45}
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src:$HERE
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
cd "$HERE"
"${OPENPI_PY:-$HOME/venvs/online_rl/bin/python}" debug_run.py "$@" &
PY=$!
stop() { pkill -TERM -P "$PY" 2>/dev/null; kill -TERM "$PY" 2>/dev/null; sleep 5; pkill -KILL -P "$PY" 2>/dev/null; kill -KILL "$PY" 2>/dev/null; }
trap stop TERM INT
wait "$PY"
RC=$?
pkill -TERM -P "$PY" 2>/dev/null || true
exit $RC
