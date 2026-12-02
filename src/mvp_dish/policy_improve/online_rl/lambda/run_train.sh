#!/usr/bin/env bash
# Runs ON the Lambda instance as the sky job (task.yaml MODE=train): torchrun, one rank per GPU, train_multi.py.
#   sky exec -d pim-orl task.yaml --env MODE=train --env RUN_NAME=<name> --env TRAIN_ARGS="..."
set -euo pipefail
: "${RUN_NAME:?}"
R=/home/ubuntu/pim
G=$R/yamlab/src/mvp_dish/policy_improve/online_rl/grpo
export PIM_YAMLAB=$R/yamlab PIM_ISAAC_PY=$R/envs/yam_lab/bin/python PIM_OUT_ROOT=$R/runs PIM_CKPT=$R/ckpt_10000 \
  PIM_STATION=$R/station
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export PYTHONPATH=$R/openpi/src:$R/openpi/packages/openpi-client/src:$G
mkdir -p $R/runs
cd $G
NG=$(nvidia-smi -L | wc -l)
echo "$(date '+%F %T') torchrun $NG ranks: $RUN_NAME ${TRAIN_ARGS:-}"
# shellcheck disable=SC2086
$R/openpi/.venv/bin/torchrun --standalone --nproc_per_node "$NG" train_multi.py --run-name "$RUN_NAME" ${TRAIN_ARGS:-} \
  2>&1 | tee -a "$R/runs/$RUN_NAME.console.log"
touch "$R/runs/$RUN_NAME.DONE"
