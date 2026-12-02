#!/usr/bin/env bash
# Launch one FT run (plan_v4 steps 4/5/5b) on dgx01: 2 x H100, FSDP 2, batch 32, 2k steps, W&B online (the user's
# existing dgx01 login), no proxy. openpi dev/davidchen/pi05 @ b913606.
#   RUN=ft1_real_rs GPUS=a,b bash launch_dgx01_ft.sh
#   RUN=ft2_real_expert PIM_INIT_PARAMS=<FT1 ckpt>/1999/params GPUS=a,b bash launch_dgx01_ft.sh
set -euo pipefail
: "${RUN:?}" "${GPUS:?}"
ROOT=${ROOT:-/nfs_data/david_chen/policy_improve_20261119}
CONFIG=pi05_yam_dish_$RUN
EXP=pim_${RUN}_dgx01_20261119
OUT=/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261119/$RUN
BASE=/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000
INIT=${PIM_INIT_PARAMS:-$BASE/params}
[[ "$RUN" == ft1_real_rs || -n "${PIM_INIT_PARAMS:-}" ]] || { echo "$RUN needs PIM_INIT_PARAMS (FT1 final params)"; exit 1; }
[[ -f "$INIT/_METADATA" ]] || { echo "init params not found: $INIT"; exit 1; }
cd /mnt/data/david_chen/openpi
[[ "$(git rev-parse --abbrev-ref HEAD)" == dev/davidchen/pi05 ]] || { echo "wrong branch"; exit 1; }
[[ "$(git rev-parse HEAD)" == b913606a86c4645c7a8a5c1853bcb9a9c3b9dab9 ]] || { echo "unexpected openpi commit $(git rev-parse --short HEAD)"; exit 1; }
[[ -z "$(git status --porcelain -- src scripts)" ]] || { echo "uncommitted changes"; exit 1; }
source /mnt/data/david_chen/openpi-env.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY socks_proxy SOCKS_PROXY
export HF_LEROBOT_HOME=$ROOT/lerobot_v2/ft PIM_BASE_CKPT=$BASE PIM_INIT_PARAMS=$INIT PIM_CKPT_BASE=$OUT PIM_ASSETS_BASE=$OUT/assets
export OPENPI_DATA_HOME=/mnt/data/david_chen/cache/openpi CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 WANDB_MODE=online
for g in ${GPUS//,/ }; do
  n=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  echo "GPU $g: $n processes, ${used} MiB used"
  [[ "$n" == 0 && "$used" -lt 1024 ]] || { echo "GPU $g is not idle; not launching"; exit 1; }
done
[[ "$(sha256sum < $BASE/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json | cut -c1-64)" == a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226 ]] || { echo "norm stats changed"; exit 1; }
for c in verify dl_check; do grep -q '"pass": true' $ROOT/checks/v2/ft/${c}_${RUN}.json || { echo "$c failed/missing for $RUN"; exit 1; }; done
free_gb=$(df -BG --output=avail /nfs_exp | tail -1 | tr -dc 0-9); echo "/nfs_exp free: ${free_gb} GB"; (( free_gb >= 200 )) || { echo "not enough space"; exit 1; }
[[ ! -e $OUT/$CONFIG/$EXP ]] || { echo "$OUT/$CONFIG/$EXP exists; not reusing"; exit 1; }
mkdir -p $OUT
cat > $OUT/launch_$EXP.json <<J
{"run": "$RUN", "host": "$(hostname)", "gpus": "$GPUS", "launched": "$(date -Is)", "config": "$CONFIG", "exp_name": "$EXP",
 "openpi": "dev/davidchen/pi05 @ $(git rev-parse HEAD)", "init_params": "$INIT", "dataset": "$HF_LEROBOT_HOME/pim_20261119/$RUN",
 "checkpoint_dir": "$OUT/$CONFIG/$EXP", "log": "$OUT/train_$EXP.log", "wandb": "online (user's dgx01 login)"}
J
setsid nohup python scripts/train.py "$CONFIG" --exp-name="$EXP" > "$OUT/train_$EXP.log" 2>&1 < /dev/null &
PID=$!
setsid nohup bash $ROOT/tools_v2/stall_guard.sh $PID "$OUT/train_$EXP.log" "$OUT" > "$OUT/stall_guard.log" 2>&1 < /dev/null &
echo "launched pid $PID; log $OUT/train_$EXP.log"
