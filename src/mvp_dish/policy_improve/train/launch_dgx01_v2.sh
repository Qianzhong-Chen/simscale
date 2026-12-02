#!/usr/bin/env bash
# Launch one v2 run on dgx01 (2 x H100, FSDP 2, batch 32, 2k steps; l_ configs = 30c9b45 + patch f2da4dd4).
#   RUN=r2_object RUNID=r2_object_v2 OUTNAME=object_real VAR=object GPUS=1,2 bash launch_dgx01_v2.sh
# Refuses GPUs with any compute process or > 1 GB used; needs >= 200 GB free on /nfs_exp; never reuses a run dir.
set -euo pipefail
: "${RUN:?}" "${RUNID:?}" "${VAR:?}" "${GPUS:?}"
ROOT=${ROOT:-/nfs_exp/david_chen/policy_improve_20261117_v2/data}   # v2 data root (user OK, this retrain only)
CONFIG=pi05_yam_dish_pim_l_$RUN
EXP=pim_${RUNID}_dgx01_20261117
OUT=/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261117_v2/${OUTNAME:-$RUNID}   # e.g. OUTNAME=object_real
DSHOME=$ROOT/lerobot_v2/$VAR
BASE=/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000
cd /mnt/data/david_chen/openpi
[[ "$(git rev-parse --abbrev-ref HEAD)" == dev/davidchen/pi05 ]] || { echo "wrong branch (need dev/davidchen/pi05)"; exit 1; }
[[ "$(git rev-parse HEAD)" == 96f08c56a1d36754acddad13b00d7741f59b8346 ]] || { echo "unexpected openpi commit $(git rev-parse --short HEAD) (expected 96f08c5)"; exit 1; }
[[ -z "$(git status --porcelain -- src scripts)" ]] || { echo "uncommitted changes"; exit 1; }
source /mnt/data/david_chen/openpi-env.sh
export HF_LEROBOT_HOME=$DSHOME PIM_BASE_CKPT=$BASE PIM_CKPT_BASE=$OUT PIM_ASSETS_BASE=$OUT/assets
export OPENPI_DATA_HOME=/mnt/data/david_chen/cache/openpi CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
export PYTHONUNBUFFERED=1   # so the "Step N: ... loss=" lines (stdout) reach the log live, not only at exit
for g in ${GPUS//,/ }; do
  n=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  echo "GPU $g: $n processes, ${used} MiB used"
  [[ "$n" == 0 && "$used" -lt 1024 ]] || { echo "GPU $g is not idle; not launching"; exit 1; }
done
[[ "$(sha256sum < $BASE/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json | cut -c1-64)" == a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226 ]] || { echo "norm stats changed"; exit 1; }
for c in verify dl_check; do grep -q '"pass": true' $ROOT/checks/v2/$VAR/${c}_${RUN}.json || { echo "$c failed/missing ($VAR/$RUN)"; exit 1; }; done
free_gb=$(df -BG --output=avail /nfs_exp | tail -1 | tr -dc 0-9)
echo "/nfs_exp free: ${free_gb} GB"; (( free_gb >= 200 )) || { echo "not enough space on /nfs_exp"; exit 1; }
[[ ! -e $OUT/$CONFIG/$EXP ]] || { echo "$OUT/$CONFIG/$EXP exists; not reusing"; exit 1; }
mkdir -p $OUT
cat > $OUT/launch_$EXP.json <<J
{"run_id": "$RUNID", "run": "$RUN", "variant": "$VAR", "host": "$(hostname)", "gpus": "$GPUS", "launched": "$(date -Is)",
 "config": "$CONFIG", "exp_name": "$EXP", "openpi_branch": "dev/davidchen/pi05", "openpi_commit": "$(git rev-parse HEAD)",
 "openpi_note": "openpi dev/davidchen/pi05 @ 96f08c5 (fast-forwarded e5b57f4 -> 96f08c5 by the lead; = 7c8d42b + pim_lambda_configs.patch); l_ configs identical to 30c9b45 + pim_configs_combined.patch (f2da4dd4)",
 "args": "--batch-size 32 --fsdp-devices 2", "dataset": "$DSHOME/pim_20261117/$RUN", "data_root": "$ROOT",
 "checkpoint_dir": "$OUT/$CONFIG/$EXP", "log": "$OUT/train_$EXP.log"}
J
setsid nohup python scripts/train.py "$CONFIG" --exp-name="$EXP" --batch-size 32 --fsdp-devices 2 > "$OUT/train_$EXP.log" 2>&1 < /dev/null &
PID=$!
setsid nohup bash $ROOT/tools_v2/stall_guard.sh $PID "$OUT/train_$EXP.log" "$OUT" > "$OUT/stall_guard.log" 2>&1 < /dev/null &
echo "launched pid $PID; log $OUT/train_$EXP.log"
