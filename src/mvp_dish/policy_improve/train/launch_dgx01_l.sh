#!/usr/bin/env bash
# scene+object+real (R3) on dgx01 GPUs 0+6 with the same configs as the Lambda runs (pi05_yam_dish_pim_l_*):
# FSDP 2, global batch 32, 2k steps, warmup 100, cosine 1.5e-5 -> 1.5e-6, EMA 0.999. User OK (via lead/manager,
# 2026-11-17 ~12:00): share GPU 0 (and GPU 6 on the same terms) with fred's light decode jobs while they use < 10 GB.
#   RUN=r3_combined bash launch_dgx01_l.sh
set -euo pipefail
RUN=${RUN:-r3_combined}
GPUS=${GPUS:-0,6}
ROOT=/nfs_data/david_chen/policy_improve_20261117
CONFIG=pi05_yam_dish_pim_l_$RUN
EXP=${EXP:-pim_${RUN}_dgx01_20261117}
OUT=${OUT:-/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261117/scene_object_real}
BASE=/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000
cd /mnt/data/david_chen/openpi
[[ "$(git rev-parse --abbrev-ref HEAD)" == dev/davidchen/pi05_pim ]] || { echo "wrong branch"; exit 1; }
[[ -z "$(git status --porcelain -- src scripts)" ]] || { echo "uncommitted changes"; exit 1; }
source /mnt/data/david_chen/openpi-env.sh
export HF_LEROBOT_HOME=${DSHOME:-$ROOT/lerobot} PIM_BASE_CKPT=$BASE PIM_CKPT_BASE=$OUT PIM_ASSETS_BASE=$OUT/assets
export OPENPI_DATA_HOME=/mnt/data/david_chen/cache/openpi CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  users=$(for p in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader); do ps -o user= -p $p 2>/dev/null; done | sort -u | tr '\n' ' ')
  echo "GPU $g: ${used} MiB used by others [${users}]"
  total=$(nvidia-smi -i "$g" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
  [[ "$used" -lt 10240 ]] || { echo "GPU $g has > 10 GB used by others; not launching"; exit 1; }
  [[ $((total - used)) -gt 75000 ]] || { echo "GPU $g has < 75 GB free; not launching"; exit 1; }
  for u in $users; do [[ "$u" == fred ]] || { echo "GPU $g has a process of $u (only fred's light jobs are approved)"; exit 1; }; done
done
[[ "$(sha256sum < $BASE/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json | cut -c1-64)" == a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226 ]] || { echo "norm stats changed"; exit 1; }
for c in verify dl_check; do grep -q '"pass": true' $ROOT/checks/final/${c}_${RUN}.json || { echo "$c failed/missing for $RUN"; exit 1; }; done
df -h /nfs_exp | tail -1
mkdir -p $OUT
cat > $OUT/launch_$EXP.json <<J
{"run": "$RUN", "data": "scene+object+real", "host": "$(hostname)", "gpus": "$GPUS", "launched": "$(date -Is)",
 "config": "$CONFIG", "exp_name": "$EXP", "openpi_branch": "dev/davidchen/pi05_pim", "openpi_commit": "$(git rev-parse HEAD)",
 "openpi_note": "= 7c8d42b + pim_lambda_configs.patch (sha256 03049f1d3fd4ca969f3697bafd56cf9d2ee90241f8a8d20882ff39934df7f22f); not pushed",
 "args": "--batch-size 32 --fsdp-devices 2", "dataset": "$HF_LEROBOT_HOME/pim_20261117/$RUN",
 "checkpoint_dir": "$OUT/$CONFIG/$EXP", "log": "$OUT/train_$EXP.log"}
J
echo "log: $OUT/train_$EXP.log"
exec python scripts/train.py "$CONFIG" --exp-name="$EXP" --batch-size 32 --fsdp-devices 2 "$@" >> "$OUT/train_$EXP.log" 2>&1
