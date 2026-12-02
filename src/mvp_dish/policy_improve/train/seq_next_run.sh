#!/usr/bin/env bash
# Next run on an instance that is already up (user 2026-11-19: "you don't need to stop the instance between 2 and 3
# they use same resources"). The 10k params/assets and FT1's init params are already on the instance.
#   STAGE=prep:   verify the run's dataset (pulled as a tar by the launcher's EXTRA_RUNS) vs the us05 manifest, CPU dataloader check
#                 (safe while the previous run trains on the GPUs)
#   STAGE=submit: wait until the previous train job has ended (its RELEASE was touched by push_ckpt_s3b.sh KEEP_UP=1),
#                 clear DONE/RELEASE, submit the train job (W&B off, like launch_lambda_ft.sh)
#   STAGE=prep RUN=ft2_real_expert CL=pim-ft3b bash seq_next_run.sh
set -euo pipefail
: "${RUN:?}" "${CL:?}" "${STAGE:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda
BUCKET=xdof-internal-research
DS_S3=david_chen/dataset/policy_improve_20261119/$RUN
CONFIG=pi05_yam_dish_$RUN
OUT=${OUT:-$RUN}   # output run name (train log, EXP, checkpoint dir); RUN picks the config/dataset
INIT=${INIT:-/home/ubuntu/pim/init_params/params}   # init params on the instance (default: FT1's, pulled by the launcher)
EXP=pim_${OUT}_lambda_20261119
T=$L/task_${RUN}_ft.yaml
export AWS_PROFILE=EngineerAccess-266735817792
cd /tmp
if [[ $STAGE == prep ]]; then
  ssh $CL "test -d /home/ubuntu/pim/base_10000/params && test -d /home/ubuntu/pim/init_params/params" || { echo "base/init params missing on $CL"; exit 1; }
  # the dataset normally came with the launcher (EXTRA_RUNS tar); verify it against the us05 manifest
  dst=/home/ubuntu/pim/lerobot/pim_20261119/$RUN
  want=$(cat /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/ft_20261119/tars/$RUN.manifest.txt)
  inst=$(ssh $CL "cd $dst 2>/dev/null && echo \$(find . -type f | wc -l) \$(find . -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}')" || true)
  echo "dataset $RUN on $CL: us05=$want instance=$inst"
  [[ "$want" == "$(echo $inst)" ]] || { echo "MISMATCH or missing $RUN dataset on $CL (pull it with the launcher's EXTRA_RUNS)"; exit 1; }
  echo "$(date '+%F %T') CPU dataloader check $RUN"
  ssh $CL "cd ~/sky_workdir && HF_LEROBOT_HOME=/home/ubuntu/pim/lerobot PIM_BASE_CKPT=/home/ubuntu/pim/base_10000 CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 10 .venv/bin/python /home/ubuntu/pim/dataloader_check.py --config $CONFIG --batch-size 8 --batches 2 --out /home/ubuntu/pim/logs/dl_check_$RUN.json 2>&1 | grep '\"pass\"'"
  ssh $CL "grep -q '\"pass\": true' /home/ubuntu/pim/logs/dl_check_$RUN.json" || { echo "dataloader check FAILED"; exit 1; }
  echo "PREP_OK $RUN"
elif [[ $STAGE == submit ]]; then
  for i in $(seq 1 30); do  # the previous job polls RELEASE every 60 s
    q=$(~/.local/bin/sky queue $CL 2>/dev/null | grep -E "RUNNING|PENDING|SETTING_UP|STARTING" || true)
    [[ -z "$q" ]] && break
    sleep 30
  done
  [[ -z "$q" ]] || { echo "previous job still active on $CL: $q"; exit 1; }
  ssh $CL "test -f $INIT/_METADATA || test -d $INIT/params || ls $INIT | head -1 | grep -q ." || { echo "init params $INIT missing on $CL"; exit 1; }
  ssh $CL "rm -f /home/ubuntu/pim/DONE /home/ubuntu/pim/RELEASE; df -h /home/ubuntu | tail -1"
  echo "$(date '+%F %T') submit train $OUT (config $CONFIG, init $INIT) on $CL"
  ~/.local/bin/sky exec -d $CL $T --env MODE=train --env RUN=$OUT --env BATCH=32 --env FSDP=2 --env EXP=$EXP --env CONFIG=$CONFIG --env EXTRA="--no-wandb-enabled" --env PIM_INIT_PARAMS=$INIT 2>&1 | grep -v -i "key\|token\|secret" | tail -2
  echo "SUBMIT_OK $OUT"
fi
