#!/usr/bin/env bash
# FT run on Lambda 2 x H100 (user: "Use Lambda", all FT runs). Provision (retry until up, 60-min autostop + down);
# pull the 10k params/assets, the run's dataset and (FT2/FT3) FT1's final params from S3 with presigned GETs made
# on us05 (no credentials on the instance); verify count + bytes; CPU dataloader check on the instance; then train
# (W&B off, like the earlier Lambda runs). openpi dev/davidchen/pi05 @ b913606 (exact git archive).
#   RUN=ft1_real_rs CL=pim-ft1 bash launch_lambda_ft.sh
#   RUN=ft2_real_expert CL=pim-ft2 INIT_S3=david_chen/pi05_ckpt/policy_improve_20261119/ft1_real_rs/1999/params/ bash launch_lambda_ft.sh
#   DS_READY_LOG=<build log>: provision now, pull the dataset once the build log shows its upload OK
# Transfer rule for the NEXT runs (user 2026-11-19, via pim: "a direct transfer from NFS will definitely be much faster"):
#   datasets: us05 NFS -> instance directly with `rsync -e ssh <cluster>` (or SkyPilot file_mounts); no per-file presigned
#             GETs, no tar step. (FT2/FT3 keep the single-tar pull below, already on S3.)
#   weights:  keep pulling from S3 (~70 MB/s vs ~20 MB/s us05 upload). Checkpoints back: S3 as now.
#   mixing:   set ratios with sampling weights, not copied episodes, so datasets stay small.
set -euo pipefail
: "${RUN:?}" "${CL:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"  # frozen copies run from the lambda log dir
W=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/train/openpi_b913606_lambda_v3
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda
BUCKET=xdof-internal-research
BASE_S3=david_chen/pi05_ckpt/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000
DS_S3=david_chen/dataset/policy_improve_20261119/$RUN
CONFIG=pi05_yam_dish_$RUN
EXP=pim_${RUN}_lambda_20261119
T=$L/task_${RUN}_ft.yaml
[[ "$RUN" == ft1_real_rs || -n "${INIT_S3:-}" ]] || { echo "$RUN needs INIT_S3 (FT1 final params prefix)"; exit 1; }
export AWS_PROFILE=EngineerAccess-266735817792
~/miniforge3/envs/yam_lab/bin/python $P/make_sky_task.py $RUN $T --direct --gpus 2 --workdir $W
cd /tmp
echo "$(date '+%F %T') launch $CL (noop, retry until up)"
# --retry-until-up can still die on a SkyPilot error between capacity retries (2026-11-19 FT2: AssertionError
# "recently terminated ... handle is not a CloudVmRayResourceHandle"); relaunch, at most 20 times
for i in $(seq 1 20); do
  # line-buffered (no tail) so every capacity retry shows in the log; launch_watchdog.sh treats a silent log as a stall
  PYTHONUNBUFFERED=1 ~/.local/bin/sky launch -y --retry-until-up -c $CL $T --env MODE=noop 2>&1 | grep --line-buffered -v -i "key\|token\|secret" && break
  echo "$(date '+%F %T') sky launch attempt $i failed; relaunch in 60 s"; sleep 60
  [[ $i == 20 ]] && { echo "sky launch failed 20 times"; exit 1; }
done
# pulls run over ssh, outside any sky job, so they count as idle: 120 min (60 min killed pim-ft3b mid-pull, 2026-11-19)
~/.local/bin/sky autostop -y $CL -i ${AUTOSTOP_MIN:-120} --down 2>&1 | tail -1
ssh $CL "mkdir -p /home/ubuntu/pim/logs; rm -f /home/ubuntu/pim/HOLD_RELEASE"
# autostop only counts sky jobs, and the pulls below run over ssh: hold a sky job until training is submitted
# (max 3 h); released on any exit of this script so a failure leaves autostop in charge
~/.local/bin/sky exec -d $CL --name pim-hold "for i in \$(seq 1 360); do [ -f /home/ubuntu/pim/HOLD_RELEASE ] && break; sleep 30; done; echo hold released" 2>&1 | grep -v -i "key\|token\|secret" | tail -1
release_hold() { ssh -o ConnectTimeout=20 $CL "touch /home/ubuntu/pim/HOLD_RELEASE" 2>/dev/null || true; }
trap release_hold EXIT
trap 'release_hold; exit 143' TERM
scp -q $P/s3_get_download.py $P/dataloader_check.py $CL:/home/ubuntu/pim/
pull() {  # pull <s3 prefix/> <instance dir>
  local pre=$1 dst=$2
  ~/openpi/.venv/bin/python $P/presign_get.py $BUCKET "$pre" --expires 7200 | ssh $CL "python3 /home/ubuntu/pim/s3_get_download.py $dst --workers 8" | tail -3
  local s3; s3=$(aws s3 ls --recursive "s3://$BUCKET/$pre" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
  local inst; inst=$(ssh $CL "cd $dst && echo \$(find . -type f | wc -l) \$(find . -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}')")
  echo "pull $pre -> $dst: s3=$s3 instance=$inst"
  [[ "$s3" == "$(echo $inst)" ]] || { echo "MISMATCH $pre"; exit 1; }
}
pull_tar() {  # pull_tar <run>: one tar (tar_upload_us05.sh) -> extract into lerobot/pim_20261119/ -> verify vs the us05 manifest
  local run=$1 pre=david_chen/dataset/policy_improve_20261119_tar/$1/
  # tar_upload_us05.sh writes <run>.manifest.txt to S3 only after the tar upload is complete
  for i in $(seq 1 120); do aws s3 ls "s3://$BUCKET/${pre}$run.manifest.txt" > /dev/null 2>&1 && break; sleep 60; done
  aws s3 ls "s3://$BUCKET/${pre}$run.manifest.txt" > /dev/null 2>&1 || { echo "no $run tar on S3 after 2 h"; exit 1; }
  pull $pre /home/ubuntu/pim/tar/$run
  local want; want=$(cat /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/ft_20261119/tars/$run.manifest.txt)
  ssh $CL "set -e; mkdir -p /home/ubuntu/pim/lerobot/pim_20261119; rm -rf /home/ubuntu/pim/lerobot/pim_20261119/$run; tar -xf /home/ubuntu/pim/tar/$run/$run.tar -C /home/ubuntu/pim/lerobot/pim_20261119; rm -f /home/ubuntu/pim/tar/$run/$run.tar"
  local got; got=$(ssh $CL "cd /home/ubuntu/pim/lerobot/pim_20261119/$run && echo \$(find . -type f | wc -l) \$(find . -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}')")
  echo "untar $run: us05=$want instance=$got"
  [[ "$want" == "$(echo $got)" ]] || { echo "MISMATCH untar $run"; exit 1; }
}
echo "$(date '+%F %T') pull 10k params/assets${INIT_S3:+, FT1 params} (instance up)"
pull $BASE_S3/params/ /home/ubuntu/pim/base_10000/params
pull $BASE_S3/assets/ /home/ubuntu/pim/base_10000/assets
[[ -n "${INIT_S3:-}" ]] && pull $INIT_S3 /home/ubuntu/pim/init_params/params
if [[ -n "${DS_READY_LOG:-}" ]]; then  # launched while build_ft_us05.sh still runs: wait for its "<run> upload: ... OK" line
  echo "$(date '+%F %T') wait for the $RUN upload in $DS_READY_LOG"
  until grep -q "^$RUN upload: .* OK$" "$DS_READY_LOG"; do
    grep -q -E "MISMATCH|Traceback|refusing|FAIL" "$DS_READY_LOG" && { echo "build failed (see $DS_READY_LOG)"; exit 1; }
    sleep 60
  done
fi
echo "$(date '+%F %T') pull dataset tar(s): $RUN ${EXTRA_RUNS:-}"
for r in $RUN ${EXTRA_RUNS:-}; do pull_tar $r; done   # EXTRA_RUNS: later runs on the same instance (seq_next_run.sh)
echo "$(date '+%F %T') CPU dataloader check on the instance"
ssh $CL "cd ~/sky_workdir && HF_LEROBOT_HOME=/home/ubuntu/pim/lerobot PIM_BASE_CKPT=/home/ubuntu/pim/base_10000 CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .venv/bin/python /home/ubuntu/pim/dataloader_check.py --config $CONFIG --batch-size 8 --batches 2 --out /home/ubuntu/pim/logs/dl_check_$RUN.json 2>&1 | grep '\"pass\"'"
ssh $CL "grep -q '\"pass\": true' /home/ubuntu/pim/logs/dl_check_$RUN.json" || { echo "dataloader check FAILED"; exit 1; }
echo "$(date '+%F %T') submit train (hold released; train queues behind it for <= 30 s)"
release_hold
~/.local/bin/sky exec -d $CL $T --env MODE=train --env BATCH=32 --env FSDP=2 --env EXP=$EXP --env CONFIG=$CONFIG --env EXTRA="--no-wandb-enabled" ${INIT_S3:+--env PIM_INIT_PARAMS=/home/ubuntu/pim/init_params/params} 2>&1 | grep -v -i "key\|token\|secret" | tail -2
