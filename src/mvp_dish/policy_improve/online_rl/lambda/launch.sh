#!/usr/bin/env bash
# Provision Lambda 4 x A6000 for Flow-GRPO online RL (user, 2026-11-20: "Lambda 4xA6000, wait"), stage everything, install.
# Retry until up, autostop 120 min + down, a hold job (max 6 h) so the ssh staging below never looks idle. Then:
#   assets  us05 NFS -> same absolute paths on the instance (rsync; the runner's hard-coded roots resolve unchanged)
#   code    yamlab HEAD (git archive) + the working-tree online_rl/ overlay; openpi 30c9b45 Lambda workdir (rsync)
#   weights PyTorch 10k from S3 by presigned GETs (no credentials on the instance)
#   envs    install_remote.sh over ssh (heartbeat every minute for the watchdog)
# Leaves the hold job running; training is submitted separately (release hold, then sky exec MODE=train).
# Run under the train/ watchdog (frozen copy, stall restarts):
#   CL=pim-orl RUN=online_rl LAUNCHER=launch.sh UP_MARK=INSTANCE_UP PIM_TRAIN_DIR=<this dir> LOG=<log> \
#     bash src/mvp_dish/policy_improve/train/launch_watchdog.sh
set -euo pipefail
: "${CL:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SKY=~/.local/bin/sky
YAMLAB=/home/david_chen/yamlab
TRAIN=$YAMLAB/src/mvp_dish/policy_improve/train
M=/nfs_us_2/david_chen/yamlab_assets/mvp_dish
OPENPI=$M/policy_improve/train/openpi_30c9b45_pim_lambda_v1
STAGE=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/lambda_stage
R=/home/ubuntu/pim
filt() { grep --line-buffered -v -i "key\|token\|secret"; }
cd /tmp

echo "$(date '+%F %T') launch $CL (4 x A6000, retry until up)"
for i in $(seq 1 20); do
  PYTHONUNBUFFERED=1 $SKY launch -y --retry-until-up -c $CL $P/task.yaml --env MODE=noop 2>&1 | filt && break
  echo "$(date '+%F %T') sky launch attempt $i failed; relaunch in 60 s"; sleep 60
  [[ $i == 20 ]] && { echo "sky launch failed 20 times"; exit 1; }
done
$SKY autostop -y $CL -i 120 --down 2>&1 | tail -1
$SKY exec -d $CL --name pim-hold "for i in \$(seq 1 720); do [ -f $R/HOLD_RELEASE ] && break; sleep 30; done; echo hold released" 2>&1 | filt | tail -1
echo "$(date '+%F %T') INSTANCE_UP"
ssh -o ConnectTimeout=30 $CL "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h /home | tail -1; nproc; free -g | head -2"

ssh $CL "mkdir -p $R/ckpt_10000 $R/yamlab $R/openpi $R/station $R/runs && sudo mkdir -p $M && sudo chown -R ubuntu:ubuntu /nfs_us_2"
echo "$(date '+%F %T') rsync assets"
rsync -aR $M/./us_mix_dish_real $M/./robots $M/./vla $M/./bins/source_vla $M/./metadata/vla $M/./real2sim $CL:$M/
echo "$(date '+%F %T') code"
git -C $YAMLAB archive HEAD | ssh $CL "tar -x -C $R/yamlab"
rsync -a --exclude __pycache__ $YAMLAB/src/mvp_dish/policy_improve/online_rl/ $CL:$R/yamlab/src/mvp_dish/policy_improve/online_rl/
rsync -a $OPENPI/ $CL:$R/openpi/
rsync -a $STAGE/station/ $CL:$R/station/
echo "$(date '+%F %T') pull PyTorch 10k from S3"
scp -q $TRAIN/s3_get_download.py $CL:$R/
~/openpi/.venv/bin/python $TRAIN/presign_get.py xdof-internal-research david_chen/pi05_ckpt/delivery_variable_dish_full_30k/pytorch_ckpt/10000/ --expires 7200 \
  | ssh $CL "python3 $R/s3_get_download.py $R/ckpt_10000 --workers 8" | tail -3
got=$(ssh $CL "find $R/ckpt_10000 -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}'")
[[ "$got" == "16126440794" ]] || { echo "ckpt size mismatch: $got"; exit 1; }
echo "ckpt ok ($got bytes)"

echo "$(date '+%F %T') install envs"
ssh $CL "nohup bash $R/yamlab/src/mvp_dish/policy_improve/online_rl/lambda/install_remote.sh > $R/install.log 2>&1 < /dev/null &"
while true; do
  sleep 60
  st=$(ssh -o ConnectTimeout=30 $CL "if [ -f $R/INSTALL_DONE ]; then echo done; elif pgrep -f '[i]nstall_remote.sh' > /dev/null; then echo running; else echo dead; fi" || echo ssh_fail)
  echo "$(date '+%F %T') install $st: $(ssh -o ConnectTimeout=30 $CL "tail -1 $R/install.log" 2>/dev/null | cut -c1-140)"
  [[ $st == done ]] && break
  [[ $st == dead ]] && { ssh $CL "tail -40 $R/install.log"; exit 1; }
done
echo "$(date '+%F %T') STAGED $CL"
