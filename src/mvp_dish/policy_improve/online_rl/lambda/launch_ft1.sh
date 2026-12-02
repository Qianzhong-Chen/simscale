#!/usr/bin/env bash
# Provision Lambda 4 x A6000 for the FT1 Flow-GRPO run (user 2026-11-22), stage everything, install. Like launch.sh,
# with the 2026-11-20 Lambda lessons (memory lambda-launch-regions-thermal):
#   - task_ft1.yaml lists every catalog region (any_of); one `sky launch` pass per attempt, no --retry-until-up; after a
#     failed pass an INIT record with no live Lambda instance is removed (sky down) so the next pass may pick any region
#   - GPU health fail-fast once up (any GPU > 85 C or a thermal / HW-slowdown throttle reason -> exit, instance kept for
#     the caller to tear down)
#   - start weights by rsync from NFS (CKPT_SRC, a PyTorch checkpoint dir) instead of S3: no login needed
# Leaves the hold job running; training is submitted separately (sky exec MODE=train). Run under the train/ watchdog:
#   CL=pim-orl2 CKPT_SRC=<dir> RUN=online_rl_ft1 LAUNCHER=launch_ft1.sh UP_MARK=INSTANCE_UP PIM_TRAIN_DIR=<this dir> \
#     LOG=<log> bash src/mvp_dish/policy_improve/train/launch_watchdog.sh
set -euo pipefail
: "${CL:?}" "${CKPT_SRC:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SKY=~/.local/bin/sky
SKYPY=/home/david_chen/lab42/.venv/bin/python
YAMLAB=/home/david_chen/yamlab
M=/nfs_us_2/david_chen/yamlab_assets/mvp_dish
OPENPI=$M/policy_improve/train/openpi_30c9b45_pim_lambda_v1
STAGE=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/lambda_stage
T=$P/task_ft1.yaml
R=/home/ubuntu/pim
filt() { grep --line-buffered -v -i "key\|token\|secret"; }
live() {  # live Lambda instances of this cluster (names start with "<cluster>-"); empty on API error
  (cd /tmp && timeout 60 $SKYPY -c "import sys; from sky.provision.lambda_cloud import lambda_utils; print(sum(1 for i in lambda_utils.LambdaCloudClient().list_instances() if (i.get('name') or '').startswith(sys.argv[1] + '-') and i.get('status') != 'terminated'))" "$CL" 2>/dev/null | tail -1)
}
[[ -f "$CKPT_SRC/model.safetensors" && -d "$CKPT_SRC/assets" ]] || { echo "CKPT_SRC is not a PyTorch checkpoint: $CKPT_SRC"; exit 1; }
cd /tmp

echo "$(date '+%F %T') launch $CL (4 x A6000, one pass over all regions per attempt)"
for i in $(seq 1 ${LAUNCH_TRIES:-200}); do
  PYTHONUNBUFFERED=1 $SKY launch -y -c $CL $T --env MODE=noop 2>&1 | filt && break
  n=$(live)
  if $SKY status $CL 2>/dev/null | grep -qw INIT && [[ "$n" == 0 ]]; then
    echo "$(date '+%F %T') attempt $i failed; INIT record with no live instance: sky down $CL"
    $SKY down -y $CL 2>&1 | filt | tail -1
  else
    echo "$(date '+%F %T') attempt $i failed (live instances: ${n:-?})"
  fi
  [[ $i == ${LAUNCH_TRIES:-200} ]] && { echo "sky launch failed ${LAUNCH_TRIES:-200} times"; exit 1; }
  sleep 30
done
$SKY autostop -y $CL -i 120 --down 2>&1 | tail -1
$SKY exec -d $CL --name pim-hold "for i in \$(seq 1 720); do [ -f $R/HOLD_RELEASE ] && break; sleep 30; done; echo hold released" 2>&1 | filt | tail -1
echo "$(date '+%F %T') INSTANCE_UP"
ssh -o ConnectTimeout=30 $CL "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h /home | tail -1; nproc; free -g | head -2"
# GPU health: 3 samples 10 s apart; throttle bits 0x08 HW slowdown, 0x20 SW thermal, 0x40 HW thermal
for k in 1 2 3; do
  h=$(ssh -o ConnectTimeout=30 $CL "nvidia-smi --query-gpu=index,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits")
  echo "gpu health $k: $(echo "$h" | tr '\n' ';')"
  while IFS=', ' read -r gi temp thr; do
    (( temp > 85 )) && { echo "GPU_UNHEALTHY $CL: GPU $gi at $temp C"; exit 1; }
    (( (thr & 0x68) != 0 )) && { echo "GPU_UNHEALTHY $CL: GPU $gi throttle reasons $thr"; exit 1; }
  done <<< "$h"
  sleep 10
done

ssh $CL "mkdir -p $R/ckpt_start $R/yamlab $R/openpi $R/station $R/runs && sudo mkdir -p $M && sudo chown -R ubuntu:ubuntu /nfs_us_2"
echo "$(date '+%F %T') rsync assets"
rsync -aR $M/./us_mix_dish_real $M/./robots $M/./vla $M/./bins/source_vla $M/./metadata/vla $M/./real2sim $CL:$M/
echo "$(date '+%F %T') code"
git -C $YAMLAB archive HEAD | ssh $CL "tar -x -C $R/yamlab"
rsync -a --exclude __pycache__ $YAMLAB/src/mvp_dish/policy_improve/online_rl/ $CL:$R/yamlab/src/mvp_dish/policy_improve/online_rl/
rsync -a $OPENPI/ $CL:$R/openpi/
rsync -a $STAGE/station/ $CL:$R/station/
echo "$(date '+%F %T') rsync start checkpoint $CKPT_SRC"
rsync -a "$CKPT_SRC/" $CL:$R/ckpt_start/
want=$(find "$CKPT_SRC" -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')
got=$(ssh $CL "find $R/ckpt_start -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}'")
[[ "$got" == "$want" ]] || { echo "ckpt size mismatch: $got vs $want"; exit 1; }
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
