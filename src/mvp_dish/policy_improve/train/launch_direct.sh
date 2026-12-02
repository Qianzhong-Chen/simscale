#!/usr/bin/env bash
# Launch a pim Lambda run without SkyPilot file_mounts: provision + setup (MODE=noop), rsync the 10k params/assets
# and the run's dataset straight from us05 to the instance, verify sizes, then submit the training job (detached).
#   bash launch_direct.sh <run> <cluster> [MODE=train|smoke]
set -euo pipefail
RUN=$1; CL=$2; MODE=${3:-train}
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # this folder (policy_improve/train), from the script location
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda
BASE=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
DS=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lerobot/pim_20261117/$RUN
T=$L/task_${RUN}_2g.yaml
~/miniforge3/envs/yam_lab/bin/python $P/make_sky_task.py $RUN $T --direct --gpus 2
cd /tmp
echo "$(date '+%F %T') launch $CL (noop)"
~/.local/bin/sky launch -y --retry-until-up -c $CL $T --env MODE=noop 2>&1 | grep -v -i "key\|token\|secret" | tail -5
~/.local/bin/sky autostop -y $CL -i 60 --down 2>&1 | tail -1   # keep it alive through the data copy
ssh $CL "mkdir -p /home/ubuntu/pim/base_10000 /home/ubuntu/pim/lerobot/pim_20261117"
echo "$(date '+%F %T') rsync params + dataset"
rsync -a $BASE/params $BASE/assets $CL:/home/ubuntu/pim/base_10000/
rsync -a $DS $CL:/home/ubuntu/pim/lerobot/pim_20261117/
for pair in "$BASE/params:/home/ubuntu/pim/base_10000/params" "$BASE/assets:/home/ubuntu/pim/base_10000/assets" "$DS:/home/ubuntu/pim/lerobot/pim_20261117/$RUN"; do
  l=${pair%%:*}; r=${pair#*:}
  a=$(cd $l && find . -type f | wc -l; cd $l && find . -type f -printf '%s\n' | awk '{s+=$1} END {print s}')
  b=$(ssh $CL "cd $r && find . -type f | wc -l; find . -type f -printf '%s\n' | awk '{s+=\$1} END {print s}'")
  [[ "$(echo $a)" == "$(echo $b)" ]] || { echo "MISMATCH $l -> $r: $a vs $b"; exit 1; }
  echo "ok $(basename $l): $(echo $a)"
done
echo "$(date '+%F %T') submit MODE=$MODE"
~/.local/bin/sky exec -d $CL $T --env MODE=$MODE --env BATCH=32 --env FSDP=2 2>&1 | grep -v -i "key\|token\|secret" | tail -3
