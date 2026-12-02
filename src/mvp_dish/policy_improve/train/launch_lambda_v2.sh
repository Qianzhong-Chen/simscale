#!/usr/bin/env bash
# v2 run on Lambda 2 x H100 (user: "Use Lambda now"). Provision (retry until up, 60-min autostop+down), rsync the 10k
# params/assets from us05, wait for the run's dataset to be staged on us05 (from S3), rsync + verify it, then train.
# No credentials go to the instance. Code: openpi dev/davidchen/pi05 @ 96f08c5 (git archive workdir).
#   RUN=r1_scenario RUNID=r1_scenario_v2 CL=pim-scen-real-v2 DS=<staged dataset dir> bash launch_lambda_v2.sh
set -euo pipefail
: "${RUN:?}" "${RUNID:?}" "${CL:?}" "${DS:?}"
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W=${WORKDIR:-/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/train/openpi_96f08c5_lambda_v2}
CONFIG=${CONFIG:-pi05_yam_dish_pim_l_$RUN}
REPO_NS=${REPO_NS:-pim_20261117}
EXPDATE=${EXPDATE:-20261117}
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda
BASE=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
EXP=pim_${RUNID}_lambda_${EXPDATE}
T=$L/task_${RUNID}_2g.yaml
~/miniforge3/envs/yam_lab/bin/python $P/make_sky_task.py $RUN $T --direct --gpus 2 --workdir $W
cd /tmp
echo "$(date '+%F %T') launch $CL (noop, retry until up)"
~/.local/bin/sky launch -y --retry-until-up -c $CL $T --env MODE=noop 2>&1 | grep -v -i "key\|token\|secret" | tail -3
~/.local/bin/sky autostop -y $CL -i 60 --down 2>&1 | tail -1
ssh $CL "mkdir -p /home/ubuntu/pim/base_10000 /home/ubuntu/pim/lerobot/$REPO_NS"
echo "$(date '+%F %T') rsync params"
rsync -a $BASE/params $BASE/assets $CL:/home/ubuntu/pim/base_10000/
for i in $(seq 1 120); do [[ -f $DS/meta/pim_summary.json && -f $DS.STAGED ]] && break; sleep 30; done
[[ -f $DS.STAGED ]] || { echo "dataset not staged at $DS"; exit 1; }
echo "$(date '+%F %T') rsync dataset"
rsync -a $DS/ $CL:/home/ubuntu/pim/lerobot/$REPO_NS/$RUN/
if [[ -n "${INIT_LOCAL:-}" ]]; then ssh $CL "mkdir -p /home/ubuntu/pim/init_params"; rsync -a $INIT_LOCAL/ $CL:/home/ubuntu/pim/init_params/params/; fi
for pair in "$BASE/params:/home/ubuntu/pim/base_10000/params" "$BASE/assets:/home/ubuntu/pim/base_10000/assets" "$DS:/home/ubuntu/pim/lerobot/$REPO_NS/$RUN" ${INIT_LOCAL:+"$INIT_LOCAL:/home/ubuntu/pim/init_params/params"}; do
  l=${pair%%:*}; r=${pair#*:}
  a=$(cd $l && find . -type f | wc -l; cd $l && find . -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')
  b=$(ssh $CL "cd $r && find . -type f | wc -l; find . -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}'")
  [[ "$(echo $a)" == "$(echo $b)" ]] || { echo "MISMATCH $l -> $r: $a vs $b"; exit 1; }
  echo "ok $(basename $l): $(echo $a)"
done
echo "$(date '+%F %T') submit train"
~/.local/bin/sky exec -d $CL $T --env MODE=train --env BATCH=32 --env FSDP=2 --env EXP=$EXP --env CONFIG=$CONFIG --env EXTRA="${EXTRA_ARGS:-}" ${INIT_LOCAL:+--env PIM_INIT_PARAMS=/home/ubuntu/pim/init_params/params} 2>&1 | grep -v -i "key\|token\|secret" | tail -2
