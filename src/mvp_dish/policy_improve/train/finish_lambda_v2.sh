#!/usr/bin/env bash
# After a v2 Lambda run: wait for training DONE (abort on errors), push the final step params-only to S3 (presigned
# PUTs, no credentials on the instance), verify, release + sky down, then S3 -> /nfs_us and verify against S3.
#   RUN=r1_scenario RUNID=r1_scenario_v2 CL=pim-scen-real-v2 NAME=scene_real bash finish_lambda_v2.sh
#   KEEP_UP=1: release the job but keep the instance for the next run; SKIP_NFS=1: stop after the S3 verify
set -euo pipefail
: "${RUN:?}" "${RUNID:?}" "${CL:?}" "${NAME:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"  # frozen copies run from the lambda log dir
TAG=${TAG:-policy_improve_20261117_v2}; EXPDATE=${EXPDATE:-20261117}
EXP=pim_${RUNID}_lambda_${EXPDATE}
S3=s3://xdof-internal-research/david_chen/pi05_ckpt/$TAG/$NAME
DST=/nfs_us/david_chen/pi05_ckpt/${TAG}_$NAME
export AWS_PROFILE=EngineerAccess-266735817792
for i in $(seq 1 120); do
  # grep -c exits 1 on zero matches; "|| true" keeps set -e/pipefail from ending the wait loop
  st=$(ssh -o ConnectTimeout=30 $CL "test -f /home/ubuntu/pim/DONE && echo DONE; grep -cE 'Traceback|RESOURCE_EXHAUSTED|loss=nan' /home/ubuntu/pim/logs/train_$RUN.log; true" 2>/dev/null | tr '\n' ' ' || true)
  case "$st" in DONE*) break;; esac
  n=$(echo $st | awk '{print $NF}'); [[ "${n:-0}" -gt 0 ]] && { echo "TRAIN ERROR on $CL: $st"; exit 2; }
  sleep 60
done
case "$st" in DONE*) ;; *) echo "no DONE on $CL after the 2 h wait (last: $st)"; exit 3;; esac
ssh -o ConnectTimeout=30 $CL "tr '\r' '\n' < /home/ubuntu/pim/logs/train_$RUN.log | grep -E '^Step (0|1000|1950):'; grep TRAIN_PEAK /home/ubuntu/pim/logs/train_$RUN.log; true" 2>/dev/null || true
KEEP_UP=${KEEP_UP:-} PREFIX_ROOT=$TAG RUNDIR=$RUNID bash $P/push_ckpt_s3b.sh $RUN $CL $NAME $EXP
[[ -n "${SKIP_NFS:-}" ]] && { echo "S3 verified; /nfs_us copy left to the caller"; exit 0; }
mkdir -p "$DST"
aws s3 sync --only-show-errors "$S3/" "$DST/"
s3=$(aws s3 ls --recursive "$S3/" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
us=$(cd "$DST" && echo "$(find . -type f | wc -l) $(find . -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')")
echo "S3->/nfs_us $DST: s3=$s3 nfs_us=$us $([[ "$s3" == "$us" ]] && echo OK || echo MISMATCH)"
[[ "$s3" == "$us" ]]
