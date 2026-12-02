#!/usr/bin/env bash
# v2 of push_ckpt_s3.sh: instance -> S3 with per-file presigned PUT URLs (expire after 2 h; no AWS credentials on the
# instance), verify count + bytes, then release + `sky down` the instance. The S3 -> dgx01 copy is a separate step
# (copy_s3_to_dgx01.sh) because dgx01 I/O can be slow and the instance must not wait for it.
#   bash push_ckpt_s3b.sh <run> <cluster> <s3 run id> [exp name]
set -euo pipefail
RUN=$1; CL=$2; S3ID=$3
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # this folder (policy_improve/train), from the script location
CONFIG=${CONFIG:-pi05_yam_dish_pim_l_$RUN}; EXP=${4:-pim_${RUN}_lambda_20261117}
REM=/home/ubuntu/pim/ckpt/$CONFIG/$EXP
PREFIX=david_chen/pi05_ckpt/${PREFIX_ROOT:-policy_improve_20261117}/$S3ID/   # v2: PREFIX_ROOT=policy_improve_20261117_v2
S3=s3://xdof-internal-research/$PREFIX
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/${RUNDIR:-$S3ID}/push.log
mkdir -p "$(dirname "$LOG")"
export AWS_PROFILE=EngineerAccess-266735817792
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
ssh $CL "test -f /home/ubuntu/pim/DONE" || { log "not DONE"; exit 1; }
scp -q $P/s3_put_upload.py $CL:/home/ubuntu/pim/s3_put_upload.py
ssh $CL "mkdir -p $REM/logs && cp /home/ubuntu/pim/logs/* $REM/logs/"
# user: "no optimizer needed, only ckpt (should be ~10g)" -> final step's params/assets/metadata + logs only
SEL="1999/params 1999/assets 1999/_CHECKPOINT_METADATA logs"
LIST="cd $REM && find $SEL -type f | sort"
log "files to upload: $(ssh $CL "$LIST" | wc -l)"
ssh $CL "$LIST" | ~/openpi/.venv/bin/python $P/presign_put.py xdof-internal-research "$PREFIX" --expires 7200 \
  | ssh $CL "python3 /home/ubuntu/pim/s3_put_upload.py $REM --workers 8" >> "$LOG"
grep -E "UPLOAD_DONE" "$LOG" | tail -1
remote=$(ssh $CL "cd $REM && find $SEL -type f | wc -l; find $SEL -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}'" | tr '\n' ' ')
s3=$(aws s3 ls --recursive "$S3" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
log "instance->S3 instance(files bytes)=$(echo $remote) s3=$s3"
[[ "$(echo $remote)" == "$s3" ]] || { log "MISMATCH instance->S3 (instance kept up)"; exit 1; }
ssh $CL "touch /home/ubuntu/pim/RELEASE" || true
if [[ -n "${KEEP_UP:-}" ]]; then  # user 2026-11-19: sequential runs on the same resources reuse the instance
  log "S3 verified; $CL kept up for the next run"
else
  ~/.local/bin/sky down -y "$CL" 2>&1 | tail -1 | tee -a "$LOG"
  log "S3 verified; $CL down"
fi
