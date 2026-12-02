#!/usr/bin/env bash
# OBSOLETE (2026-11-17): kept for the record only; do not run. See README.md.
echo "OBSOLETE: see README.md" >&2; exit 1
# Instance -> S3 directly with per-file presigned PUT URLs (no AWS credentials on the instance), then verify,
# then S3 -> dgx01 /nfs_exp, verify, release the instance's wait loop and `sky down` it.
# Uploads the final step (1999) whole and the middle step (1000) without train_state.
#   bash push_ckpt_s3.sh <run> <cluster> <dgx01 name, e.g. scene_real>
set -euo pipefail
RUN=$1; CL=$2; NAME=$3
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # this folder (policy_improve/train), from the script location
CONFIG=pi05_yam_dish_pim_l_$RUN; EXP=pim_${RUN}_lambda_20261117
REM=/home/ubuntu/pim/ckpt/$CONFIG/$EXP
PREFIX=david_chen/pi05_ckpt/policy_improve_20261117/$RUN/
S3=s3://xdof-internal-research/$PREFIX
DGX=/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261117/$NAME
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/$RUN/push.log
export AWS_PROFILE=EngineerAccess-266735817792
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
ssh $CL "test -f /home/ubuntu/pim/DONE" || { log "not DONE"; exit 1; }
scp -q $P/s3_put_upload.py $CL:/home/ubuntu/pim/s3_put_upload.py
# copy the run logs next to the checkpoint so they upload too
ssh $CL "mkdir -p $REM/logs && cp /home/ubuntu/pim/logs/* $REM/logs/"
LIST="cd $REM && find . -type f -not -path './1000/train_state/*' -printf '%P\n' | sort"
log "files to upload: $(ssh $CL "$LIST" | wc -l)"
ssh $CL "$LIST" | ~/openpi/.venv/bin/python $P/presign_put.py xdof-internal-research "$PREFIX" \
  | ssh $CL "python3 /home/ubuntu/pim/s3_put_upload.py $REM --workers 8" | tee -a "$LOG" | grep -E "BAD|UPLOAD_DONE" || true
remote=$(ssh $CL "cd $REM && find . -type f -not -path './1000/train_state/*' | wc -l; find . -type f -not -path './1000/train_state/*' -printf '%s\n' | awk '{s+=\$1} END {print s}'" | tr '\n' ' ')
s3=$(aws s3 ls --recursive "$S3" | awk '{n++; s+=$3} END {print n, s}')
log "instance->S3 instance(files bytes)=$(echo $remote) s3=$s3"
[[ "$(echo $remote)" == "$s3" ]] || { log "MISMATCH instance->S3"; exit 1; }
ssh -o ConnectTimeout=60 xdof-dgx01 "env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u socks_proxy -u SOCKS_PROXY bash -c 'mkdir -p $DGX && ~/.local/bin/aws --profile EngineerAccess-266735817792 s3 sync --only-show-errors $S3 $DGX/'" 2>/dev/null || true
dg=$(ssh -o ConnectTimeout=60 xdof-dgx01 "cd $DGX && find . -type f | wc -l; find . -type f -printf '%s\n' | awk '{s+=\$1} END {print s}'" | tr '\n' ' ')
log "S3->dgx01 s3=$s3 dgx01=$(echo $dg)"
[[ "$(echo $dg)" == "$s3" ]] || { log "MISMATCH S3->dgx01 (instance kept up)"; exit 1; }
ssh $CL "touch /home/ubuntu/pim/RELEASE"
~/.local/bin/sky down -y "$CL" 2>&1 | tail -1 | tee -a "$LOG"
log "verified on S3 + dgx01; $CL down"
