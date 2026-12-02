#!/usr/bin/env bash
# S3 checkpoint -> dgx01 /nfs_exp (aws v2, NO proxy: user 2026-11-17 "in the future let's don't do proxy"), then verify count + bytes against S3.
#   bash copy_s3_to_dgx01.sh <s3 run id> <dgx01 folder name>
set -euo pipefail
S3ID=$1; NAME=$2
S3=s3://xdof-internal-research/david_chen/pi05_ckpt/policy_improve_20261117/$S3ID/
DGX=/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261117/$NAME
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/$S3ID/push.log
export AWS_PROFILE=EngineerAccess-266735817792
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
s3=$(aws s3 ls --recursive "$S3" | awk '{n++; s+=$3} END {print n, s}')
log "S3->dgx01 start ($s3) -> $DGX"
ssh -o ConnectTimeout=60 xdof-dgx01 "env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u socks_proxy -u SOCKS_PROXY bash -c 'mkdir -p $DGX && ~/.local/bin/aws --profile EngineerAccess-266735817792 s3 sync --only-show-errors $S3 $DGX/'" 2>/dev/null || true
dg=$(ssh -o ConnectTimeout=60 xdof-dgx01 "cd $DGX && find . -type f | wc -l; find . -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\\n\", s}'" | tr '\n' ' ')
log "S3->dgx01 s3=$s3 dgx01=$(echo $dg) $([[ "$(echo $dg)" == "$s3" ]] && echo OK || echo MISMATCH)"
