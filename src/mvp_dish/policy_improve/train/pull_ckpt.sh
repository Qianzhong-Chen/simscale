#!/usr/bin/env bash
# OBSOLETE (2026-11-17): kept for the record only; do not run. See README.md.
echo "OBSOLETE: see README.md" >&2; exit 1
# After a pim Lambda run: instance -> us05 (rsync) -> S3 -> dgx01 /nfs_exp, verifying file counts and bytes at
# each hop. The final step (1999) is copied whole; the middle step (1000) without train_state (optimizer state).
# Then releases the instance's wait loop and tears the cluster down.
#   bash pull_ckpt.sh <run> <cluster>
set -euo pipefail
RUN=$1; CL=$2
CONFIG=pi05_yam_dish_pim_l_$RUN; EXP=pim_${RUN}_lambda_20261117
REM=/home/ubuntu/pim/ckpt/$CONFIG/$EXP
ST=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/ckpt_staging/$RUN
S3=s3://xdof-internal-research/david_chen/pi05_ckpt/policy_improve_20261117/$RUN
DGX=/nfs_exp/david_chen/policy_improve_20261117/$RUN
export AWS_PROFILE=EngineerAccess-266735817792
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/$RUN/pull.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
ssh $CL "test -f /home/ubuntu/pim/DONE" || { log "training not DONE on $CL"; exit 1; }
ssh $CL "ls $REM" | tee -a "$LOG"
mkdir -p "$ST"
rsync -a --exclude '1000/train_state/' $CL:$REM/ "$ST/"
rsync -a $CL:/home/ubuntu/pim/logs/ "$ST/logs/"
remote=$(ssh $CL "cd $REM && find . -type f -not -path './1000/train_state/*' | wc -l; find . -type f -not -path './1000/train_state/*' -printf '%s\n' | awk '{s+=\$1} END {print s}'" | tr '\n' ' ')
local=$(cd "$ST" && find . -type f -not -path './logs/*' | wc -l; cd "$ST" && find . -type f -not -path './logs/*' -printf '%s\n' | awk '{s+=$1} END {print s}')
local=$(echo $local | tr '\n' ' ')
log "instance->us05 remote(files bytes)=$remote us05=$local"
[[ "$(echo $remote)" == "$(echo $local)" ]] || { log "MISMATCH instance->us05"; exit 1; }
aws s3 sync --only-show-errors "$ST/" "$S3/"
s3=$(aws s3 ls --recursive "$S3/" | awk '{n++; s+=$3} END {print n, s}')
all=$(cd "$ST" && find . -type f | wc -l; cd "$ST" && find . -type f -printf '%s\n' | awk '{s+=$1} END {print s}')
all=$(echo $all)
log "us05->S3 us05(all files bytes)=$all s3=$s3"
[[ "$all" == "$s3" ]] || { log "MISMATCH us05->S3"; exit 1; }
ssh -o ConnectTimeout=60 xdof-dgx01 "env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u socks_proxy -u SOCKS_PROXY bash -c 'mkdir -p $DGX && ~/.local/bin/aws --profile EngineerAccess-266735817792 s3 sync --only-show-errors $S3/ $DGX/'" 2>/dev/null
dg=$(ssh -o ConnectTimeout=60 xdof-dgx01 "cd $DGX && find . -type f | wc -l; find . -type f -printf '%s\n' | awk '{s+=\$1} END {print s}'" | tr '\n' ' ')
log "S3->dgx01 s3=$s3 dgx01=$dg"
[[ "$(echo $dg)" == "$s3" ]] || { log "MISMATCH S3->dgx01"; exit 1; }
ssh $CL "touch /home/ubuntu/pim/RELEASE"
log "verified on S3 and dgx01; released $CL"
~/.local/bin/sky down -y "$CL" 2>&1 | tail -2 | tee -a "$LOG"
log "cluster $CL down"
