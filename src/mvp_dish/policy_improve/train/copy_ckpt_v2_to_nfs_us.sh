#!/usr/bin/env bash
# Finished v2 checkpoint: dgx01 /nfs_exp -> S3 -> us05 /nfs_us (user: "after training done, all ckpt should move to
# /nfs_us"; "no optimizer needed, only ckpt (should be ~10g)"). Copies ONLY the final step's params/, assets/ and
# _CHECKPOINT_METADATA (+ logs/), as 1999/... and logs/ at both targets. Uploads run WITHOUT the proxy (about 4.5x faster).
# Verifies file count + bytes at each hop against the dgx01 source. Keeps the /nfs_exp copy. Deletes nothing.
#   bash copy_ckpt_v2_to_nfs_us.sh <name, e.g. object_real> <config> <exp>
set -euo pipefail
NAME=$1; CONFIG=$2; EXP=$3
TAG=${TAG:-policy_improve_20261117_v2}   # FT runs: TAG=policy_improve_20261119
O=/nfs_exp/david_chen/pi05_ckpt/$TAG/$NAME
C=$O/$CONFIG/$EXP
S3=s3://xdof-internal-research/david_chen/pi05_ckpt/$TAG/$NAME
DST=/nfs_us/david_chen/pi05_ckpt/${TAG}_$NAME
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/copy_${TAG}_$NAME.log
export AWS_PROFILE=EngineerAccess-266735817792
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
SSH="ssh -o ConnectTimeout=60 -o BatchMode=yes xdof-dgx01"
SEL="1999/params 1999/assets 1999/_CHECKPOINT_METADATA"
src=$($SSH "cd $C && a=\$(find $SEL -type f | wc -l); b=\$(find $SEL -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}'); cd $O && la=\$(ls -1 *.log *.json 2>/dev/null | wc -l); lb=\$(cat *.log *.json 2>/dev/null | wc -c); echo \$((a+la)) \$((b+lb))")
log "$NAME source (ckpt + top-level logs/json) files bytes = $src"
avail=$(df -BG --output=avail /nfs_us | tail -1 | tr -dc 0-9); log "/nfs_us free ${avail} GB"
# no proxy for uploads (lead's measurement: ~4.5x faster); final step only
$SSH "env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u socks_proxy -u SOCKS_PROXY bash -c 'A=~/.local/bin/aws; \$A --profile EngineerAccess-266735817792 s3 cp --only-show-errors $C/1999/_CHECKPOINT_METADATA $S3/1999/_CHECKPOINT_METADATA && \$A --profile EngineerAccess-266735817792 s3 sync --only-show-errors $C/1999/params/ $S3/1999/params/ && \$A --profile EngineerAccess-266735817792 s3 sync --only-show-errors $C/1999/assets/ $S3/1999/assets/ && cd $O && for f in *.log *.json; do \$A --profile EngineerAccess-266735817792 s3 cp --only-show-errors \$f $S3/logs/\$f; done'" 2>/dev/null || true
s3=$(aws s3 ls --recursive "$S3/" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
log "dgx01->S3 s3=$s3 $([[ "$s3" == "$src" ]] && echo OK || echo MISMATCH)"
[[ "$s3" == "$src" ]] || exit 1
mkdir -p "$DST"
aws s3 sync --only-show-errors "$S3/" "$DST/"
us=$(cd "$DST" && echo "$(find . -type f | wc -l) $(find . -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')")
log "S3->/nfs_us $DST files bytes = $us $([[ "$us" == "$src" ]] && echo OK || echo MISMATCH)"
[[ "$us" == "$src" ]]
