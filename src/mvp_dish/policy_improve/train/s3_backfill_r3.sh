#!/usr/bin/env bash
# After the AWS re-login: copy the six round-3 checkpoints from /nfs_us to S3. They came back by rsync while us05's
# SSO was expired (lambda_r3/NO_S3, 2026-11-20). Verify count + bytes, and write the S3 path into each run.json.
# Params-only folders exactly as on /nfs_us (<step>/params, <step>/assets, <step>/_CHECKPOINT_METADATA, logs).
#   bash s3_backfill_r3.sh            (run on us05; the user does the SSO login first)
set -euo pipefail
export AWS_PROFILE=EngineerAccess-266735817792
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
RUNS=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda_r3/s3_backfill.log
aws sts get-caller-identity > /dev/null 2>&1 || { echo "AWS SSO not logged in; the user runs the login first"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
for name in r3_a1 r3_a2 r3_b1 r3_b2 r3_c_5k r3_c_10k; do
  src=/nfs_us/david_chen/pi05_ckpt/policy_improve_20261120_$name
  dst=s3://xdof-internal-research/david_chen/pi05_ckpt/policy_improve_20261120/$name
  step=$(ls $src | grep -E '^[0-9]+$')
  aws s3 sync --only-show-errors "$src/" "$dst/"
  us=$(cd $src && echo $(find . -type f | wc -l) $(find . -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}'))
  s3=$(aws s3 ls --recursive "$dst/" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
  log "$name: /nfs_us=$us s3=$s3 $([[ "$us" == "$s3" ]] && echo OK || echo MISMATCH)"
  [[ "$us" == "$s3" ]] || exit 1
  python3 - "$RUNS/${name}_20261120/run.json" "$dst/$step/" <<'EOF'
import json, sys
p, s3 = sys.argv[1], sys.argv[2]
d = json.load(open(p))
d["checkpoint"]["s3"] = s3
d["registry_entry"]["locations"]["s3"] = s3
json.dump(d, open(p, "w"), indent=1)
EOF
done
log "S3_BACKFILL_DONE all six round-3 checkpoints"
