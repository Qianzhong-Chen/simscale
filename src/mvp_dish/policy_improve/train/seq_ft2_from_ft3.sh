#!/usr/bin/env bash
# Recipe change (user 2026-11-19): FT3 is step 7; step 8 = the FT2 data (ft2_real_expert, expert 1.007 h + real 1.023 h)
# with the same recipe, initialised from FT3's final step-1999 params on the same instance. Run name
# ft2_real_expert_from_ft3. After FT3's finish (KEEP_UP, SKIP_NFS) exits: submit step 8 -> copy FT3 S3 -> /nfs_us while
# it trains -> push step 8 params-only, verify, terminate the instance, /nfs_us verify.
set -uo pipefail
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda
CL=${CL:-pim-ft23}; FT3_FINISH_PID=${FT3_FINISH_PID:?}
TAG=policy_improve_20261119
OUT=ft2_real_expert_from_ft3
INIT=/home/ubuntu/pim/ckpt/pi05_yam_dish_ft3_real_rs_expert/pim_ft3_real_rs_expert_lambda_20261119/1999/params
say() { echo "$(date '+%F %T') CHAIN $*"; }
die() { say "FAIL $*"; exit 1; }
export AWS_PROFILE=EngineerAccess-266735817792
while kill -0 $FT3_FINISH_PID 2>/dev/null; do sleep 30; done
grep -q "S3 verified; /nfs_us copy left to the caller" $L/finish_ft3_on_$CL.log || die "FT3 finish did not verify (see $L/finish_ft3_on_$CL.log)"
say "FT3 PUSHED: $(grep -E 'instance->S3' /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/ft3_real_rs_expert/push.log | tail -1)"
STAGE=submit RUN=ft2_real_expert OUT=$OUT INIT=$INIT CL=$CL bash $P/seq_next_run.sh > $L/submit_${OUT}_on_$CL.log 2>&1 || die "$OUT submit (see $L/submit_${OUT}_on_$CL.log)"
say "$OUT SUBMITTED on $CL (init $INIT)"
nfs_copy() {  # nfs_copy <name>
  local S3=s3://xdof-internal-research/david_chen/pi05_ckpt/$TAG/$1 DST=/nfs_us/david_chen/pi05_ckpt/${TAG}_$1
  mkdir -p "$DST"; aws s3 sync --only-show-errors "$S3/" "$DST/"
  local s3 us; s3=$(aws s3 ls --recursive "$S3/" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
  us=$(cd "$DST" && echo "$(find . -type f | wc -l) $(find . -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')")
  echo "S3->/nfs_us $DST: s3=$s3 nfs_us=$us $([[ "$s3" == "$us" ]] && echo OK || echo MISMATCH)"; [[ "$s3" == "$us" ]]
}
if env -u http_proxy -u https_proxy bash -c "$(declare -f nfs_copy); TAG=$TAG; nfs_copy ft3_real_rs_expert" > $L/nfs_ft3.log 2>&1; then
  say "FT3 NFS VERIFIED $(tail -1 $L/nfs_ft3.log)"
else
  say "FAIL FT3 /nfs_us copy (see $L/nfs_ft3.log); step 8 keeps training"
fi
export CONFIG=pi05_yam_dish_ft2_real_expert
RUN=$OUT RUNID=$OUT CL=$CL NAME=$OUT TAG=$TAG EXPDATE=20261119 bash $P/finish_lambda_v2.sh > $L/finish_${OUT}_on_$CL.log 2>&1 || die "$OUT finish (see $L/finish_${OUT}_on_$CL.log)"
say "$OUT NFS VERIFIED + $CL down: $(grep -E 'S3->/nfs_us' $L/finish_${OUT}_on_$CL.log | tail -1)"
say "ALL DONE"
