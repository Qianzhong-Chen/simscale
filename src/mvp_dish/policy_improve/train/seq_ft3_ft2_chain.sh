#!/usr/bin/env bash
# FT3 then FT2 on ONE 2xH100 Lambda instance (user 2026-11-19: "you don't need to stop the instance between 2 and 3
# they use same resources"; pim: FT3 first on pim-ft3b). Waits for a valid us05 AWS login (never starts one), then:
# launch/adopt + pull + FT3 train (launch_watchdog.sh) -> FT2 dataset pull + dataloader check while FT3 trains ->
# FT3 params-only push + S3 verify (instance kept) -> FT2 train on the same instance -> FT3 S3 -> /nfs_us while FT2
# trains -> FT2 push + S3 verify + terminate + /nfs_us verify. Every stage line goes to stdout with a CHAIN marker.
set -uo pipefail
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda
CL=${CL:-pim-ft3b}
INIT_S3=david_chen/pi05_ckpt/policy_improve_20261119/ft1_real_rs/1999/params/
TAG=policy_improve_20261119
say() { echo "$(date '+%F %T') CHAIN $*"; }
die() { say "FAIL $*"; exit 1; }
export AWS_PROFILE=EngineerAccess-266735817792
until env -u http_proxy -u https_proxy aws sts get-caller-identity >/dev/null 2>&1; do sleep 60; done
say "aws login valid"
ts=$(date +%H%M)
cp $P/launch_watchdog.sh $L/launch_watchdog_chain_$ts.sh
PIM_TRAIN_DIR=$P RUN=ft3_real_rs_expert EXTRA_RUNS=ft2_real_expert CL=$CL INIT_S3=$INIT_S3 LOG=$L/watchdog_${CL}_$ts.log bash $L/launch_watchdog_chain_$ts.sh || die "FT3 launch (see $L/watchdog_${CL}_$ts.log)"
say "FT3 SUBMITTED on $CL"
STAGE=prep RUN=ft2_real_expert CL=$CL bash $P/seq_next_run.sh > $L/prep_ft2_on_$CL.log 2>&1 || die "FT2 prep (see $L/prep_ft2_on_$CL.log)"
say "FT2 dataset verified + dataloader check PASS on $CL"
export CONFIG=pi05_yam_dish_ft3_real_rs_expert
KEEP_UP=1 SKIP_NFS=1 RUN=ft3_real_rs_expert RUNID=ft3_real_rs_expert CL=$CL NAME=ft3_real_rs_expert TAG=$TAG EXPDATE=20261119 \
  bash $P/finish_lambda_v2.sh > $L/finish_ft3_on_$CL.log 2>&1 || die "FT3 finish (see $L/finish_ft3_on_$CL.log)"
say "FT3 PUSHED: $(grep -E 'instance->S3' /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/ft3_real_rs_expert/push.log | tail -1)"
STAGE=submit RUN=ft2_real_expert CL=$CL bash $P/seq_next_run.sh > $L/submit_ft2_on_$CL.log 2>&1 || die "FT2 submit (see $L/submit_ft2_on_$CL.log)"
say "FT2 SUBMITTED on $CL"
nfs_copy() {  # nfs_copy <name>
  local S3=s3://xdof-internal-research/david_chen/pi05_ckpt/$TAG/$1 DST=/nfs_us/david_chen/pi05_ckpt/${TAG}_$1
  mkdir -p "$DST"; aws s3 sync --only-show-errors "$S3/" "$DST/"
  local s3 us; s3=$(aws s3 ls --recursive "$S3/" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
  us=$(cd "$DST" && echo "$(find . -type f | wc -l) $(find . -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')")
  echo "S3->/nfs_us $DST: s3=$s3 nfs_us=$us $([[ "$s3" == "$us" ]] && echo OK || echo MISMATCH)"; [[ "$s3" == "$us" ]]
}
( env -u http_proxy -u https_proxy bash -c "$(declare -f nfs_copy); TAG=$TAG; nfs_copy ft3_real_rs_expert" > $L/nfs_ft3.log 2>&1 ) &
cpid=$!
export CONFIG=pi05_yam_dish_ft2_real_expert
RUN=ft2_real_expert RUNID=ft2_real_expert CL=$CL NAME=ft2_real_expert TAG=$TAG EXPDATE=20261119 \
  bash $P/finish_lambda_v2.sh > $L/finish_ft2_on_$CL.log 2>&1 || die "FT2 finish (see $L/finish_ft2_on_$CL.log)"
say "FT2 PUSHED + $CL down: $(grep -E 'S3->/nfs_us' $L/finish_ft2_on_$CL.log | tail -1)"
wait $cpid || die "FT3 /nfs_us copy (see $L/nfs_ft3.log)"
say "FT3 $(tail -1 $L/nfs_ft3.log)"
say "ALL DONE"
