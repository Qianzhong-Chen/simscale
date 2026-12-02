#!/usr/bin/env bash
# One uncompressed tar per run dataset -> S3 dataset/policy_improve_20261119_tar/<run>/<run>.tar (+ <run>.manifest.txt
# with the dataset's file count and bytes). 2026-11-19: pulling FT3's 25,163 files one presigned GET at a time took
# > 60 min (per-file overhead), so the idle instance hit autostop; one tar pulls in about a minute.
#   bash tar_upload_us05.sh "<run> ..."
set -euo pipefail
R=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/ft_20261119
S3=s3://xdof-internal-research/david_chen/dataset/policy_improve_20261119_tar
export AWS_PROFILE=EngineerAccess-266735817792
mkdir -p $R/tars
for run in $1; do
  d=$R/lerobot/pim_20261119/$run
  n=$(find $d -type f | wc -l); b=$(find $d -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')
  echo "$n $b" > $R/tars/$run.manifest.txt
  tar -cf $R/tars/$run.tar -C $R/lerobot/pim_20261119 $run
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY aws s3 cp --only-show-errors $R/tars/$run.tar $S3/$run/$run.tar
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY aws s3 cp --only-show-errors $R/tars/$run.manifest.txt $S3/$run/$run.manifest.txt
  l=$(stat -c %s $R/tars/$run.tar); s=$(aws s3 ls $S3/$run/$run.tar | awk '{print $3}')
  echo "$run tar: files=$n bytes=$b tar=$l s3=$s $([[ "$l" == "$s" ]] && echo OK || echo MISMATCH)"
  [[ "$l" == "$s" ]]
done
