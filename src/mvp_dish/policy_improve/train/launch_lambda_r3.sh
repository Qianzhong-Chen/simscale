#!/usr/bin/env bash
# Round-3 fine-tunes on one Lambda H100 cluster (alphanist/ft_round3_spec.md; user: "i think we can run all 3 arms,
# using lambda"). Arms run side by side, each pinned to its own GPUs; both stages of an arm run back to back in one
# job (make_sky_task_r3.py MODE=chain):
#   A: FT1 -> r3_a1 (real 50 / RS 25 / expert 25, 5k) -> r3_a2 (real 50 / expert 50, 5k)       2 GPUs, batch 32
#   B: FT1 -> r3_b1 (real 25 / RS 37.5 / expert 37.5, 5k) -> r3_b2 (real 25 / expert 75, 5k)   2 GPUs, batch 32
#   C: pi05_base -> r3_c (real 50 / RS 25 / expert 25, 10k of the base's 30k cosine)          4 GPUs, batch 128 or 96
# Transfers (user 2026-11-19): the dataset goes us05 NFS -> instance by rsync over ssh (no S3, no tar); weights come
# from S3 by presigned GETs signed on us05 (no credentials on the instance); checkpoints go back via S3 (finish_r3.sh).
# Mixing is by sampling weights (openpi DataConfig.sample_weights, d5dfbed), never repeated episodes.
# C first runs STEPS=20 smoke steps at batch 128 (FSDP 4); on OOM it runs at 96 (24/GPU, the 10k base's batch).
#   CL=pim-r3ab NGPU=4 ARMS="A B" bash launch_lambda_r3.sh
#   CL=pim-r3c  NGPU=4 ARMS="C"   bash launch_lambda_r3.sh
#   CL=pim-r3   NGPU=8 ARMS="A B C" bash launch_lambda_r3.sh      (A 0-1, B 2-3, C 4-7)
#   CL=pim-r3a  NGPU=2 ARMS="A"   bash launch_lambda_r3.sh        (fallback when only 2x H100 is offered)
# Prints INSTANCE_UP once the cluster is up (launch_watchdog.sh UP_MARK) and R3_SUBMITTED <arm> ... per job.
set -euo pipefail
: "${CL:?}" "${NGPU:?}" "${ARMS:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"  # frozen copies run from the log dir
W=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/train/openpi_d5dfbed_lambda_v4
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda_r3
DS=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/ft_20261119/lerobot/pim_20261120/r3_all
DSI=/home/ubuntu/pim/lerobot/pim_20261120/r3_all
BUCKET=xdof-internal-research
BASE_S3=david_chen/pi05_ckpt/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000
FT1_S3=david_chen/pi05_ckpt/policy_improve_20261119/ft1_real_rs/1999/params/
PI05_S3=david_chen/pi05_base/params/
SKY=~/.local/bin/sky
T=$L/task_r3_${CL}.yaml
export AWS_PROFILE=EngineerAccess-266735817792
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
has() { [[ " $ARMS " == *" $1 "* ]]; }
# lambda_r3/NO_S3 (2026-11-20 01:17: us05's AWS SSO token expired, no login without the user): weights by rsync from
# their verified /nfs_us copies, pi05_base (no NFS copy) from openpi's public GCS bucket, checked against the S3
# copy's count + bytes (params/: 20 files, 12441721931 B)
NO_S3=0; [[ -f $L/NO_S3 ]] && NO_S3=1
BASE_NFS=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
FT1_NFS=/nfs_us/david_chen/pi05_ckpt/policy_improve_20261119_ft1_real_rs/1999/params
PI05_S3_COUNT_BYTES="20 12441721931"
mkdir -p $L
# EXCLUDE_REGIONS=r1,r2: never launch there (2026-11-20: both us-south-2 4x H100s had GPUs 0-1 thermal-throttled)
~/miniforge3/envs/yam_lab/bin/python $P/make_sky_task_r3.py $T --gpus $NGPU --workdir $W ${EXCLUDE_REGIONS:+--exclude-regions $EXCLUDE_REGIONS}
cd /tmp
SKYPY=/home/david_chen/lab42/.venv/bin/python
live() {  # Lambda instances of this cluster that exist now (names start with "<cluster>-"); empty on API error
  (cd /tmp && timeout 60 $SKYPY -c "import sys; from sky.provision.lambda_cloud import lambda_utils; print(sum(1 for i in lambda_utils.LambdaCloudClient().list_instances() if (i.get('name') or '').startswith(sys.argv[1] + '-') and i.get('status') != 'terminated'))" "$CL" 2>/dev/null | tail -1)
}
echo "$(date '+%F %T') launch $CL H100:$NGPU arms [$ARMS] (noop; one pass over all regions per attempt)"
# No --retry-until-up: its retries stay in the region of the cluster's INIT record (2026-11-20: pim-r3a2/b2 retried
# us-east-1 18 times while Lambda said the 2x capacity was in us-southeast-1). One pass per attempt; after a failed
# pass an INIT record with no live Lambda instance is removed (sky down), so the next pass may pick any region.
for i in $(seq 1 ${LAUNCH_TRIES:-400}); do
  # line-buffered so every attempt shows in the log (launch_watchdog.sh treats a silent log as a stall)
  PYTHONUNBUFFERED=1 $SKY launch -y -c $CL $T --env MODE=noop 2>&1 | grep --line-buffered -v -i "key\|token\|secret" | tee $L/.attempt_$CL.txt && break
  # Lambda names the regions that have capacity; flag any that the task's region list (the catalog) lacks
  for r in $(grep -oE "Regions with capacity available: [a-z0-9, -]+" $L/.attempt_$CL.txt | sed 's/.*available: //' | tr ', ' '\n\n' | sort -u); do
    grep -q "infra: lambda/$r\$" $T || echo "$(date '+%F %T') CATALOG_MISSING $CL: Lambda reports H100:$NGPU capacity in $r, which is not in the task's region list"
  done
  n=$(live)
  if $SKY status $CL 2>/dev/null | grep -qw INIT && [[ "$n" == 0 ]]; then
    echo "$(date '+%F %T') attempt $i failed; INIT record with no live instance: sky down $CL"
    $SKY down -y $CL 2>&1 | grep -v -i "key\|token\|secret" | tail -1
  else
    echo "$(date '+%F %T') attempt $i failed (live instances: ${n:-?}; no INIT record left to remove)"
  fi
  [[ $i == ${LAUNCH_TRIES:-400} ]] && { echo "sky launch failed ${LAUNCH_TRIES:-400} times"; exit 1; }
  sleep 30
done
echo "$(date '+%F %T') INSTANCE_UP $CL"
$SKY autostop -y $CL -i ${AUTOSTOP_MIN:-120} --down 2>&1 | tail -1
ssh $CL "mkdir -p /home/ubuntu/pim/logs; rm -f /home/ubuntu/pim/HOLD_RELEASE; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; df -h /home/ubuntu | tail -1; nproc; free -g | head -2"
# autostop counts only sky jobs; the pulls/rsync below run over ssh: hold a sky job until the train jobs are submitted
$SKY exec -d $CL --name pim-hold "for i in \$(seq 1 360); do [ -f /home/ubuntu/pim/HOLD_RELEASE ] && break; sleep 30; done; echo hold released" 2>&1 | grep -v -i "key\|token\|secret" | tail -1
release_hold() { ssh -o ConnectTimeout=20 $CL "touch /home/ubuntu/pim/HOLD_RELEASE" 2>/dev/null || true; }
trap release_hold EXIT
trap 'release_hold; exit 143' TERM
scp -q $P/s3_get_download.py $P/dataloader_check.py $CL:/home/ubuntu/pim/
count_bytes() { echo "cd $1 && echo \$(find . -type f | wc -l) \$(find . -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}')"; }
pull() {  # pull <s3 prefix/> <instance dir>: presigned GETs, then count + bytes vs S3
  local pre=$1 dst=$2
  ~/openpi/.venv/bin/python $P/presign_get.py $BUCKET "$pre" --expires 7200 | ssh $CL "python3 /home/ubuntu/pim/s3_get_download.py $dst --workers 8" | tail -2
  local s3; s3=$(aws s3 ls --recursive "s3://$BUCKET/$pre" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
  local inst; inst=$(ssh $CL "$(count_bytes $dst)")
  echo "pull $pre -> $dst: s3=$s3 instance=$inst"
  [[ "$s3" == "$(echo $inst)" ]] || { echo "MISMATCH $pre"; exit 1; }
}
rs_pull() {  # rs_pull <us05 dir> <instance dir>: rsync over ssh, then count + bytes
  local src=$1 dst=$2
  ssh $CL "mkdir -p $dst"
  rsync -a --partial -e ssh $src/ $CL:$dst/
  local want got; want=$(bash -c "$(count_bytes $src)"); got=$(ssh $CL "$(count_bytes $dst)")
  echo "rsync $src -> $dst: us05=$want instance=$got"
  [[ "$want" == "$(echo $got)" ]] || { echo "MISMATCH rsync $src"; exit 1; }
}
if (( NO_S3 )); then
  echo "$(date '+%F %T') pull weights without S3 (NO_S3): rsync from /nfs_us, pi05_base from GCS"
  rs_pull $BASE_NFS/assets /home/ubuntu/pim/base_10000/assets
  if has A || has B; then rs_pull $FT1_NFS /home/ubuntu/pim/init_ft1/params; fi
  if has C; then
    got=$(ssh $CL "cd ~/sky_workdir && .venv/bin/python -c \"from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_base/params'))\" 2>/dev/null | tail -1")
    echo "pi05_base from GCS: $got"
    ssh $CL "mkdir -p /home/ubuntu/pim/pi05_base && rm -rf /home/ubuntu/pim/pi05_base/params && mv $got /home/ubuntu/pim/pi05_base/params"
    inst=$(ssh $CL "$(count_bytes /home/ubuntu/pim/pi05_base/params)")
    echo "pi05_base GCS: instance=$inst s3_copy=$PI05_S3_COUNT_BYTES"
    [[ "$(echo $inst)" == "$PI05_S3_COUNT_BYTES" ]] || { echo "MISMATCH pi05_base GCS vs S3 copy"; exit 1; }
  fi
else
  echo "$(date '+%F %T') pull weights from S3"
  pull $BASE_S3/assets/ /home/ubuntu/pim/base_10000/assets   # 10k norm stats (every arm)
  if has A || has B; then pull $FT1_S3 /home/ubuntu/pim/init_ft1/params; fi
  if has C; then pull $PI05_S3 /home/ubuntu/pim/pi05_base/params; fi
fi
echo "$(date '+%F %T') rsync dataset us05 NFS -> $CL:$DSI"
ssh $CL "mkdir -p $DSI"
rsync -a --partial -e ssh $DS/ $CL:$DSI/
want=$(bash -c "$(count_bytes $DS)"); got=$(ssh $CL "$(count_bytes $DSI)")
echo "rsync r3_all: us05=$want instance=$got"
[[ "$want" == "$(echo $got)" ]] || { echo "MISMATCH rsync r3_all"; exit 1; }
CFGS=""; has A && CFGS+=" r3_a1 r3_a2"; has B && CFGS+=" r3_b1 r3_b2"; has C && CFGS+=" r3_c"
for c in $CFGS; do
  echo "$(date '+%F %T') CPU dataloader check pi05_yam_dish_$c (empirical shares within 1 point)"
  ssh $CL "cd ~/sky_workdir && HF_LEROBOT_HOME=/home/ubuntu/pim/lerobot PIM_BASE_CKPT=/home/ubuntu/pim/base_10000 CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .venv/bin/python /home/ubuntu/pim/dataloader_check.py --config pi05_yam_dish_$c --batch-size 8 --batches 2 --out /home/ubuntu/pim/logs/dl_check_$c.json 2>&1 | grep '\"pass\"'"
  ssh $CL "grep -q '\"pass\": true' /home/ubuntu/pim/logs/dl_check_$c.json" || { echo "dataloader check FAILED $c"; exit 1; }
done
scp -q "$CL:/home/ubuntu/pim/logs/dl_check_*.json" $L/ 2>/dev/null || true
# release the hold before any GPU job: the train/smoke jobs keep autostop busy from here, and a GPU job must never
# queue behind the hold (jobs may wait <= 30 s for it to see HOLD_RELEASE)
release_hold
submit() {  # submit <arm> <k gpus> <cvd> <batch> <fsdp> <init0> <stages>
  echo "$(date '+%F %T') submit arm $1: gpus $3 batch $4 fsdp $5 init $6 stages [$7]"
  $SKY exec -d $CL $T --gpus H100:$2 --name r3-$1 --env MODE=chain --env ARM=$1 --env CVD=$3 --env BATCH=$4 --env FSDP=$5 \
    --env INIT0=$6 --env STAGES="$7" 2>&1 | grep -v -i "key\|token\|secret" | tail -2
  echo "R3_SUBMITTED $1 cvd=$3 batch=$4 $(date '+%F %T')"
}
# GPUs are handed out in arm order A (2), B (2), C (4): 8x A 0-1 B 2-3 C 4-7; 4x A 0-1 B 2-3 or C 0-3; 2x A or B 0-1
g=0; take() { CVD=$(seq -s, $g $(( g + $1 - 1 ))); g=$(( g + $1 )); }   # sets CVD (no subshell, so g advances)
need=0; has A && need=$((need + 2)); has B && need=$((need + 2)); has C && need=$((need + 4))
(( need <= NGPU )) || { echo "arms [$ARMS] need $need GPUs, cluster has $NGPU"; exit 1; }
if has A; then take 2; submit A 2 $CVD 32 2 /home/ubuntu/pim/init_ft1/params "pi05_yam_dish_r3_a1:r3_a1 pi05_yam_dish_r3_a2:r3_a2"; fi
if has B; then take 2; submit B 2 $CVD 32 2 /home/ubuntu/pim/init_ft1/params "pi05_yam_dish_r3_b1:r3_b1 pi05_yam_dish_r3_b2:r3_b2"; fi
if has C; then
  take 4; CC=$CVD
  CB=""
  for b in 128 96; do
    echo "$(date '+%F %T') C memory smoke: ${STEPS:-20} steps at batch $b, FSDP 4, GPUs $CC"
    out=$($SKY exec $CL $T --gpus H100:4 --name r3-c-smoke$b --env MODE=smoke --env ARM=C --env CVD=$CC --env BATCH=$b --env FSDP=4 \
      --env STEPS=${STEPS:-20} --env CONFIG=pi05_yam_dish_r3_c 2>&1 | grep -v -i "key\|token\|secret" | grep "SMOKE " | tail -1 || true)
    echo "$out"
    last=$((${STEPS:-20} - 1))
    # a throttled GPU (thermal/HW slowdown in > 2 samples) fails the cluster: no batch fallback, the instance is bad
    th=$(echo "$out" | sed -nE 's/.*thermal_samples=([0-9]+).*/\1/p')
    if [[ -n "$th" && "$th" -gt 2 ]]; then echo "GPU_THROTTLED $CL during the C smoke: $out"; exit 1; fi
    mt=$(echo "$out" | sed -nE 's/.*max_temp=([0-9]+).*/\1/p')
    if [[ -n "$mt" && "$mt" -gt 85 ]]; then echo "GPU_THROTTLED $CL during the C smoke: a GPU reached ${mt} C (> 85): $out"; exit 1; fi
    if [[ "$out" == *"rc=0 oom_lines=0"* && "$out" == *"Step $last:"* ]]; then CB=$b; break; fi
  done
  [[ -n "$CB" ]] || { echo "C smoke failed at batch 128 and 96"; exit 1; }
  echo "C_BATCH $CB" | tee $L/${CL}_c_batch.txt
  submit C 4 $CC $CB 4 /home/ubuntu/pim/pi05_base/params "pi05_yam_dish_r3_c:r3_c"
fi
echo "$(date '+%F %T') all arms submitted on $CL"
