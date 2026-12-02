#!/usr/bin/env bash
# Round-3 finisher for one Lambda cluster (launch_lambda_r3.sh). Per arm, in parallel:
#   wait for each checkpoint (A/B: each stage's final step; C: step 5000, then the final step), push params-only
#   (user: "no optimizer needed, only ckpt") to S3 by presigned PUTs signed on us05 (no credentials on the instance),
#   verify count + bytes, copy S3 -> /nfs_us/david_chen/pi05_ckpt/policy_improve_20261120_<name>/, verify, check every
#   param is finite, write runs/<name>_20261120/run.json; after the arm's last push touch RELEASE_<arm> (its job ends).
# When every arm has ended: `sky down` and confirm the cluster is gone. On an arm failure its logs are copied to
# lambda_r3/<cl>_fail_<arm>/ and the cluster is kept up FAIL_GRACE_MIN (20) min more after the last arm ends
# (touch lambda_r3/KEEP_<cl> to keep it longer).
# Lines for the session: CKPT_VERIFIED <name> ..., ARM_FAIL <arm> ..., STALL <run> ..., CLUSTER_DOWN <cl>.
#   CL=pim-r3ab ARMS="A B" bash finish_r3.sh        CL=pim-r3c ARMS=C bash finish_r3.sh
set -uo pipefail
: "${CL:?}" "${ARMS:?}"
P="${PIM_TRAIN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
L=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda_r3
TAG=policy_improve_20261120
BUCKET=xdof-internal-research
SKY=~/.local/bin/sky
STALL_MIN=${STALL_MIN:-30}; MAX_H=${MAX_H:-9}
export AWS_PROFILE=EngineerAccess-266735817792
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
LOG=$L/finish_${CL}.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
rsh() { ssh -o ConnectTimeout=30 -o ServerAliveInterval=30 $CL "$@"; }
count_bytes() { echo "cd $1 && echo \$(find $2 -type f | wc -l) \$(find $2 -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}')"; }

wait_ckpt() {  # wait_ckpt <cfg> <run> <step|final> <arm> -> prints the step; rc 1 on failure, 2 on stall/timeout
  local cfg=$1 run=$2 want=$3 arm=$4 exp=pim_${2}_lambda_20261120 t0 ratechk=0 min_rate=1.0; t0=$(date +%s)
  [[ $arm == C ]] && min_rate=0.4
  local ck=/home/ubuntu/pim/ckpt/$cfg/$exp
  while (( $(date +%s) - t0 < MAX_H * 3600 )); do
    local st; st=$(rsh "cd /home/ubuntu/pim; test -f FAIL_$run && echo FAIL; test -f DONE_$run && echo DONE \$(cut -d' ' -f1 DONE_$run);
      test -f $ck/$want/_CHECKPOINT_METADATA && echo STEPOK; f=logs/train_$run.log; test -f \$f && echo AGE \$(( (\$(date +%s) - \$(stat -c %Y \$f)) / 60 ));
      test -f \$f && grep -cE 'Traceback|RESOURCE_EXHAUSTED|loss=nan' \$f; true" 2>/dev/null | tr '\n' ' ' || true)
    # fail fast (pim 2026-11-20, after pim-r3c's GPUs 0-1 throttled at 87-92 C): over the last ~2 min of the arm's
    # health log, >= 12 thermal/HW-slowdown samples or >= 6 samples above 85 C, or a rate below MIN_RATE at step 100
    # (A/B 1.0 it/s, C 0.4 it/s): kill the arm's training, GPU_FAIL, and the cluster goes down without the grace wait
    local hv; hv=$(rsh "tail -n 96 /home/ubuntu/pim/logs/health_${arm}_chain.log 2>/dev/null | python3 -c \"import sys; r=[l.split(', ') for l in sys.stdin if l.count(', ')==3]; print(sum(1 for x in r if int(x[3],16) & 0x68), sum(1 for x in r if int(x[1]) > 85))\"" 2>/dev/null || echo "0 0")
    local nth nhot; read -r nth nhot <<< "$hv"
    local why=""
    [[ "${nth:-0}" =~ ^[0-9]+$ && "$nth" -ge 12 ]] && why="$nth thermal/HW-slowdown samples in ~2 min"
    [[ "${nhot:-0}" =~ ^[0-9]+$ && "$nhot" -ge 6 ]] && why="${why:+$why; }$nhot samples above 85 C in ~2 min"
    if [[ $ratechk == 0 ]]; then
      local rate; rate=$(rsh "tr '\\r' '\\n' < /home/ubuntu/pim/logs/train_$run.log 2>/dev/null | python3 -c \"
import re, sys
t = {}
for l in sys.stdin:
    m = re.match(r'(\\d\\d):(\\d\\d):(\\d\\d)\\.\\d+ .*Progress on: ([0-9.]+)(k?)it/', l)
    if m:
        n = float(m.group(4)) * (1000 if m.group(5) else 1)
        t.setdefault(int(n), int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))
a = [k for k in t if k >= 20]; b = [k for k in t if k >= 100]
if a and b:
    i, j = min(a), min(b)
    dt = (t[j] - t[i]) % 86400
    print(round((j - i) / dt, 3) if dt > 0 and j > i else 'na')
\"" 2>/dev/null || true)
      if [[ "$rate" =~ ^[0-9.]+$ ]]; then
        ratechk=1
        echo "$(date '+%F %T') RATE $CL arm $arm $run: $rate it/s over steps 20-100 (fail-fast below $min_rate)" >> "$LOG"
        python3 -c "import sys; sys.exit(0 if float('$rate') >= float('$min_rate') else 1)" || why="${why:+$why; }rate $rate it/s < $min_rate at step 100"
      fi
    fi
    if [[ -n "$why" ]]; then
      echo "$(date '+%F %T') GPU_FAIL $CL arm $arm ($run): $why; killing its training" >> "$LOG"
      rsh "pkill -f 'scripts/train.py pi05_yam_dish_${run%%_*}_$(echo ${run#*_} | cut -c1)' ; touch /home/ubuntu/pim/FAIL_$run" 2>/dev/null
      touch $L/GPUFAIL_$CL
      echo "GPU_FAIL [$why]" >&2; return 1
    fi
    if [[ "$st" == *FAIL* ]]; then echo "FAIL [$st]" >&2; return 1; fi
    if [[ $want == final && "$st" == *"DONE "* ]]; then echo "$st" | sed -E 's/.*DONE ([0-9]+).*/\1/'; return 0; fi
    if [[ $want != final && "$st" == *STEPOK* ]]; then echo $want; return 0; fi
    local nerr; nerr=$(echo "$st" | awk '{print $NF}')
    [[ "$st" == *AGE* && "${nerr:-0}" =~ ^[0-9]+$ && "${nerr:-0}" -gt 0 ]] && { echo "ERROR lines in train_$run.log [$st]" >&2; return 1; }
    local age; age=$(echo "$st" | sed -nE 's/.*AGE ([0-9]+).*/\1/p')
    [[ -n "$age" && "$age" -ge $STALL_MIN ]] && { echo "STALL train_$run.log silent ${age} min [$st]" >&2; return 2; }
    sleep 120
  done
  echo "TIMEOUT after ${MAX_H} h" >&2; return 2
}

push() {  # push <arm> <cfg> <run> <step> <name>
  local arm=$1 cfg=$2 run=$3 step=$4 name=$5 exp=pim_${3}_lambda_20261120
  local rem=/home/ubuntu/pim/ckpt/$cfg/$exp pre=david_chen/pi05_ckpt/$TAG/$name/
  local dst=/nfs_us/david_chen/pi05_ckpt/${TAG}_$name sel="$step/params $step/assets $step/_CHECKPOINT_METADATA logs"
  local plog=$L/push_$name.log
  # logs snapshot for this checkpoint (C's 5k push carries the log up to step 5000)
  rsh "rm -rf $rem/logs && mkdir -p $rem/logs && cd /home/ubuntu/pim && cp logs/train_$run.log $rem/logs/ && cp -t $rem/logs/ logs/dl_check_*.json logs/mem_${arm}_* START_$run 2>/dev/null; cp -t $rem/logs/ logs/smoke_${arm}_* DONE_$run 2>/dev/null; true"
  local inst s3 us s3url="s3://$BUCKET/$pre$step/"
  if [[ -f $L/NO_S3 ]]; then
    # AWS SSO expired (2026-11-20): instance -> /nfs_us by rsync over ssh; the S3 copy is uploaded from /nfs_us later
    log "$name: rsync $(rsh "cd $rem && find $sel -type f | wc -l") files ($cfg step $step) -> $dst (NO_S3)"
    mkdir -p "$dst/$step"
    local it
    for it in $sel; do rsync -a --partial -e ssh "$CL:$rem/$it" "$dst/$(dirname $it)/" >> "$plog" 2>&1 || { log "$name: rsync $it failed"; return 1; }; done
    inst=$(rsh "$(count_bytes $rem "$sel")")
    us=$(bash -c "$(count_bytes $dst .)")
    log "$name: instance->/nfs_us instance=$inst nfs_us=$us"
    [[ "$(echo $inst)" == "$us" ]] || { log "$name: MISMATCH instance->/nfs_us"; return 1; }
    s3url="pending: S3 upload from /nfs_us after the AWS re-login ($pre)"
  else
    scp -q $P/s3_put_upload.py $CL:/home/ubuntu/pim/s3_put_upload.py
    log "$name: upload $(rsh "cd $rem && find $sel -type f | wc -l") files ($cfg step $step) -> s3://$BUCKET/$pre"
    rsh "cd $rem && find $sel -type f | sort" | ~/openpi/.venv/bin/python $P/presign_put.py $BUCKET "$pre" --expires 7200 \
      | rsh "python3 /home/ubuntu/pim/s3_put_upload.py $rem --workers 8" >> "$plog" 2>&1
    inst=$(rsh "$(count_bytes $rem "$sel")")
    s3=$(aws s3 ls --recursive "s3://$BUCKET/$pre" | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')
    log "$name: instance->S3 instance=$inst s3=$s3"
    [[ "$(echo $inst)" == "$s3" ]] || { log "$name: MISMATCH instance->S3"; return 1; }
    mkdir -p "$dst"
    aws s3 sync --only-show-errors "s3://$BUCKET/$pre" "$dst/" >> "$plog" 2>&1
    us=$(bash -c "$(count_bytes $dst .)")
    log "$name: S3->/nfs_us $dst s3=$s3 nfs_us=$us"
    [[ "$s3" == "$us" ]] || { log "$name: MISMATCH S3->/nfs_us"; return 1; }
  fi
  local fin; fin=$(cd /tmp && JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= nice -n 10 ~/openpi/.venv/bin/python $P/check_params_finite.py $dst/$step/params 2>/dev/null | tail -1)
  log "$name: finite check $fin"
  [[ "$fin" == *"'pass': True"* ]] || { log "$name: params NOT finite"; return 1; }
  ~/miniforge3/envs/yam_lab/bin/python $P/write_run_json_r3.py --name $name --arm $arm --config $cfg --run $run --step $step \
    --cluster $CL --nfs "$dst/$step/" --s3 "$s3url" --c-batch-file $L/${CL}_c_batch.txt 2>&1 | tee -a "$LOG" | tail -1
  log "CKPT_VERIFIED $name $dst/$step/ (s3: $s3url)"
}

arm_loop() {  # arm_loop <arm>
  local arm=$1 items
  case $arm in
    A) items="pi05_yam_dish_r3_a1:r3_a1:final:r3_a1 pi05_yam_dish_r3_a2:r3_a2:final:r3_a2";;
    B) items="pi05_yam_dish_r3_b1:r3_b1:final:r3_b1 pi05_yam_dish_r3_b2:r3_b2:final:r3_b2";;
    C) items="pi05_yam_dish_r3_c:r3_c:5000:r3_c_5k pi05_yam_dish_r3_c:r3_c:final:r3_c_10k";;
  esac
  for it in $items; do
    IFS=: read -r cfg run want name <<< "$it"
    local step rc
    step=$(wait_ckpt $cfg $run $want $arm 2>> "$LOG"); rc=$?
    if (( rc != 0 )); then
      log "$([[ $rc == 2 ]] && echo STALL || echo ARM_FAIL) $arm at $name (see $LOG)"
      mkdir -p $L/${CL}_fail_$arm && scp -q -r "$CL:/home/ubuntu/pim/logs/*" $L/${CL}_fail_$arm/ 2>/dev/null
      return 1
    fi
    log "$name: checkpoint step $step ready on $CL"
    push $arm $cfg $run $step $name || { log "ARM_FAIL $arm: push $name failed"; return 1; }
  done
  rsh "touch /home/ubuntu/pim/RELEASE_$arm"
  log "arm $arm: all pushes verified; RELEASE_$arm"
}

log "finisher $CL arms [$ARMS] start"
pids=()
for a in $ARMS; do arm_loop $a & pids+=($!); done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
if (( fail )) && [[ -f $L/GPUFAIL_$CL ]]; then
  log "GPU fail-fast on $CL: no grace wait"
elif (( fail )); then
  log "an arm failed or stalled; cluster kept up ${FAIL_GRACE_MIN:-20} min (touch $L/KEEP_$CL to keep it)"
  sleep $(( ${FAIL_GRACE_MIN:-20} * 60 ))
  [[ -f $L/KEEP_$CL ]] && { log "KEEP_$CL present; $CL left up (autostop 120 min still applies)"; exit 1; }
fi
$SKY down -y $CL 2>&1 | grep -v -i "key\|token\|secret" | tail -1 | tee -a "$LOG"
echo "$(date '+%F %T') TEARDOWN $CL: finisher, arms [$ARMS] $( (( fail )) && echo "with a failure" || echo "all pushes verified")" >> $L/place.log
sleep 30
if $SKY status 2>/dev/null | grep -qw "$CL"; then log "WARNING: $CL still listed by sky status"; else log "CLUSTER_DOWN $CL"; fi
exit $fail
