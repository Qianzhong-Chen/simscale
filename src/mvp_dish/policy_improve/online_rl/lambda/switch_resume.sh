#!/usr/bin/env bash
# us05: switch a running Lambda online-RL run to a new trainer layout at its next eval checkpoint, same run dir.
# (user 2026-11-20: "Yes, switch at u10" = 2 runner processes x 32 envs per GPU instead of 1 x 64.)
#   1. wait until <run>/ckpt/expert_u<U>.safetensors is complete on the instance (eval row written, size stable);
#   2. sky cancel the training job; make sure no trainer / Isaac runner is left; DONE must not exist;
#   3. drop the partial u<U> rollout dir, push the online_rl/grpo code;
#   4. sky exec the same RUN_NAME resuming from that expert (--start-update U), --hours set so new updates still stop
#      at END_AT (the original 16 h cap; changing it needs the user's word).
#   CL=pim-orl RUN=<run> U=10 JOB=3 END_AT="2026-11-20 21:41:37" NEW_ARGS="--max-envs 32 --procs-per-gpu 2" \
#     bash switch_resume.sh
# Last line: SWITCHED job <id> hours <h> | FAILED <what>
set -uo pipefail
: "${CL:?}" "${RUN:?}" "${U:?}" "${JOB:?}" "${END_AT:?}" "${NEW_ARGS:?}"
SKY=~/.local/bin/sky
P=/home/david_chen/yamlab/src/mvp_dish/policy_improve/online_rl
R=/home/ubuntu/pim
RR=$R/runs/$RUN
CK=$RR/ckpt/expert_u$(printf %04d "$U").safetensors
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/lambda_logs/switch_$RUN.log
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
rsh() { ssh -o ConnectTimeout=30 -o BatchMode=yes "$CL" "$@"; }

log "waiting for $CK"
prev=""
while true; do
  cur=$(rsh "grep -c '\"tag\": \"eval_u$(printf %04d "$U")\"' $RR/metrics.jsonl 2>/dev/null; stat -c %s $CK 2>/dev/null" 2>/dev/null | tr '\n' ' ')
  # eval row present + checkpoint size unchanged over one poll (save_trainable runs right after the row is written)
  if [[ "$cur" =~ ^1\ [0-9]+\ $ && "$cur" == "$prev" ]]; then break; fi
  prev=$cur
  rsh "test -f $R/runs/$RUN.DONE" 2>/dev/null && { log "FAILED run already DONE before u$U"; exit 1; }
  sleep 30
done
log "checkpoint ready ($cur); cancel job $JOB"
$SKY cancel -y "$CL" "$JOB" 2>&1 | tail -2 | tee -a "$LOG"
for i in $(seq 1 20); do
  n=$(rsh "pgrep -fc '[t]rain_multi.py|[r]un_reset_policy_verifier.py' || true" 2>/dev/null)
  [[ "$n" == 0 ]] && break
  sleep 15
done
if [[ "$n" != 0 ]]; then
  log "leftover processes after cancel: killing by pid"
  rsh "pgrep -f '[t]rain_multi.py|[r]un_reset_policy_verifier.py' | xargs -r kill -TERM; sleep 20; \
       pgrep -f '[t]rain_multi.py|[r]un_reset_policy_verifier.py' | xargs -r kill -KILL" 2>/dev/null
  sleep 10
  n=$(rsh "pgrep -fc '[t]rain_multi.py|[r]un_reset_policy_verifier.py' || true" 2>/dev/null)
  [[ "$n" == 0 ]] || { log "FAILED $n processes still alive"; exit 1; }
fi
rsh "test -f $R/runs/$RUN.DONE" 2>/dev/null && { log "FAILED DONE marker appeared on cancel"; exit 1; }
rsh "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '" 2>/dev/null | tee -a "$LOG"; echo >> "$LOG"

rsh "rm -rf $RR/u$(printf %04d "$U")" 2>/dev/null
rsync -a "$P/grpo/"*.py "$CL:$R/yamlab/src/mvp_dish/policy_improve/online_rl/grpo/" \
  || { log "FAILED code push"; exit 1; }
rsh "cd $R/yamlab/src/mvp_dish/policy_improve/online_rl/grpo && grep -q procs-per-gpu train_multi.py && \
     $R/openpi/.venv/bin/python -m py_compile train_multi.py" 2>/dev/null || { log "FAILED code check on instance"; exit 1; }

H=$(python3 -c "import datetime as d,sys; e=d.datetime.strptime(sys.argv[1],'%Y-%m-%d %H:%M:%S'); print(round((e-d.datetime.now()).total_seconds()/3600-0.05,3))" "$END_AT")
ARGS="--updates 50 --hours $H $NEW_ARGS --start-update $U --init-expert $CK"
log "sky exec $RUN: $ARGS"
out=$($SKY exec -d "$CL" "$P/lambda/task.yaml" --env MODE=train --env RUN_NAME="$RUN" --env TRAIN_ARGS="$ARGS" 2>&1 \
      | grep -v -i "key\|token\|secret")
echo "$out" | tail -3 >> "$LOG"
jid=$(echo "$out" | sed -n 's/.*Job submitted, ID: \([0-9]*\).*/\1/p' | tail -1)
[[ -n "$jid" ]] || { log "FAILED sky exec (no job id)"; exit 1; }
# started = rank 0 logged the expert load (only a resume does) and a wave start after it
ok=0
for i in $(seq 1 60); do
  if rsh "sed -n '/loaded .* expert tensors/,\$p' $RR/rank0.log | grep -q 'wave start'" 2>/dev/null; then ok=1; break; fi
  sleep 15
done
rsh "grep 'loaded .* expert tensors' $RR/rank0.log | tail -1; tail -2 $RR/rank0.log" 2>/dev/null | tee -a "$LOG"
(( ok )) || { log "FAILED resumed job $jid not rolling out after 15 min"; exit 1; }
log "SWITCHED job $jid hours $H"
