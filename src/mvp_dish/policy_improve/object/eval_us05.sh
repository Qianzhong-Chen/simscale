#!/usr/bin/env bash
# Sim eval of one pi05 checkpoint on the workstation (us05) RTX 5090 (pim-object). Same instrument and splits as
# dgx02/eval_dgx02.sh: record_runner --no-record (= the baseline probe runner), gripper collision v2, 1/240 s, light
# contact log, eval_matched time limits; Isaac Sim 5.1.0 / IsaacLab 0.54.3 (yam_lab).
# Run through the GPU gate (need 10 when using the shared 10k server on 8121, 18 with an own server):
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 10 pim-object-eval-10k -- \
#     src/mvp_dish/policy_improve/object/eval_us05.sh us05_10k_baseline shared [splits]
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 18 pim-object-eval-<run> -- \
#     src/mvp_dish/policy_improve/object/eval_us05.sh us05_<run> <checkpoint_dir> [splits]
#   <checkpoint_dir> = "shared": client of the shared 10k server ws://127.0.0.1:8121 (never stopped here);
#   otherwise an own server for <checkpoint_dir> on a free port 8130-8199 (never 8111/8121), stopped on exit.
# Splits (default e1,f7,f7h,obj): e1 E1 10x5 | f7 F7 t0 7x5 | f7h F7 held-out t1 35x1 | obj held-out objects 59x1.
# Output: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/eval/<run_name>/{<split>/,summary.json,timing.log}
set -uo pipefail
RUN=${1:?run name}; CKPT=${2:?checkpoint dir or shared}; SPLITS=${3:-e1,f7,f7h,obj}
CONFIG=${PIM_POLICY_CONFIG:-pi05_yam_delivery_variable_dish_full}
HERE=$(dirname "$(readlink -f "$0")")
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
A=/nfs_us_2/david_chen/yamlab_assets/mvp_dish
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/eval/$RUN
EXP=$A/policy_improve/openpi_30c9b45
CK10K=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
SPLITS_JSON=$A/policy_improve/splits/v1.json
MATCHED=$A/us_mix_dish_real/reset_scenes_sam3d_bins
F7H=$A/policy_improve/scenario/scenes/f7_heldout_eval_t1_v1
OBJSET=$A/policy_improve/object/scenes/objrs_eval_v2
[[ -e "$OUT" ]] && { echo "$OUT exists; use a new run name"; exit 2; }
mkdir -p "$OUT"
stamp() { echo "$(date -Is) $*" | tee -a "$OUT/timing.log"; }
COMMIT=$(git -C "$REPO" rev-parse HEAD); DIRTY=$(git -C "$REPO" status --porcelain -uno | wc -l)
SERVER=""
if [[ "$CKPT" == shared ]]; then
  PORT=8121; CKPT_REC=$CK10K
  python3 -c "import socket; socket.create_connection(('127.0.0.1', 8121), timeout=5).close()" \
    || { stamp "shared server 8121 not reachable"; exit 3; }
  stamp "client of shared 10k server :8121; commit $COMMIT (dirty files $DIRTY); splits $SPLITS"
else
  [[ -d "$CKPT/params" ]] || { stamp "no params/ in $CKPT"; exit 2; }
  CKPT_REC=$CKPT
  PORT=""; for p in $(seq 8130 8199); do ss -ltn | grep -q ":$p " || { PORT=$p; break; }; done
  [[ -n "$PORT" ]] || { stamp "no free port in 8130-8199"; exit 7; }
  stamp "own server :$PORT for $CKPT ($CONFIG); commit $COMMIT (dirty files $DIRTY); splits $SPLITS"
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
    ~/openpi/.venv/bin/python "$REPO/src/mvp_dish/policy/vla/scripts/serve_batched_policy.py" --port="$PORT" \
    policy:checkpoint --policy.config="$CONFIG" --policy.dir="$CKPT" > "$OUT/server.log" 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; stamp "server stopped"' EXIT
  for _ in $(seq 1 180); do
    kill -0 "$SERVER" 2>/dev/null || { stamp "server died (see server.log)"; exit 3; }
    grep -q "Serving batched policy on" "$OUT/server.log" && break
    sleep 5
  done
  grep -q "Serving batched policy on" "$OUT/server.log" || { stamp "server not ready after 15 min"; exit 4; }
  sleep 10; stamp "server ready"
fi
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sleep 30; done ) \
  > "$OUT/gpu_mem.log" 2>&1 &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null; [[ -n "$SERVER" ]] && { kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; stamp "server stopped"; }' EXIT
ids() { python3 -c "import json,sys; r=json.load(open('$SPLITS_JSON')); print(' '.join(r[sys.argv[1]]))" "$1"; }
keys() { python3 -c "import json,sys; print(' '.join(sorted(json.load(open(sys.argv[1]+'/index.json')))))" "$1"; }
rc=0
for split in ${SPLITS//,/ }; do
  case $split in
    e1)  SC=$MATCHED; EPS=$(ids E1); REP=5 ;;
    f7)  SC=$MATCHED; EPS=$(ids F7); REP=5 ;;
    f7h) SC=$F7H;     EPS=$(keys "$F7H"); REP=1 ;;
    obj) SC=$OBJSET;  EPS=$(keys "$OBJSET"); REP=1 ;;
    *) stamp "unknown split $split"; rc=2; continue ;;
  esac
  t0=$(date +%s); stamp "split $split start ($(wc -w <<<"$EPS") scenes x $REP)"
  ~/miniforge3/envs/yam_lab/bin/python "$REPO/src/mvp_dish/policy_improve/common/recorder/record_drive.py" \
    --record-dir "$OUT/$split" --scenes-dir "$SC" --episodes $EPS --repeats $REP --max-envs 14 --port "$PORT" \
    --no-record --run-name "$split" --policy-checkpoint "$CKPT_REC" --policy-config "$CONFIG" \
    > "$OUT/$split.driver.log" 2>&1 || rc=1
  stamp "split $split end after $(( $(date +%s) - t0 )) s"
done
python3 "$REPO/src/mvp_dish/policy_improve/object/dgx02/eval_summary.py" "$OUT" "$COMMIT" "$CKPT_REC" | tee -a "$OUT/timing.log"
stamp "end rc=$rc"
exit $rc
