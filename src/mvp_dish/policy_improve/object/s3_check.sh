#!/usr/bin/env bash
# pim-object S3 check: far-cup RS yield on generated single-object layouts + same-day reproduction of the 091502 cups.
# One pi05 10k server on port 8122 (durable openpi 30c9b45 export), then two eval_capped.py runs with the NEW baseline's
# instrument (probe runner snapshot, gripper collision v2, 2 substeps = 1/240 s, light contact log):
#   A) every generated far-cup scene of the set once (PIM_MAX_ENVS envs per batch, 45 s per 1-object scene),
#   B) the matched 091502 scene x REPEATS_091502 (120 s).
# Run through the GPU gate:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 16 pim-object-s3 -- \
#     src/mvp_dish/policy_improve/object/s3_check.sh <run_name> <scene_set_dir> [max_envs] [repeats_091502]
# Outputs: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/s3/<run_name>/{farcup,m091502}/
set -uo pipefail

RUN=${1:?run name}
SCENES=${2:?scene set dir}
export PIM_MAX_ENVS=${3:-15}
REP=${4:-5}
M091502=091502_838_b7bdf76d
PORT=8122
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)  # this checkout (portable)
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
CKPT=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
BASE_RUN=/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/20261116/jam_matched_10k_27eps_5trials
export PIM_RUNNER=$BASE_RUN/runner_snapshot_run_probe.py
export PROBE_SUBSTEPS=2 PROBE_LOG=light
export PROBE_ROBOT_USD=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/serrated/yam_xdof_crankshaft_serrated_collision_v2.usd
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/s3/$RUN
[[ -e "$OUT" ]] && { echo "$OUT exists; use a new run name"; exit 2; }
mkdir -p "$OUT"
stamp() { echo "$(date -Is) $*" | tee -a "$OUT/timing.log"; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader >> "$OUT/timing.log"; }
stamp "instrument runner=$PIM_RUNNER sha256=$(sha256sum "$PIM_RUNNER" | cut -c1-16) substeps=$PROBE_SUBSTEPS robot=$PROBE_ROBOT_USD"

cd "$REPO"
stamp "server start port $PORT"
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
  ~/openpi/.venv/bin/python src/mvp_dish/policy/vla/scripts/serve_batched_policy.py --port=$PORT \
  policy:checkpoint --policy.config=pi05_yam_delivery_variable_dish_full --policy.dir=$CKPT \
  > "$OUT/server.log" 2>&1 &
SERVER=$!
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sleep 10; done ) \
  > "$OUT/gpu_mem.log" 2>&1 &
SAMPLER=$!
cleanup() { kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; stamp "server stopped"; gpu
            kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null; }
trap cleanup EXIT
ready=0
for _ in $(seq 1 120); do
  if ! kill -0 "$SERVER" 2>/dev/null; then stamp "server died"; exit 3; fi
  if grep -q "Serving batched policy on" "$OUT/server.log"; then ready=1; break; fi
  sleep 5
done
[[ $ready == 1 ]] || { stamp "server not ready after 600 s"; exit 4; }
sleep 10; stamp "server ready"; gpu

PY=~/miniforge3/envs/yam_lab/bin/python
CAP=$REPO/src/mvp_dish/policy_improve/object/eval_capped.py
mapfile -t FAR < <(python3 -c "import json,sys; print('\n'.join(s for s,v in sorted(json.load(open(sys.argv[1]+'/index.json')).items()) if v.get('split')!='matched'))" "$SCENES")
stamp "A: far-cup ${#FAR[@]} scenes x1, $PIM_MAX_ENVS envs/batch"
OMNI_KIT_ACCEPT_EULA=YES $PY $CAP --run-name "$OUT/farcup" --repeats 1 --episodes "${FAR[@]}" \
  --port $PORT --scenes-dir "$SCENES" > "$OUT/farcup_driver.log" 2>&1
stamp "A end rc=$?"; gpu
stamp "B: $M091502 x$REP"
OMNI_KIT_ACCEPT_EULA=YES $PY $CAP --run-name "$OUT/m091502" --repeats $REP --episodes $M091502 \
  --port $PORT --scenes-dir "$SCENES" > "$OUT/m091502_driver.log" 2>&1
stamp "B end rc=$?"
rc=0
for b in "$OUT"/farcup/obj*/ "$OUT"/m091502/obj*/; do
  [[ -f "$b/summary_result.json" ]] || { stamp "MISSING summary_result.json in $b"; rc=6; }
done
stamp "done rc=$rc"
exit $rc
