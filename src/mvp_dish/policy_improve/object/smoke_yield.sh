#!/usr/bin/env bash
# pim-object RS-yield smoke (planning phase).
# Serves the pi05 10k dish checkpoint (durable openpi 30c9b45 export) on port 8122, renders a 3 s check of the
# first RENDER_N scenes of a generated object scene set (eval_matched.py --smoke), and only if every check
# rollout wrote result.json runs the whole set once (eval_capped.py = eval_matched.py --repeats 1 with
# PIM_MAX_ENVS envs per batch: 45 s per 1-object scene). Samples GPU memory every 10 s to gpu_mem.log.
# Stops the server on exit. Run it through the GPU gate (v2):
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 14 pim-object-smoke -- \
#     src/mvp_dish/policy_improve/object/smoke_yield.sh <run_name> <scene_set_dir> [render_n] [max_envs] [scene ids...]
# render_n 0 skips the render check; trailing scene ids restrict the yield run to those scenes.
# Outputs: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/smoke/<run_name>/{render,yield}/
set -uo pipefail

RUN=${1:?run name}
SCENES=${2:?scene set dir}
RENDER_N=${3:-6}
export PIM_MAX_ENVS=${4:-12}
shift $(( $# < 4 ? $# : 4 ))
SUBSET=("$@")
PORT=8122
# Instrument = the new baseline jam_matched_10k_27eps_5trials (driver_snapshot.py): probe runner snapshot, gripper
# collision v2, 2 physics substeps per 1/120 s step (= 1/240 s), light contact log. Override via the environment.
BASE_RUN=/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/20261116/jam_matched_10k_27eps_5trials
export PIM_RUNNER=${PIM_RUNNER:-$BASE_RUN/runner_snapshot_run_probe.py}
export PROBE_SUBSTEPS=${PROBE_SUBSTEPS:-2} PROBE_LOG=${PROBE_LOG:-light}
export PROBE_ROBOT_USD=${PROBE_ROBOT_USD:-/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/serrated/yam_xdof_crankshaft_serrated_collision_v2.usd}
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)  # this checkout (portable)
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
CKPT=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/smoke/$RUN
[[ -e "$OUT" ]] && { echo "$OUT exists; use a new run name"; exit 2; }
mkdir -p "$OUT"
stamp() { echo "$(date -Is) $*" | tee -a "$OUT/timing.log"; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader >> "$OUT/timing.log"; }

cd "$REPO"
stamp "instrument runner=$PIM_RUNNER substeps=$PROBE_SUBSTEPS log=$PROBE_LOG robot=$PROBE_ROBOT_USD sha256=$(sha256sum "$PIM_RUNNER" | cut -c1-16)"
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

cd "$REPO/src/mvp_dish/real2sim/us_mix_dish_real"
if (( RENDER_N > 0 )); then
  mapfile -t FIRST < <(python3 -c "import json,sys; print('\n'.join(sorted(json.load(open(sys.argv[1]+'/index.json')))[:int(sys.argv[2])]))" "$SCENES" "$RENDER_N")
  stamp "render check start (${#FIRST[@]} scenes, 3 s)"
  OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/yam_lab/bin/python eval_matched.py --run-name "$OUT/render" --smoke \
    --episodes "${FIRST[@]}" --port $PORT --scenes-dir "$SCENES" > "$OUT/render_driver.log" 2>&1
  rc=$?
  n=$(ls "$OUT"/render/smoke/episode_*/result.json 2>/dev/null | wc -l)
  stamp "render check end rc=$rc results=$n/${#FIRST[@]}"; gpu
  [[ $rc == 0 && $n == "${#FIRST[@]}" ]] || { stamp "render check failed; yield run skipped"; exit 5; }
fi

stamp "yield run start (max $PIM_MAX_ENVS envs per batch)"
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/yam_lab/bin/python "$REPO/src/mvp_dish/policy_improve/object/eval_capped.py" \
  --run-name "$OUT/yield" --repeats 1 ${SUBSET[@]:+--episodes "${SUBSET[@]}"} \
  --port $PORT --scenes-dir "$SCENES" > "$OUT/yield_driver.log" 2>&1
rc=$?
for b in "$OUT"/yield/obj*/; do
  [[ -f "$b/summary_result.json" ]] || { stamp "MISSING summary_result.json in $b"; rc=6; }
done
stamp "yield run end rc=$rc"
exit $rc
