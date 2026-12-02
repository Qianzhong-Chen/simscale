#!/usr/bin/env bash
# pim-object Isaac-only eval client of a SHARED pi05 10k policy server (gate v4; no server of its own).
# Runs eval_capped.py (eval_matched batching, PIM_MAX_ENVS envs per batch) on a scene set with the NEW baseline's
# instrument (probe runner snapshot, gripper collision v2, 2 substeps = 1/240 s, light contact log).
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 10 pim-object-<label> -- \
#     src/mvp_dish/policy_improve/object/client_eval.sh <run_name> <scene_set_dir> <port> <max_envs> <repeats> [scene ids...]
# Outputs: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/runs/<run_name>/
set -uo pipefail
RUN=${1:?run name}; SCENES=${2:?scene set}; PORT=${3:?shared server port}
export PIM_MAX_ENVS=${4:-12}; REP=${5:-1}
shift $(( $# < 5 ? $# : 5 )); SUBSET=("$@")
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)  # this checkout (portable)
BASE_RUN=/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/20261116/jam_matched_10k_27eps_5trials
export PIM_RUNNER=${PIM_RUNNER:-$BASE_RUN/runner_snapshot_run_probe.py}
export PROBE_SUBSTEPS=${PROBE_SUBSTEPS:-2} PROBE_LOG=${PROBE_LOG:-light}
export PROBE_ROBOT_USD=${PROBE_ROBOT_USD:-/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/serrated/yam_xdof_crankshaft_serrated_collision_v2.usd}
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/runs/$RUN
[[ -e "$OUT" ]] && { echo "$OUT exists; use a new run name"; exit 2; }
mkdir -p "$OUT"
stamp() { echo "$(date -Is) $*" | tee -a "$OUT/timing.log"; }
python3 - "$PORT" <<'EOF' || { stamp "shared server on port $1 not reachable"; exit 3; }
import socket, sys
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=5); s.close()
EOF
stamp "client of shared server :$PORT; commit $(git -C $REPO rev-parse --short HEAD); runner sha256 $(sha256sum "$PIM_RUNNER" | cut -c1-16); substeps $PROBE_SUBSTEPS; robot $PROBE_ROBOT_USD"
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sleep 10; done ) > "$OUT/gpu_mem.log" 2>&1 &
SAMPLER=$!; trap 'kill $SAMPLER 2>/dev/null' EXIT
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/yam_lab/bin/python $REPO/src/mvp_dish/policy_improve/object/eval_capped.py \
  --run-name "$OUT/eval" --repeats $REP ${SUBSET[@]:+--episodes "${SUBSET[@]}"} --port $PORT --scenes-dir "$SCENES" \
  > "$OUT/driver.log" 2>&1
rc=$?
for b in "$OUT"/eval/obj*/; do [[ -f "$b/summary_result.json" ]] || { stamp "MISSING summary_result.json in $b"; rc=6; }; done
stamp "end rc=$rc"
exit $rc
