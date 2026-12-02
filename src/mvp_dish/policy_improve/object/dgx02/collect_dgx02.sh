#!/usr/bin/env bash
# Recorded VLA rejection-sampling collection ON dgx02 (pim-object, 2026-11-18). Same instrument as eval_dgx02.sh
# (record_runner, gripper collision v2, 2 substeps, light contact log, eval_matched time limits) with recording on:
# raw episodes + export of verifier passes (validator v3.1), first-frame bin guard v2 (abort + one retry), then
# scan_gate (detector v3) over the record dir.
#
#   bash collect_dgx02.sh <set_name> <part> <run_name> <scene_ids_file> [gpu_index]
#     set_name        scene set under object/scenes/ AND output folder under object/ (e.g. rs_combo_v1)
#     part            record dir under the output folder, one per GPU (one driver per record dir), e.g. gpu_a
#     run_name        runs/<run_name> inside the record dir (e.g. r0)
#     scene_ids_file  one scene id per line (a subset of the set's index.json)
#
# - One free GPU (no compute processes, < 500 MiB used), claimed in /data/david_chen/pim_gpu_claims.txt and released
#   on exit; refuses if 2 pim GPUs are claimed (hard cap). Never touches other GPUs or processes. No proxy.
# - Own policy server (pi05 10k, the jam baseline checkpoint) on a free port in 8130-8199 (never 8111); stopped on exit.
# - Runs from this git checkout (refuses tracked changes); the commit goes into timing.log and every plan.json.
# - Paths: /nfs_us_2 asset/output roots remapped to the dgx02 mirror / output root (remapped.py); the scene set must
#   be mirrored first (path-remapped copy under $MIRROR/mvp_dish/policy_improve/object/scenes/<set_name>).
# - The driver runs under `timeout` (PIM_COLLECT_TIMEOUT_S, default 8 h).
set -uo pipefail
SET=${1:?set name}; PART=${2:?part}; RUN=${3:?run name}; IDS=${4:?scene ids file}; GPU_ARG=${5:-}
HERE=$(dirname "$(readlink -f "$0")")
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
MIRROR=${PIM_DGX_MIRROR:-/nfs_data/david_chen/yamlab_assets_mvp_20261116}
OUTROOT=${PIM_DGX_OUTROOT:?set PIM_DGX_OUTROOT (dgx02 root standing in for /nfs_us_2/david_chen/yamlab_output)}
CKPT=${PIM_CKPT:-/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000}
CONFIG=pi05_yam_delivery_variable_dish_full
TIMEOUT_S=${PIM_COLLECT_TIMEOUT_S:-28800}
MAX_ENVS=${PIM_MAX_ENVS:-14}
CLAIMS=/data/david_chen/pim_gpu_claims.txt
ISAAC_PY=/data/david_chen/envs/yam_lab/bin/python
OPENPI_PY=/data/david_chen/projects/openpi/.venv/bin/python
EXP=$MIRROR/mvp_dish/policy_improve/openpi_30c9b45
SC=$MIRROR/mvp_dish/policy_improve/object/scenes/$SET
REC=$OUTROOT/mvp_dish/policy_improve/object/$SET/$PART
[[ -f "$SC/index.json" ]] || { echo "no mirrored scene set $SC"; exit 2; }
[[ -s "$IDS" ]] || { echo "empty scene id file $IDS"; exit 2; }
[[ -d "$CKPT" ]] || { echo "no checkpoint dir $CKPT"; exit 2; }
[[ -e "$REC/runs/$RUN" ]] && { echo "$REC/runs/$RUN exists; use a new run name"; exit 2; }
[[ -z "$(git -C "$REPO" status --porcelain -uno)" ]] || { echo "tracked changes in $REPO; run from a clean commit"; exit 2; }
for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY socks_proxy SOCKS_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY; do unset "$v"; done

live_claims() { [[ -f $CLAIMS ]] || { echo 0; return; }; while read -r _ _ _ pid; do kill -0 "$pid" 2>/dev/null && echo x; done < "$CLAIMS" | wc -l; }
pick_gpu() {  # a GPU with no compute processes, < 500 MiB used, not claimed
  local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid used; do
    if [[ $used -lt 500 ]] && ! grep -q "$uuid" <<<"$busy" && ! grep -qE "^[^ ]+ $idx " "$CLAIMS" 2>/dev/null; then
      echo "$idx"; break; fi
  done
}
[[ $(live_claims) -lt 2 ]] || { echo "2 pim GPUs already claimed on dgx02 (hard cap); not starting"; exit 7; }
GPU=${GPU_ARG:-$(pick_gpu)}
[[ -n "$GPU" ]] || { echo "no free GPU on dgx02 (all have processes or memory in use); not starting"; exit 7; }
PORT=""; for p in $(seq 8130 8199); do ss -ltn | grep -q ":$p " || { PORT=$p; break; }; done
[[ -n "$PORT" ]] || { echo "no free port in 8130-8199"; exit 7; }

mkdir -p "$REC/runs"
LOGD=$REC/runs/${RUN}_dgx02; mkdir -p "$LOGD"
stamp() { echo "$(date -Is) $*" | tee -a "$LOGD/timing.log"; }
echo "$(date -Is) $GPU pim-object $$" >> "$CLAIMS"
release() { sed -i "/ $GPU pim-object $$\$/d" "$CLAIMS"; }
export CUDA_VISIBLE_DEVICES=$GPU
COMMIT=$(git -C "$REPO" rev-parse HEAD)
stamp "claimed GPU $GPU, port $PORT; commit $COMMIT; ckpt $CKPT; set $SET part $PART run $RUN; $(wc -l < "$IDS") scenes"

source /data/david_chen/envs/openpi-env.sh
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
  "$OPENPI_PY" "$REPO/src/mvp_dish/policy/vla/scripts/serve_batched_policy.py" \
  --port="$PORT" policy:checkpoint --policy.config="$CONFIG" --policy.dir="$CKPT" > "$LOGD/server.log" 2>&1 &
SERVER=$!
cleanup() { kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; stamp "server stopped"; release; }
trap cleanup EXIT
for _ in $(seq 1 180); do
  kill -0 "$SERVER" 2>/dev/null || { stamp "server died (see server.log)"; exit 3; }
  grep -q "Serving batched policy on" "$LOGD/server.log" && break
  sleep 5
done
grep -q "Serving batched policy on" "$LOGD/server.log" || { stamp "server not ready after 15 min"; exit 4; }
sleep 10; stamp "server ready"

export PIM_PATH_MAP="/nfs_us_2/david_chen/yamlab_assets=$MIRROR,/nfs_us_2/david_chen/yamlab_output=$OUTROOT"
export PIM_REMAP_PYTHON=$ISAAC_PY PIM_CHILD_PY=$HERE/pyremap OMNI_KIT_ACCEPT_EULA=YES
export PROBE_SUBSTEPS=2 PROBE_LOG=light
export PROBE_ROBOT_USD=$MIRROR/mvp_dish/robots/serrated/yam_xdof_crankshaft_serrated_collision_v2.usd
export PYTHONPATH=$EXP/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}
export PATH=$(dirname "$ISAAC_PY"):$PATH  # ffmpeg for the recorder
t0=$(date +%s)
# shellcheck disable=SC2046
timeout "$TIMEOUT_S" "$HERE/pyremap" "$REPO/src/mvp_dish/policy_improve/common/recorder/record_drive.py" \
  --record-dir "$REC" --scenes-dir "$SC" --episodes $(cat "$IDS") --repeats 1 --max-envs "$MAX_ENVS" --port "$PORT" \
  --source RS --write all --export --run-name "$RUN" --policy-checkpoint "$CKPT" --policy-config "$CONFIG" \
  > "$LOGD/driver.log" 2>&1
rc=$?
stamp "driver end rc=$rc after $(( $(date +%s) - t0 )) s ($( [[ $rc == 124 ]] && echo TIMEOUT || echo done))"
"$ISAAC_PY" "$REPO/src/mvp_dish/policy_improve/common/scan_gate.py" "$REC" --report "$LOGD/scan_gate.json" \
  > "$LOGD/scan_gate.log" 2>&1
sg=$?
stamp "scan_gate exit $sg ($(head -c 300 "$LOGD/scan_gate.log"))"
# exit: 20 + scan_gate exit (20 PASS, 21 FAIL = flagged episodes, 22 WARN) after a clean driver run; 10 driver failure;
# 124 driver timeout; 2/3/4 setup errors (args, server died, server not ready); 7 no free GPU / cap reached
[[ $rc == 0 ]] || exit $(( rc == 124 ? 124 : 10 ))
exit $(( 20 + sg ))
