#!/usr/bin/env bash
# Sim eval of one pi05 checkpoint ON dgx02 (pim-object). Same instrument as the us05 5090 baseline
# jam_matched_10k_27eps_5trials: record_runner --no-record (= the probe runner snapshot), gripper collision v2,
# 2 substeps (1/240 s), light contact log, eval_matched time limits; Isaac Sim 5.1.0 / IsaacLab 0.54.3 (envs/yam_lab).
#
#   bash eval_dgx02.sh <run_name> <checkpoint_dir> [splits=e1,f7,obj] [gpu_index] [config]
#     e1  : E1 held-out matched scenes (splits v1.json), 10 x 5
#     f7  : F7 real-fail matched start states (t0; none is in any training manifest), 7 x 5
#     f7h : F7 held-out t1 variants scenario/scenes/f7_heldout_eval_t1_v1 (35, eval seeds 900000+), x 1
#     obj : held-out object scenes objrs_eval_v2 (59, seeds 900000+, near-copy free vs all training), x 1
#   Metrics per split: SR with Wilson 95% CI, time-to-pass (median, p90) over passes and censored (fails at limit).
#
# - Uses ONE free GPU (no compute processes, < 500 MiB), claimed in /data/david_chen/pim_gpu_claims.txt and released
#   on exit; refuses if 2 pim GPUs are already claimed (hard cap). Never touches other GPUs or processes.
# - Starts its own policy server for <checkpoint_dir> on a free port in 8130-8199 (never 8111), stops it on exit.
# - Host paths: the code is this git checkout; /nfs_us_2 asset/output roots are remapped at run time (remapped.py)
#   to the dgx02 mirror (sync_eval_assets.sh). Records the git commit per run.
# - Output: /nfs_data/david_chen/yamlab_output_mvp_20261116/policy_improve/eval/<run_name>/{e1,f7,obj}/ + summary.json
set -uo pipefail
RUN=${1:?run name}; CKPT=${2:?checkpoint dir}; SPLITS=${3:-e1,f7,f7h,obj}; GPU_ARG=${4:-}
CONFIG=${5:-pi05_yam_delivery_variable_dish_full}
HERE=$(dirname "$(readlink -f "$0")")
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
MIRROR=/nfs_data/david_chen/yamlab_assets_mvp_20261116
OUTROOT=/nfs_data/david_chen/yamlab_output_mvp_20261116
OUT=$OUTROOT/mvp_dish/policy_improve/eval/$RUN
CLAIMS=/data/david_chen/pim_gpu_claims.txt
ISAAC_PY=/data/david_chen/envs/yam_lab/bin/python
OPENPI_PY=/data/david_chen/projects/openpi/.venv/bin/python
EXP=$MIRROR/mvp_dish/policy_improve/openpi_30c9b45
SPLITS_JSON=$MIRROR/mvp_dish/policy_improve/splits/v1.json
MATCHED=$MIRROR/mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins
OBJSET=$MIRROR/mvp_dish/policy_improve/object/scenes/objrs_eval_v2
F7H=$MIRROR/mvp_dish/policy_improve/scenario/scenes/f7_heldout_eval_t1_v1
[[ -e "$OUT" ]] && { echo "$OUT exists; use a new run name"; exit 2; }
[[ -d "$CKPT" ]] || { echo "no checkpoint dir $CKPT"; exit 2; }

live_claims() { [[ -f $CLAIMS ]] || return 0; while read -r _ _ _ pid; do kill -0 "$pid" 2>/dev/null && echo x; done < "$CLAIMS" | wc -l; }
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

mkdir -p "$OUT"
stamp() { echo "$(date -Is) $*" | tee -a "$OUT/timing.log"; }
echo "$(date -Is) $GPU pim-object $$" >> "$CLAIMS"
release() { sed -i "/ $GPU pim-object $$\$/d" "$CLAIMS"; }
export CUDA_VISIBLE_DEVICES=$GPU
COMMIT=$(git -C "$REPO" rev-parse HEAD); DIRTY=$(git -C "$REPO" status --porcelain -uno | wc -l)
stamp "claimed GPU $GPU, port $PORT; commit $COMMIT (dirty files $DIRTY); ckpt $CKPT; config $CONFIG; splits $SPLITS"

source /data/david_chen/envs/openpi-env.sh
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
  "$OPENPI_PY" "$REPO/src/mvp_dish/policy/vla/scripts/serve_batched_policy.py" \
  --port="$PORT" policy:checkpoint --policy.config="$CONFIG" --policy.dir="$CKPT" > "$OUT/server.log" 2>&1 &
SERVER=$!
cleanup() { kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; stamp "server stopped"; release; }
trap cleanup EXIT
for _ in $(seq 1 180); do
  kill -0 "$SERVER" 2>/dev/null || { stamp "server died (see server.log)"; exit 3; }
  grep -q "Serving batched policy on" "$OUT/server.log" && break
  sleep 5
done
grep -q "Serving batched policy on" "$OUT/server.log" || { stamp "server not ready after 15 min"; exit 4; }
sleep 10; stamp "server ready"

export PIM_PATH_MAP="/nfs_us_2/david_chen/yamlab_assets=$MIRROR,/nfs_us_2/david_chen/yamlab_output=$OUTROOT"
export PIM_REMAP_PYTHON=$ISAAC_PY PIM_CHILD_PY=$HERE/pyremap OMNI_KIT_ACCEPT_EULA=YES
export PROBE_SUBSTEPS=2 PROBE_LOG=light
export PROBE_ROBOT_USD=$MIRROR/mvp_dish/robots/serrated/yam_xdof_crankshaft_serrated_collision_v2.usd
export PYTHONPATH=$EXP/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}
ids() { python3 -c "import json,sys; r=json.load(open('$SPLITS_JSON')); print(' '.join(r[sys.argv[1]]))" "$1"; }
rc=0
for split in ${SPLITS//,/ }; do
  case $split in
    e1)  SC=$MATCHED; EPS=$(ids E1); REP=5 ;;
    f7)  SC=$MATCHED; EPS=$(ids F7); REP=5 ;;
    f7h) SC=$F7H;     EPS=$(python3 -c "import json; print(' '.join(sorted(json.load(open('$F7H/index.json')))))"); REP=1 ;;
    obj) SC=$OBJSET;  EPS=$(python3 -c "import json; print(' '.join(sorted(json.load(open('$OBJSET/index.json')))))"); REP=1 ;;
    *) stamp "unknown split $split"; rc=2; continue ;;
  esac
  t0=$(date +%s); stamp "split $split start ($(wc -w <<<"$EPS") scenes x $REP)"
  "$HERE/pyremap" "$REPO/src/mvp_dish/policy_improve/common/recorder/record_drive.py" --record-dir "$OUT/$split" \
    --scenes-dir "$SC" --episodes $EPS --repeats $REP --max-envs 15 --port "$PORT" --no-record --run-name "$split" \
    --policy-checkpoint "$CKPT" --policy-config "$CONFIG" > "$OUT/$split.driver.log" 2>&1 || rc=1
  stamp "split $split end after $(( $(date +%s) - t0 )) s"
done
python3 "$HERE/eval_summary.py" "$OUT" "$COMMIT" "$CKPT"
stamp "end rc=$rc"
exit $rc
