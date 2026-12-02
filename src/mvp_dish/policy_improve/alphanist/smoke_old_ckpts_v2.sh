#!/usr/bin/env bash
# pim-alphanist planning smoke: matched-sim --smoke (27 scenes x 1 env, 3 s, SAM 3D bins) for the
# real-only 10k checkpoint and the two 1026 AlphaNIST sim fine-tunes, one after another.
# Run it through the GPU gate from the yamlab root:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 19 pim-alphanist-smoke -- \
#     bash src/mvp_dish/policy_improve/alphanist/smoke_old_ckpts.sh [tag ...]
# Each run starts its own policy server on port 8123 (microbatch 4) and stops it before the next one.
# v2: the 27 scenes run as two halves (smoke_a, smoke_b) so server + Isaac fit next to the other GPU users.
set -uo pipefail
ROOT=/home/david_chen/yamlab
EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
CK=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/alphanist/smoke
SCENES=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins
PORT=8123
STAMP=$(date +%Y%m%d_%H%M%S)
declare -A CONFIG=([real10k]=pi05_yam_delivery_variable_dish_full
                   [sim_mix]=pi05_yam_variable_dishes_mix_full
                   [sim_only]=pim_alphanist_sim_only_serve)
declare -A DIR=([real10k]=$CK/10000 [sim_mix]=$CK/1026_dish_sim_mix_10k/9999 [sim_only]=$CK/1026_dish_sim_only_10k/9999)
TAGS=("$@"); [[ ${#TAGS[@]} -eq 0 ]] && TAGS=(real10k sim_mix sim_only)
cd "$ROOT"
mapfile -t EPS < <(~/miniforge3/envs/yam_lab/bin/python -c "import json;print('\\n'.join(sorted(json.load(open('$SCENES/index.json')))))")
mkdir -p "$OUT"

for tag in "${TAGS[@]}"; do
  run="$OUT/${STAMP}_${tag}"
  mkdir -p "$run"
  printf '{"tag": "%s", "config": "%s", "checkpoint": "%s", "port": %s, "scenes_dir": "%s", "mode": "smoke"}\n' \
    "$tag" "${CONFIG[$tag]}" "${DIR[$tag]}" "$PORT" "$SCENES" > "$run/checkpoint.json"
  echo "$(date -Is) serve $tag" | tee -a "$OUT/${STAMP}.log"
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
  OPENPI_SCRIPTS=$EXP/scripts PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src \
    ~/openpi/.venv/bin/python src/mvp_dish/policy_improve/alphanist/serve_ckpt.py \
      --port "$PORT" --microbatch-size 4 policy:checkpoint --policy.config "${CONFIG[$tag]}" --policy.dir "${DIR[$tag]}" \
      > "$run/server.log" 2>&1 &
  server=$!
  ready=0
  for _ in $(seq 1 120); do
    if ! kill -0 "$server" 2>/dev/null; then break; fi
    if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then ready=1; break; fi
    sleep 5
  done
  if [[ $ready -eq 1 ]]; then
    echo "$(date -Is) eval $tag" | tee -a "$OUT/${STAMP}.log"
    # eval_matched joins --run-name onto its output root; an absolute path keeps the run in this folder.
    for half in a b; do
      if [[ $half == a ]]; then eps=("${EPS[@]:0:14}"); else eps=("${EPS[@]:14}"); fi
      ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/real2sim/us_mix_dish_real/eval_matched.py \
        --run-name "$run/half_$half" --smoke --scenes-dir "$SCENES" --port "$PORT" --episodes "${eps[@]}" >> "$OUT/${STAMP}.log" 2>&1
      [[ -f "$run/half_$half/smoke/summary_result.json" ]] && echo "$(date -Is) ok $tag $half" | tee -a "$OUT/${STAMP}.log" \
        || echo "$(date -Is) NO summary_result.json for $tag $half" | tee -a "$OUT/${STAMP}.log"
    done
  else
    echo "$(date -Is) server for $tag did not come up; see $run/server.log" | tee -a "$OUT/${STAMP}.log"
  fi
  kill "$server" 2>/dev/null; wait "$server" 2>/dev/null
  # make sure nothing is left listening on our port before the next checkpoint
  for _ in $(seq 1 12); do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null || break; sleep 5; done
done
echo "$(date -Is) done" | tee -a "$OUT/${STAMP}.log"
