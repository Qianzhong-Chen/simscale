#!/usr/bin/env bash
# v4 dev gate (run only with the coordinator's GPU OK), through the GPU gate:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 8 pim-scenario-cap-v4dev -- \
#     src/mvp_dish/policy_improve/scenario/cap/run_v4_dev_gate.sh [tag=v4]
# 5 rollouts per scene (t1 seeds 102021-025 / 105021-025, unused so far), recorded into cap_{085952,091502}_v2/_dev/,
# then prints the gate numbers: verifier passes, export OK, both-arms-moving, hold p50, time-to-pass, cap ratio.
set -uo pipefail
TAG=${1:-v4}
CAP=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/miniforge3/envs/yam_lab/bin/python}
A=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario          # inputs (scene sets)
O=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario          # collected data (user rule, 2026-11-17)
eps() { for s in $(seq "$2" "$3"); do echo -n "$1__t1_s$s "; done; }
$CAP/run_cap.sh $O/cap_085952_v2/_dev t1dev5_$TAG $A/scenes/cap_t1_085952_v1 \
  "py:$CAP/frozen/$TAG/expert_085952.py:Cap085952" \
  "{\"debug_dir\": \"$O/cap_085952_v2/_dev/runs/t1dev5_$TAG/cap_debug\", \"tag_asset_defects\": [\"crate_width\", \"rim_pinch_twist\"]}" \
  1 30 -- $(eps 085952_579_512f016d 102021 102025)
$CAP/run_cap.sh $O/cap_091502_v2/_dev t1dev5_$TAG $A/scenes/cap_t1_091502_v1 \
  "py:$CAP/frozen/$TAG/expert_091502.py:Cap091502" \
  "{\"debug_dir\": \"$O/cap_091502_v2/_dev/runs/t1dev5_$TAG/cap_debug\", \"tag_asset_defects\": []}" \
  1 30 --max-envs 5 -- $(eps 091502_838_b7bdf76d 105021 105025)
for S in 085952 091502; do
  D=$O/cap_${S}_v2/_dev
  echo "== $S"
  $PY $CAP/summarize_run.py $D/runs/t1dev5_$TAG | tail -1
  $PY $CAP/cap_check.py $D | tail -1
  $PY $CAP/teleop_match.py $D | grep -E "hold|both_arms"
done
