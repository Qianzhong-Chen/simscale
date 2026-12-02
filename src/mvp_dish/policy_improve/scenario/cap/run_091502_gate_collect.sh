#!/usr/bin/env bash
# 091502 CaP: dev gate (first 10 t1 variants, recorded into cap_091502_v1/_dev) and, only if >= 5/10 pass, the
# collection (t1 seeds 105010+ into cap_091502_v1/) until >= 10 verifier passes, in one GPU-gate slot.
#   src/mvp_dish/policy_improve/common/gpu_gate.sh 8 pim-scenario-cap-091502 -- \
#     src/mvp_dish/policy_improve/scenario/cap/run_091502_gate_collect.sh <frozen tag>
set -uo pipefail
TAG=${1:?frozen tag}
CAP=$(cd "$(dirname "$0")" && pwd)
POL="py:$CAP/frozen/$TAG/expert_091502.py:Cap091502"
SET=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario/scenes/cap_t1_091502_v1
REC=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap_091502_v1  # collected data: yamlab_output (user rule, 2026-11-17)
PY=${PY:-$HOME/miniforge3/envs/yam_lab/bin/python}
eps() { for s in $(seq "$1" "$2"); do echo -n "091502_838_b7bdf76d__t1_s$s "; done; }
npass() { $PY -c "
import json,glob,sys
n=0
for f in glob.glob(sys.argv[1]+'/runs/'+sys.argv[2]+'/*/summary_result.json'): n+=json.load(open(f))['verifier_counts']['pass']
print(n)" "$1" "$2"; }
# dev gate
$CAP/run_cap.sh $REC/_dev t1eval10_$TAG $SET "$POL" "{\"debug_dir\": \"$REC/_dev/runs/t1eval10_$TAG/cap_debug\"}" 1 30 \
  --max-envs 5 -- $(eps 105000 105009)
DEV=$(npass $REC/_dev t1eval10_$TAG)
echo "$(date -Is) dev gate $TAG: $DEV/10 pass" | tee -a $REC/_dev/cap_runs.log
[[ $DEV -ge 5 ]] || { echo "dev gate below 50%, no collection"; exit 3; }
# collection
TOT=0; START=105010; B=1
while [[ $TOT -lt 10 && $B -le 3 ]]; do
  N=$(( (10 - TOT) <= 5 ? (10 - TOT) + 1 : 8 ))
  END=$((START + N - 1))
  $CAP/run_cap.sh $REC collect_b${B}_$TAG $SET "$POL" \
    "{\"debug_dir\": \"$REC/runs/collect_b${B}_$TAG/cap_debug\", \"tag_asset_defects\": []}" 1 30 --max-envs 8 -- $(eps $START $END)
  TOT=$((TOT + $(npass $REC collect_b${B}_$TAG)))
  echo "$(date -Is) collect_b${B}_$TAG seeds $START-$END: total passes $TOT" | tee -a $REC/cap_runs.log
  START=$((END + 1)); B=$((B + 1))
done
