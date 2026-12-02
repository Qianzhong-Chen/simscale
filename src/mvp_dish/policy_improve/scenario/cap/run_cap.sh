#!/usr/bin/env bash
# CaP expert runs through the shared recorder driver (no policy server). Run through the GPU gate:
#   src/mvp_dish/policy_improve/common/gpu_gate.sh <gb> pim-scenario-cap -- \
#     src/mvp_dish/policy_improve/scenario/cap/run_cap.sh <record_dir> <run_name> <scenes_dir> <expert py:...> \
#       '<expert_args json>' <repeats> <time_per_object_s> [extra record_drive args...] -- [scene ids...]
# Dev smokes use --no-record (composite review video) under the NFS output root; collection records into
# /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap_<scene>_vN/ (collected data goes to yamlab_output, never yamlab_assets: user rule, 2026-11-17).
set -uo pipefail
REC=$1; RUN=$2; SET=$3; POL=$4; EARGS=$5; REP=$6; TPO=$7; shift 7
EXTRA=()
while [[ $# -gt 0 && $1 != "--" ]]; do EXTRA+=("$1"); shift; done
[[ ${1:-} == "--" ]] && shift
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
PY=${PY:-$HOME/miniforge3/envs/yam_lab/bin/python}
cd "$REPO"
mkdir -p "$REC"
echo "$(date -Is) start $RUN" >> "$REC/cap_runs.log"
"$PY" src/mvp_dish/policy_improve/common/recorder/record_drive.py \
  --record-dir "$REC" --scenes-dir "$SET" --run-name "$RUN" --policy "$POL" --expert-args "$EARGS" \
  --source CaP --repeats "$REP" --time-limit-per-object "$TPO" --max-envs 16 "${EXTRA[@]}" --episodes "$@"
rc=$?
echo "$(date -Is) end $RUN rc=$rc" >> "$REC/cap_runs.log"
exit $rc
