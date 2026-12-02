#!/usr/bin/env bash
# Isaac-only recorder smokes; clients of the SHARED 10k server on ws://127.0.0.1:8121 (never starts a server).
#   gate_vla        : lead's format gate, 2 envs x 15 s, VLA, recorded        -> recorder_smoke_v1/gate_vla
#   expert_test     : HoldToggleExpert, 2 envs x 5 s, recorded                 -> recorder_smoke_v1/expert_test
#   overhead_record : 4 envs x 20 s, VLA, recorded (no review video)           -> recorder_smoke_v1/overhead_record
#   overhead_base   : same 4 scenes, --no-record (base runner behaviour)       -> output root .../overhead_base
# Run:  src/mvp_dish/policy_improve/common/gpu_gate.sh 8 pim-scenario-recorder-smoke -- \
#         src/mvp_dish/policy_improve/common/recorder/smoke_gpu.sh [gate|expert|overhead|all]
set -uo pipefail
WHAT=${1:-all}
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}  # this checkout's recorder dir (portable)
PY=~/miniforge3/envs/yam_lab/bin/python
SET=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario/scenes/probe_t1_083755_v1
DATA=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/recorder_smoke_v1  # collected data goes to yamlab_output (user rule, 2026-11-17)
OUT=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/recorder_smoke_v1
S=083755_665_2062feba__t1_s1100
mkdir -p "$OUT"
stamp() { echo "$(date -Is) $*" | tee -a "$OUT/timing.log"; }
drive() { stamp "start $*"; $PY "$HERE/record_drive.py" --port 8121 "$@"; local rc=$?; stamp "end rc=$rc"; return $rc; }
rc=0
if [[ $WHAT == gate || $WHAT == all ]]; then
  drive --record-dir "$DATA/gate_vla" --scenes-dir "$SET" --episodes ${S}00 ${S}01 --seconds 15 --run-name gate || rc=1
fi
if [[ $WHAT == expert || $WHAT == all ]]; then
  drive --record-dir "$DATA/expert_test" --scenes-dir "$SET" --episodes ${S}06 ${S}07 --seconds 5 --run-name expert \
    --policy "py:$HERE/test_expert.py:HoldToggleExpert" --expert-args '{"period_s": 2.0}' --no-export || rc=1
fi
if [[ $WHAT == overhead || $WHAT == all ]]; then
  drive --record-dir "$DATA/overhead_record" --scenes-dir "$SET" --episodes ${S}02 ${S}03 ${S}04 ${S}05 --seconds 20 \
    --run-name overhead || rc=1
  drive --record-dir "$OUT/overhead_base" --scenes-dir "$SET" --episodes ${S}02 ${S}03 ${S}04 ${S}05 --seconds 20 \
    --run-name overhead --no-record || rc=1
fi
exit $rc
