#!/usr/bin/env bash
# pim-scenario: resume VLA RS recording (091218, 092040 batches of rs_t1_vla5_v1), then 8 extra 085155 variants.
# Client of the shared 10k server on 8121. Run through the gate (need 10).
set -uo pipefail
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
cd "$REPO"
PY=~/miniforge3/envs/yam_lab/bin/python
REC=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/rs_vla_v1  # collected data: yamlab_output (user rule, 2026-11-17)
SC=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario/scenes
$PY src/mvp_dish/policy_improve/common/recorder/record_drive.py --record-dir $REC --scenes-dir $SC/rs_t1_vla5_v1 \
  --repeats 1 --max-envs 15 --port 8121 --source RS --write all --export --run-name rs_vla_v1
$PY src/mvp_dish/policy_improve/common/recorder/record_drive.py --record-dir $REC --scenes-dir $SC/rs_t1_085155_extra_v1 \
  --repeats 1 --max-envs 15 --port 8121 --source RS --write all --export --run-name rs_vla_v1_extra085155
$PY src/mvp_dish/policy_improve/scenario/tag_asset_defects.py $REC
