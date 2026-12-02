#!/usr/bin/env bash
# One-command data build on dgx01 (CPU only, no GPU): manifests -> sim conversion (30c9b45 converter) -> merged
# per-run LeRobot datasets -> verification -> sim-vs-10k-norm-stats ranges -> CPU openpi dataloader checks.
#   bash build_all.sh <tag> [<lerobot home>]
# The final build uses tag "final" and home /nfs_data/david_chen/policy_improve_20261117/lerobot (what the launch
# script reads); a test build uses another tag and home. An existing run dataset is kept only if its manifest has
# exactly the same episodes as the new one; otherwise the build stops.
set -euo pipefail
TAG=${1:?tag}
R=/nfs_data/david_chen/policy_improve_20261117
HOME_LR=${2:-$R/lerobot_$TAG}
SIM=${SIM:-$R/sim_raw_s3}
REAL=/nfs_data/david_chen/lerobot/Qianzhong-Chen/1013_delivery_variable_dish
NS=/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json
RUNS=${RUNS:-"r3_combined r0_real r1_scenario r2_object"}
SIMLR=${SIMLR:-$R/lerobot_sim_$TAG}        # converted sim batches (incremental: already-converted episodes are skipped)
BATCH=${BATCH:-b0}                        # batch tag for this conversion
CONVERT_RUN=${CONVERT_RUN:-r3_combined}   # whose manifest's sim episodes to convert
CHECKS=${CHECKS:-checks/$TAG}
source /mnt/data/david_chen/openpi-env.sh
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu
cd $R
mkdir -p $CHECKS logs
N="nice -n 10"
$N python tools/make_manifests.py --sim-root $SIM --real-meta $REAL/meta --out manifests/$TAG ${YAMLAB_COMMIT:+--yamlab-commit $YAMLAB_COMMIT} > logs/build_${TAG}_manifests.log
$N python tools/convert_sim.py --manifest manifests/$TAG/manifest_$CONVERT_RUN.json --sim-root $SIM --out $SIMLR \
  --batch $BATCH --python "$(which python)" --converter /mnt/data/david_chen/openpi/scripts/yam_data/convert_yam_data.py --workers 8
$N python tools/sim_stats_vs_norm.py --manifest manifests/$TAG/manifest_$CONVERT_RUN.json --sim-root $SIM --norm-stats $NS \
  --out $CHECKS/sim_stats_vs_norm_$CONVERT_RUN.json > logs/build_${TAG}_stats.log
for run in $RUNS; do
  out=$HOME_LR/pim_20261117/$run
  if [[ -e $out ]]; then
    python - "$out/meta/pim_manifest.json" "manifests/$TAG/manifest_$run.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
key = lambda m: (m["real_episode_indices"], sorted((e["set"], e["episode"]) for e in m["sim_episodes"]))
sys.exit(0 if key(a) == key(b) else f"{sys.argv[1]} exists with different episodes; move it aside first")
PY
    echo "$run: existing dataset has identical episodes, kept"
  else
    $N python tools/merge_lerobot.py --manifest manifests/$TAG/manifest_$run.json --real-root $REAL \
      --sim-lerobot $SIMLR --sim-raw $SIM --out $out
  fi
  $N python tools/verify_dataset.py --root $out --real-root $REAL --sim-raw $SIM --out $CHECKS/verify_$run.json
  (cd /mnt/data/david_chen/openpi && HF_LEROBOT_HOME=$HOME_LR $N python $R/tools/dataloader_check.py \
     --config pi05_yam_dish_pim_$run --out $R/$CHECKS/dl_check_$run.json 2>&1 | grep '"pass"')
done
echo "build $TAG done"
