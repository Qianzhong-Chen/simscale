#!/usr/bin/env bash
# v2 data build on dgx01 (CPU only): explicit-episode manifests -> convert the union of the runs' sim episodes
# (30c9b45 converter, incremental) -> per-run merged LeRobot datasets in lerobot_v2/<variant>/pim_20261117/<run>
# -> verify -> sim-vs-10k ranges -> CPU dataloader check with the l_ configs (same as the training configs).
#   YAMLAB_COMMIT=<sha> bash build_v2.sh <tag> <spec.json> <variant> "<run> <run> ..."
set -euo pipefail
TAG=$1; SPEC=$2; VAR=$3; RUNS=$4
R=${R:-/nfs_exp/david_chen/policy_improve_20261117_v2/data}   # user OK 2026-11-17: v2 data on /nfs_exp, this retrain only
T=$R/tools_v2
SIM=${SIM:-$R/sim_raw_s3}
REAL=/nfs_data/david_chen/lerobot/Qianzhong-Chen/1013_delivery_variable_dish
BASE=/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000
NS=$BASE/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json
HOME_LR=$R/lerobot_v2/$VAR
SIMLR=$R/lerobot_sim_v2
CHECKS=$R/checks/v2/$VAR
REPO_NS=${REPO_NS:-pim_20261117}          # FT runs: pim_20261119
CFG_PREFIX=${CFG_PREFIX:-pi05_yam_dish_pim_l_}   # FT runs: pi05_yam_dish_
source /mnt/data/david_chen/openpi-env.sh
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PIM_BASE_CKPT=$BASE
cd $R; mkdir -p $CHECKS logs manifests $HOME_LR/$REPO_NS
N="nice -n 10"
$N python $T/make_manifests_v2.py --spec $SPEC --sim-root $SIM --real-meta $REAL/meta --out manifests/$TAG ${YAMLAB_COMMIT:+--yamlab-commit $YAMLAB_COMMIT}
python - manifests/$TAG <<'PY'
import glob, json, sys
d = sys.argv[1]; seen = {}
for f in sorted(glob.glob(f"{d}/manifest_*.json")):
    for e in json.load(open(f))["sim_episodes"]:
        seen[(e["set"], e["episode"])] = e
json.dump({"sim_episodes": list(seen.values())}, open(f"{d}/_union.json", "w"), indent=1)
print("union sim episodes:", len(seen))
PY
$N python $T/convert_sim.py --manifest manifests/$TAG/_union.json --sim-root $SIM --out $SIMLR --batch $TAG \
  --python "$(which python)" --converter /mnt/data/david_chen/openpi/scripts/yam_data/convert_yam_data.py --workers 8
for run in $RUNS; do
  out=$HOME_LR/$REPO_NS/$run
  [[ -e $out ]] && { echo "$out exists; refusing to overwrite (move it aside first)"; exit 1; }
  $N python $T/merge_lerobot.py --manifest manifests/$TAG/manifest_$run.json --real-root $REAL --sim-lerobot $SIMLR --sim-raw $SIM --out $out
  $N python $T/verify_dataset.py --root $out --real-root $REAL --sim-raw $SIM --out $CHECKS/verify_$run.json
  $N python $T/sim_stats_vs_norm.py --manifest manifests/$TAG/manifest_$run.json --sim-root $SIM --norm-stats $NS --out $CHECKS/sim_stats_vs_norm_$run.json > /dev/null
  (cd /mnt/data/david_chen/openpi && HF_LEROBOT_HOME=$HOME_LR $N python $T/dataloader_check.py \
     --config $CFG_PREFIX$run --out $CHECKS/dl_check_$run.json 2>&1 | grep '"pass"')
done
echo "build $TAG ($VAR) done"
