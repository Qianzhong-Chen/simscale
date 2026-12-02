#!/usr/bin/env bash
# FT1-FT3 data build on us05 (user: all on Lambda, no dgx01): explicit-episode manifests -> 30c9b45 converter ->
# merge with the reconstructed real root (ft_20261119/real_root, byte-identical to the 10k training copy) -> verify ->
# sim ranges -> upload each run's dataset to S3 dataset/policy_improve_20261119/<run>/ and verify count + bytes.
# The CPU dataloader check runs on the Lambda instance (same env as training).
#   bash build_ft_us05.sh <tag> <spec.json> "<run> ..." [--upload]
set -euo pipefail
TAG=$1; SPEC=$2; RUNS=$3; UPLOAD=${4:-}
P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/ft_20261119  # shared sim-conversion cache + real_root
DSNS=${DSNS:-pim_20261119}   # dataset namespace under lerobot/ (round 3: DSNS=pim_20261120)
REAL=$R/real_root
PY=~/miniforge3/envs/yam_lab/bin/python
CPY=~/openpi/.venv/bin/python
CONV=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45/scripts/yam_data/convert_yam_data.py
NS=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json
S3=s3://xdof-internal-research/david_chen/dataset/policy_improve_20261119
mkdir -p $R/manifests $R/checks $R/logs $R/lerobot/$DSNS
cd /tmp
N="nice -n 10"
$N $PY $P/make_manifests_v2.py --spec $SPEC --sim-root $R --real-meta $REAL/meta --out $R/manifests/$TAG --yamlab-commit "$(git -C $P rev-parse HEAD)"
$PY - $R/manifests/$TAG <<'PY'
import glob, json, sys
d = sys.argv[1]; seen = {}
for f in sorted(glob.glob(f"{d}/manifest_*.json")):
    for e in json.load(open(f))["sim_episodes"]:
        seen[(e["set"], e["episode"])] = e
json.dump({"sim_episodes": list(seen.values())}, open(f"{d}/_union.json", "w"), indent=1)
print("union sim episodes:", len(seen))
PY
$N $PY $P/convert_sim.py --manifest $R/manifests/$TAG/_union.json --sim-root $R --out $R/lerobot_sim --batch $TAG --python $CPY --converter $CONV --workers 8
for run in $RUNS; do
  out=$R/lerobot/$DSNS/$run
  [[ -e $out ]] && { echo "$out exists; refusing to overwrite"; exit 1; }
  $N $PY $P/merge_lerobot.py --manifest $R/manifests/$TAG/manifest_$run.json --real-root $REAL --sim-lerobot $R/lerobot_sim --sim-raw $R --out $out
  $N $PY $P/verify_dataset.py --root $out --real-root $REAL --sim-raw $R --out $R/checks/verify_$run.json
  $N $PY $P/sim_stats_vs_norm.py --manifest $R/manifests/$TAG/manifest_$run.json --sim-root $R --norm-stats $NS --out $R/checks/sim_stats_vs_norm_$run.json > /dev/null
  if [[ "$UPLOAD" == --upload ]]; then
    export AWS_PROFILE=EngineerAccess-266735817792
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY aws s3 sync --only-show-errors $out/ $S3/$run/
    l="$(cd $out && echo $(find . -type f | wc -l) $(find . -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}'))"
    s="$(aws s3 ls --recursive $S3/$run/ | awk '{n++; s+=$3} END {printf "%d %.0f", n, s}')"
    echo "$run upload: us05=$l s3=$s $([[ "$l" == "$s" ]] && echo OK || echo MISMATCH)"
    [[ "$l" == "$s" ]]
  fi
done
echo "build $TAG done"
