#!/usr/bin/env bash
# NOTE (2026-11-17): obsolete for dgx02. dgx02 now runs the git checkout /data/david_chen/yamlab (scripts derive REPO from
# their location); this remap of a working-tree copy is kept only as the record of how yamlab_mvp_20261116 was made.
# Run ON dgx02 after rsync. Remaps workstation paths inside the dgx02 COPIES only (never the workstation repo,
# never /data/david_chen/yamlab):
#   code copy  /data/david_chen/yamlab_mvp_20261116          (src/, yamlab/, scripts/ text files)
#   asset copy /nfs_data/david_chen/yamlab_assets_mvp_20261116 (text files: json/usda/md/txt/yaml)
# Prefix map (documented in SNAPSHOT.md):
#   /nfs_us_2/david_chen/yamlab_assets -> /nfs_data/david_chen/yamlab_assets_mvp_20261116
#   /nfs_us_2/david_chen/yamlab_output -> /nfs_data/david_chen/yamlab_output_mvp_20261116   (dgx02 outputs; scp back)
#   /home/david_chen/yamlab            -> /data/david_chen/yamlab_mvp_20261116               (code copy only)
#   /nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k -> /nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k
#   eval_matched.py ISAAC_PY           -> /data/david_chen/envs/isaac62_test/bin/python
set -euo pipefail
CODE=/data/david_chen/yamlab_mvp_20261116
ASSETS=/nfs_data/david_chen/yamlab_assets_mvp_20261116
OUTS=/nfs_data/david_chen/yamlab_output_mvp_20261116
[[ "$CODE" != /data/david_chen/yamlab ]] || exit 9
mkdir -p "$OUTS"
SED=(-e 's#/nfs_us_2/david_chen/yamlab_assets#/nfs_data/david_chen/yamlab_assets_mvp_20261116#g'
     -e 's#/nfs_us_2/david_chen/yamlab_output#/nfs_data/david_chen/yamlab_output_mvp_20261116#g'
     -e 's#/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k#/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k#g')
n=0
while IFS= read -r -d '' f; do
  if grep -qI -e /nfs_us_2/david_chen/yamlab_ -e /nfs_us/david_chen/pi05_ckpt -e /home/david_chen/yamlab "$f"; then
    sed -i "${SED[@]}" -e 's#/home/david_chen/yamlab#/data/david_chen/yamlab_mvp_20261116#g' "$f"; n=$((n+1))
  fi
done < <(find "$CODE/src" "$CODE/yamlab" "$CODE/scripts" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.json' -o -name '*.yaml' -o -name '*.yml' -o -name '*.md' -o -name '*.txt' \) -print0)
sed -i 's#^ISAAC_PY = Path.home() / "miniforge3/envs/yam_lab/bin/python"#ISAAC_PY = Path("/data/david_chen/envs/isaac62_test/bin/python")  # dgx02 copy#' \
  "$CODE/src/mvp_dish/real2sim/us_mix_dish_real/eval_matched.py"
echo "code files remapped: $n"
m=0
while IFS= read -r -d '' f; do
  if grep -qI /nfs_us_2/david_chen/yamlab_ "$f"; then sed -i "${SED[@]}" "$f"; m=$((m+1)); fi
done < <(find "$ASSETS" -type f \( -name '*.json' -o -name '*.usda' -o -name '*.md' -o -name '*.txt' -o -name '*.yaml' \) -print0)
echo "asset text files remapped: $m"
echo "binary USDs still naming /nfs_us_2 (withdrawn cup/tumbler collision_v2 variants, unused):"
grep -rla /nfs_us_2 --include='*.usd' "$ASSETS" || true
