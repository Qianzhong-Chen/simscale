#!/usr/bin/env bash
# OBSOLETE (2026-11-17): kept for the record only; do not run. See README.md.
echo "OBSOLETE: see README.md" >&2; exit 1
# Copy the raw sim episode sets from the workstation NFS (/nfs_us_2) to dgx01:/nfs_data (shared with dgx02).
# Only the task folder (episode_* dirs) plus the set's manifests are copied; _dev/, quarantine/, raw/, runs/ are not.
# Incremental: re-running only sends new or changed episodes. Never deletes on the destination.
set -euo pipefail
SRC=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve
DST=/nfs_data/david_chen/policy_improve_20261117/sim_raw
HOST=${HOST:-xdof-dgx01}
TASK=place_the_mixed_dishes_into_the_plastic_bin
SETS=${SETS:-"scenario/rs_vla_v1 scenario/cap_085952_v2 scenario/cap_091502_v2 object/objrs_v1"}
SSH="ssh -o ConnectTimeout=60 -o ServerAliveInterval=30"
for s in $SETS; do
  name=$(basename "$s")
  [ -d "$SRC/$s/$TASK" ] || { echo "skip $s (no task folder yet)"; continue; }
  $SSH "$HOST" "mkdir -p $DST/$name/$TASK"
  rsync -a --partial --timeout=300 -e "$SSH" \
    --include='episode_*/' --include='episode_*/**' --exclude='*' \
    "$SRC/$s/$TASK/" "$HOST:$DST/$name/$TASK/"
  for f in episodes.jsonl export_log.jsonl cap_manifest.json defect_tags.jsonl rs_yield.json collect_r0_ids.txt; do
    [ -f "$SRC/$s/$f" ] && rsync -a -e "$SSH" "$SRC/$s/$f" "$HOST:$DST/$name/$f"
  done
  echo "synced $s"
done
