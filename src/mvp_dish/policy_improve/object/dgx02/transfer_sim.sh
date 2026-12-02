#!/usr/bin/env bash
# Background transfer workstation (us05, /nfs_us_2) -> dgx cluster /nfs_data over the slow Tailscale DERP link
# (~0.1 MB/s, 2026-11-17). One rsync stream per set, --partial --append-verify --timeout=600, retried until it
# succeeds; per-set verification (file count + sha256 of the manifest files on both ends). Run under nohup:
#   nohup bash transfer_sim.sh <set> [<set> ...] >/dev/null 2>&1 &
# Sets:
#   eval_assets     dgx02 eval dependencies -> /nfs_data/david_chen/yamlab_assets_mvp_20261116/mvp_dish/ (then text
#                   JSON/USDA path remap on the copy only, /nfs_us_2/david_chen/yamlab_assets -> that mirror)
#   rs_vla_v1 cap_085952_v2 cap_091502_v2 objrs_v1
#                   exported episodes + manifests only (no raw/, _dev/, quarantine/, runs/, rejected_*)
#                   -> /nfs_data/david_chen/policy_improve_20261117/sim_raw/<set>/
#   f7_manifest     scenario/F7_episodes_manifest_v2.json -> sim_raw/F7_episodes_manifest_v2.json
# PIM_XFER_CHECKSUM="<set> ..." re-syncs those sets with --checksum (no --append-verify), e.g. a partial copy made by
# another tool before the set's metadata was rewritten.
# Log: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/dgx02/transfer.log
set -uo pipefail
HOST=${PIM_XFER_HOST:-xdof-dgx02}
A=/nfs_us_2/david_chen/yamlab_assets/mvp_dish
P=$A/policy_improve
# Collected sim sets live under yamlab_output (user rule 2026-11-17); fall back to yamlab_assets for a set not moved yet.
PO=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve
pick() { [[ -e "$PO/$1" ]] && echo "$PO/$1" || echo "$P/$1"; }
MIRROR=/nfs_data/david_chen/yamlab_assets_mvp_20261116
SIMRAW=/nfs_data/david_chen/policy_improve_20261117/sim_raw
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/dgx02/transfer.log
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -Is) $*" >> "$LOG"; }
RS=(rsync -a --partial --append-verify --timeout=600)
SIM_EXCL=(--exclude raw/ --exclude _dev/ --exclude quarantine/ --exclude runs/ --exclude 'rejected_*/' --exclude '*.partial/')
DU_EXCL=(--exclude=raw --exclude=_dev --exclude=quarantine --exclude=runs --exclude='rejected_*')
MANIFESTS=(episodes.jsonl export_log.jsonl cap_manifest.json defect_tags.jsonl rs_yield.json)

retry() {  # retry <name> <cmd...>
  local name=$1 n=0; shift
  until "$@"; do
    n=$((n+1)); log "$name: rsync attempt $n failed (rc $?), retrying in 60 s"
    [[ $n -ge 200 ]] && { log "$name: GIVING UP after $n attempts"; return 1; }
    sleep 60
  done
}

eval_assets() {
  local t0=$SECONDS paths=(us_mix_dish_real robots/serrated robots/crank_4310_d405 policy_improve/splits
    policy_improve/openpi_30c9b45 policy_improve/object/scenes/objrs_eval_v2
    real2sim/objects/real2sim/catalog.json real2sim/objects/real2sim/registry.json real2sim/backgrounds/video_derived
    vla/source_bin_registry.json vla/textured_variants/manifest.json vla/gripper_variant.json)
  [[ -n "${PIM_EXTRA_EVAL_PATHS:-}" ]] && paths+=($PIM_EXTRA_EVAL_PATHS)
  local mb; mb=$(cd "$A" && du -scLm "${paths[@]}" | tail -1 | cut -f1)
  log "eval_assets: start (${mb} MB, ${#paths[@]} paths)"
  local src=(); for p in "${paths[@]}"; do src+=("$A/./$p"); done
  retry eval_assets rsync -aLR --timeout=600 "${src[@]}" "$HOST:$MIRROR/mvp_dish/" || return 1
  # path remap on the dgx02 copy only (text files), so scene JSONs/registries point into the mirror
  ssh -o ConnectTimeout=60 "$HOST" "cd $MIRROR/mvp_dish && find ${paths[*]} -type f \\( -name '*.json' -o -name '*.usda' -o -name '*.jsonl' \\) -print0 2>/dev/null \
    | xargs -0 -r grep -lI /nfs_us_2/david_chen/yamlab_ | xargs -r sed -i -e 's#/nfs_us_2/david_chen/yamlab_assets#$MIRROR#g' \
      -e 's#/nfs_us_2/david_chen/yamlab_output#/nfs_data/david_chen/yamlab_output_mvp_20261116#g'; \
    echo left=\$(find ${paths[*]} -type f -name '*.json' -print0 2>/dev/null | xargs -0 -r grep -lI /nfs_us_2 | wc -l)" >> "$LOG" 2>&1
  local nl nr; nl=$(cd "$A" && find -L "${paths[@]}" -type f | wc -l)
  nr=$(ssh -o ConnectTimeout=60 "$HOST" "cd $MIRROR/mvp_dish && find ${paths[*]} -type f | wc -l")
  log "eval_assets: LANDED ${mb} MB in $((SECONDS - t0)) s; files local $nl remote $nr"
}

sim_set() {  # sim_set <name> <src dir>
  local name=$1 src=$2 t0=$SECONDS
  [[ -d "$src" ]] || { log "$name: no source $src"; return 1; }
  local mb; mb=$(du -sm "${DU_EXCL[@]}" "$src" | cut -f1)
  log "$name: start (${mb} MB)"
  ssh -o ConnectTimeout=60 "$HOST" "mkdir -p $SIMRAW/$name" || { log "$name: mkdir failed"; return 1; }
  local rs=("${RS[@]}")
  if [[ " ${PIM_XFER_CHECKSUM:-} " == *" $name "* ]]; then rs=(rsync -a --partial --checksum --timeout=600); log "$name: --checksum re-sync"; fi
  retry "$name" "${rs[@]}" "${SIM_EXCL[@]}" "$src/" "$HOST:$SIMRAW/$name/" || return 1
  local nl nr ml mr; nl=$(cd "$src" && find . -type f -not -path './raw/*' -not -path './_dev/*' -not -path './quarantine/*' \
    -not -path './runs/*' -not -path './rejected_*' | wc -l)
  nr=$(ssh -o ConnectTimeout=60 "$HOST" "cd $SIMRAW/$name && find . -type f -not -name '.*' | wc -l")
  local bl br; bl=$(cd "$src" && find . -type f -not -path './raw/*' -not -path './_dev/*' -not -path './quarantine/*' \
    -not -path './runs/*' -not -path './rejected_*' -printf '%s\n' | awk '{s+=$1} END {printf "%.0f\n", s}')
  br=$(ssh -o ConnectTimeout=60 "$HOST" "cd $SIMRAW/$name && find . -type f -not -name '.*' -printf '%s\\n' | awk '{s+=\$1} END {printf \"%.0f\\n\", s}'")
  ml=$(cd "$src" && sha256sum "${MANIFESTS[@]}" 2>/dev/null | sort | sha256sum | cut -c1-16)
  mr=$(ssh -o ConnectTimeout=60 "$HOST" "cd $SIMRAW/$name && sha256sum ${MANIFESTS[*]} 2>/dev/null | sort | sha256sum | cut -c1-16")
  local ok=OK; [[ "$nl" == "$nr" && "$bl" == "$br" && "$ml" == "$mr" ]] || ok=MISMATCH
  log "$name: LANDED ${mb} MB in $((SECONDS - t0)) s; files local $nl remote $nr; bytes local $bl remote $br; manifest sha local $ml remote $mr -> $ok"
}

log "transfer start: $* (host $HOST)"
df_line=$(ssh -o ConnectTimeout=60 "$HOST" "df -h /nfs_data | tail -1"); log "dgx /nfs_data: $df_line"
for s in "$@"; do
  case $s in
    eval_assets) eval_assets ;;
    rs_vla_v1|cap_085952_v2|cap_091502_v2|cap_085952_v1|cap_091502_v1) sim_set "$s" "$(pick "scenario/$s")" ;;
    objrs_v1) sim_set "$s" "$PO/object/$s" ;;
    f7_manifest) f=$(pick scenario/F7_episodes_manifest_v2.json)
      ssh -o ConnectTimeout=60 "$HOST" "mkdir -p $SIMRAW" && retry f7_manifest rsync -a --timeout=600 "$f" "$HOST:$SIMRAW/" \
        && log "f7_manifest: LANDED (sha local $(sha256sum "$f" | cut -c1-16) remote $(ssh -o ConnectTimeout=60 "$HOST" "sha256sum $SIMRAW/$(basename "$f")" | cut -c1-16))" ;;
    *) log "unknown set $s" ;;
  esac
done
log "transfer end: $*"
