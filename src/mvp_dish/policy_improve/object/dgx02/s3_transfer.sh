#!/usr/bin/env bash
# Sim sets us05 -> S3 -> dgx01 /nfs_data (replaces the ~0.1 MB/s Tailscale stream once S3 is valid). pim-object.
#   bash s3_transfer.sh <s3://bucket/prefix> <set> [<set> ...]
# Sets: rs_vla_v1 cap_085952_v2 cap_091502_v2 objrs_v1_full objrs_v1_recollect rs_vla_v1_recollect (exported episodes +
#   manifests; no raw/_dev/quarantine/runs/superseded_*). objrs_* -> object/<set>, others -> scenario/<set>.
# Extra single files (e.g. a frozen training manifest): PIM_S3_EXTRA="<local file>[ <local file>...]" -> <prefix>/sim_raw/<name>
#   and dgx01 sim_raw_s3/<name>, sha256-verified.
# - Sessions are checked by `aws sts get-caller-identity` EXIT CODE ONLY (nothing printed); never logs in, never prints
#   or stores credentials. us05 profile EngineerAccess-266735817792 (sso-session davidchen-sso, us-west-2).
# - Prefix must be the user-confirmed s3://xdof-internal-research/david_chen/dataset/policy_improve_20261117 (or below);
#   uploads go only to <prefix>/sim_raw/<set>/; no --delete anywhere.
# - dgx01 downloads into /nfs_data/david_chen/policy_improve_20261117/sim_raw_s3/<set>/ (never sim_raw/, where the slow
#   streams write), then verifies file count + total bytes + sha256 of the manifest files against us05. Nothing is
#   swapped automatically: a verified set is reported, and its consumer points at sim_raw_s3/<set>/.
# - The F7 manifest (scenario/F7_episodes_manifest_v2.json) goes to <prefix>/sim_raw/ with the scenario sets.
# Log: /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/dgx02/transfer.log (lines tagged s3:)
set -uo pipefail
PREFIX=${1:?s3://bucket/prefix}; shift; PREFIX=${PREFIX%/}
ALLOWED=s3://xdof-internal-research/david_chen/dataset/policy_improve_20261117
[[ "$PREFIX" == "$ALLOWED" || "$PREFIX" == "$ALLOWED"/* ]] || { echo "prefix $PREFIX is outside $ALLOWED"; exit 2; }
PROFILE=EngineerAccess-266735817792; REGION=us-west-2
DGX=${PIM_S3_HOST:-xdof-dgx01}
P=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve
# Collected sim data lives under yamlab_output (user rule 2026-11-17; objrs_v1 moved there, symlink left at the old
# path). Sets are read from yamlab_output, falling back to the old yamlab_assets path for a set not moved yet.
PO=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve
pick() { [[ -e "$PO/$1" ]] && echo "$PO/$1" || echo "$P/$1"; }
ROOT=${PIM_S3_DGX_ROOT:-/nfs_data/david_chen/policy_improve_20261117}  # dgx01 data root (sim_raw_s3/ below it)
UPLOAD_ONLY=${PIM_S3_UPLOAD_ONLY:-}  # 1: us05 -> S3 only (verified by S3 object count + bytes); no dgx01 step
LOG=/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/dgx02/transfer.log
log() { echo "$(date -Is) s3: $*" >> "$LOG"; }
EXCL=(--exclude 'raw/*' --exclude '_dev/*' --exclude 'quarantine/*' --exclude 'runs/*' --exclude 'rejected_*' --exclude '*.partial/*' --exclude 'superseded_*')
MANIFESTS="episodes.jsonl export_log.jsonl cap_manifest.json defect_tags.jsonl rs_yield.json"  # (scan_gate.json is copied but not hashed: keeps old set shas valid)
# objrs_v1 at <prefix>/sim_raw/objrs_v1/ is FROZEN for training (10:28 snapshot, manifest sha 9fabb8a2): never sync it again.
# Later full copies of the same source go to objrs_v1_full.
src_of() { case $1 in objrs_v1|objrs_v1_full) echo "$PO/object/objrs_v1" ;; objrs_*) echo "$PO/object/$1" ;; *) pick "scenario/$1" ;; esac; }
# No proxy anywhere (user rule 2026-11-17: never setproxy_1 on dgx01/dgx02): proxy env vars are unset here for the us05
# aws calls and in every dgx01 command. dgx01 uses aws v2 (~/.local/bin/aws; /usr/bin/aws is v1) in a non-interactive
# shell with the proxy vars removed. Commands passed to rx must not contain single quotes.
NOPROXY_VARS="http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY socks_proxy SOCKS_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY"
# shellcheck disable=SC2086
unset $NOPROXY_VARS
rx() { ssh -o ConnectTimeout=60 "$DGX" "env $(printf -- '-u %s ' $NOPROXY_VARS)bash -c 'unset $NOPROXY_VARS; $1'" 2>>"$LOG.dgx_stderr"; }
RAWS="~/.local/bin/aws"


aws sts get-caller-identity --profile "$PROFILE" --region "$REGION" >/dev/null 2>&1 \
  || { log "us05 session NOT valid (exit $?); stopping"; exit 3; }
# shellcheck disable=SC2029
[[ -n "$UPLOAD_ONLY" ]] || rx "$RAWS sts get-caller-identity --profile $PROFILE --region $REGION >/dev/null 2>&1" \
  || { log "$DGX session NOT valid; not attempting a login; stopping (tell the manager)"; exit 4; }
if [[ -n "$UPLOAD_ONLY" ]]; then mode="us05 only, UPLOAD_ONLY"; else mode="us05 + $DGX"; fi
log "sessions valid ($mode); prefix $PREFIX; dgx root $ROOT; sets $*"
F7M=$(pick scenario/F7_episodes_manifest_v2.json)
if [[ -f "$F7M" && -z "$UPLOAD_ONLY" && -z "${PIM_S3_SKIP_F7:-}" ]]; then  # PIM_S3_SKIP_F7=1: do not copy the v2 F7 manifest
  aws s3 cp "$F7M" "$PREFIX/sim_raw/F7_episodes_manifest_v2.json" --profile "$PROFILE" --region "$REGION" --only-show-errors \
    && rx "mkdir -p $ROOT/sim_raw_s3 && $RAWS s3 cp $PREFIX/sim_raw/F7_episodes_manifest_v2.json \
       $ROOT/sim_raw_s3/F7_episodes_manifest_v2.json --profile $PROFILE --region $REGION --only-show-errors" \
    && log "F7 manifest copied (sha $(sha256sum "$F7M" | cut -c1-16))" || log "F7 manifest copy FAILED"
fi
for f in ${PIM_S3_EXTRA:-}; do
  n=$(basename "$f"); [[ -f "$f" ]] || { log "extra $f: missing"; continue; }
  if [[ -n "$UPLOAD_ONLY" ]]; then
    aws s3 cp "$f" "$PREFIX/sim_raw/$n" --profile "$PROFILE" --region "$REGION" --only-show-errors || { log "extra $n: upload FAILED"; continue; }
    sz=$(aws s3 ls "$PREFIX/sim_raw/$n" --profile "$PROFILE" --region "$REGION" | awk '{print $3}')
    [[ "$sz" == "$(stat -c %s "$f")" ]] && log "extra $n: UPLOADED to S3 ($sz bytes, sha $(sha256sum "$f" | cut -c1-16)) -> OK (no dgx step)" || log "extra $n: S3 size MISMATCH $sz"
    continue
  fi
  aws s3 cp "$f" "$PREFIX/sim_raw/$n" --profile "$PROFILE" --region "$REGION" --only-show-errors \
    && rx "mkdir -p $ROOT/sim_raw_s3 && $RAWS s3 cp $PREFIX/sim_raw/$n $ROOT/sim_raw_s3/$n --profile $PROFILE --region $REGION --only-show-errors" \
    || { log "extra $n: copy FAILED"; continue; }
  sl=$(sha256sum "$f" | cut -c1-16); sr=$(ssh -o ConnectTimeout=60 "$DGX" "sha256sum $ROOT/sim_raw_s3/$n" | cut -c1-16)
  [[ "$sl" == "$sr" ]] && log "extra $n: LANDED sha $sl at $ROOT/sim_raw_s3/$n -> OK" || log "extra $n: MISMATCH sha $sl/$sr"
done
for set in "$@"; do
  [[ "$set" == objrs_v1 && -z "${PIM_ALLOW_FROZEN:-}" ]] && { log "objrs_v1: FROZEN for training, refusing (use objrs_v1_full)"; continue; }
  src=$(src_of "$set"); t0=$SECONDS
  [[ -d "$src" ]] || { log "$set: no source $src"; continue; }
  aws s3 sync "$src/" "$PREFIX/sim_raw/$set/" --profile "$PROFILE" --region "$REGION" --only-show-errors "${EXCL[@]}" \
    >> "$LOG" 2>&1 || { log "$set: upload FAILED"; continue; }
  log "$set: uploaded in $((SECONDS - t0)) s"
  if [[ -n "$UPLOAD_ONLY" ]]; then
    nl=$(cd "$src" && find . -type f -not -path './raw/*' -not -path './_dev/*' -not -path './quarantine/*' \
      -not -path './runs/*' -not -path './rejected_*' -not -path '*.partial/*' -not -path './superseded_*' | wc -l)
    bl=$(cd "$src" && find . -type f -not -path './raw/*' -not -path './_dev/*' -not -path './quarantine/*' \
      -not -path './runs/*' -not -path './rejected_*' -not -path '*.partial/*' -not -path './superseded_*' -printf '%s\n' | awk '{s+=$1} END {printf "%.0f\n", s}')
    read -r ns bs < <(aws s3 ls "$PREFIX/sim_raw/$set/" --recursive --summarize --profile "$PROFILE" --region "$REGION" \
      | awk '/Total Objects:/ {o=$3} /Total Size:/ {s=$3} END {printf "%s %.0f\n", o, s}')
    ml=$(cd "$src" && sha256sum $MANIFESTS 2>/dev/null | sort | sha256sum | cut -c1-16)
    if [[ "$nl" == "$ns" && "$bl" == "$bs" ]]; then log "$set: UPLOADED to S3 $PREFIX/sim_raw/$set/; files $nl, bytes $bl, manifest sha $ml -> OK (no dgx step)"
    else log "$set: S3 MISMATCH files $nl/$ns bytes $bl/$bs (S3 may hold extra older objects: no --delete)"; fi
    continue
  fi
  rx "mkdir -p $ROOT/sim_raw_s3/$set && $RAWS s3 sync $PREFIX/sim_raw/$set/ $ROOT/sim_raw_s3/$set/ \
    --profile $PROFILE --region $REGION --only-show-errors" >> "$LOG" || { log "$set: dgx download FAILED (session expired?)"; continue; }
  nl=$(cd "$src" && find . -type f -not -path './raw/*' -not -path './_dev/*' -not -path './quarantine/*' \
    -not -path './runs/*' -not -path './rejected_*' -not -path '*.partial/*' -not -path './superseded_*' | wc -l)
  bl=$(cd "$src" && find . -type f -not -path './raw/*' -not -path './_dev/*' -not -path './quarantine/*' \
    -not -path './runs/*' -not -path './rejected_*' -not -path '*.partial/*' -not -path './superseded_*' -printf '%s\n' | awk '{s+=$1} END {printf "%.0f\n", s}')
  ml=$(cd "$src" && sha256sum $MANIFESTS 2>/dev/null | sort | sha256sum | cut -c1-16)
  read -r nr br mr < <(ssh -o ConnectTimeout=60 "$DGX" "cd $ROOT/sim_raw_s3/$set && echo \$(find . -type f | wc -l) \
    \$(find . -type f -printf '%s\\n' | awk '{s+=\$1} END {printf \"%.0f\\n\", s}') \
    \$(sha256sum $MANIFESTS 2>/dev/null | sort | sha256sum | cut -c1-16)")
  if [[ "$nl" == "$nr" && "$bl" == "$br" && "$ml" == "$mr" ]]; then
    log "$set: LANDED via S3 in $((SECONDS - t0)) s at $ROOT/sim_raw_s3/$set; files $nl, bytes $bl, manifest sha $ml -> OK"
  else
    log "$set: MISMATCH files $nl/$nr bytes $bl/$br manifest sha $ml/$mr (left in sim_raw_s3/)"
  fi
done
log "done: $*"
