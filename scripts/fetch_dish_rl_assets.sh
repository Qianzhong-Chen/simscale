#!/usr/bin/env bash
# Download the dish RL asset bundle and checkpoints, verify them, and lay them out for src/mvp_dish/paths.py.
#
#   bash scripts/fetch_dish_rl_assets.sh [ROOT]            # ROOT default: ./dish_rl_data
#
# Layout (each root can be preset through its variable):
#   $YAMLAB_ASSETS = ROOT/yamlab_assets   bundle (mvp_dish/...) + FT1 at mvp_dish/policy_improve/online_rl/ft1_pytorch_1999
#   $YAMLAB_CKPT   = ROOT/ckpt            AlphaNIST checkpoints under rl_ckpt/ (J warm start, the two play policies)
#   $YAMLAB_OUTPUT = ROOT/yamlab_output   run outputs (created empty)
#
# Sources (SOURCE=gdrive is the default):
#   gdrive  rclone with your own Google account; the shared folder must be shared with that account.
#           One-time: `rclone config` -> new remote of type "drive" named $RCLONE_REMOTE (default gdrive).
#           Browser alternative: open https://drive.google.com/drive/folders/$GDRIVE_FOLDER_ID, download assets/ and
#           checkpoints/, then rerun with LOCAL_DIR=<folder holding assets/ and checkpoints/>.
#   hf      bundle from the GitHub Release, checkpoints from the private Hugging Face repo $HF_REPO. Log in first
#           with your own account (it needs read access): `huggingface-cli login`, or export HF_TOKEN.
#
# Options: SKIP_CKPT=1 (bundle only), SKIP_FT1=1 (skip the 14.5 GB pi0.5 FT1 checkpoint), SKIP_PLAY=1 (skip the two
# trained AlphaNIST policies for scripts/play_alphanist.sh), KEEP_ARCHIVE=1.
set -euo pipefail

SOURCE=${SOURCE:-gdrive}
RCLONE_REMOTE=${RCLONE_REMOTE:-gdrive}
GDRIVE_FOLDER_ID=${GDRIVE_FOLDER_ID:-1JGal0BqpBs26FN6gE_X39JZMu0QnwcLE}
HF_REPO=${HF_REPO:-<org>/dish-rl-ckpt}
RELEASE_URL=${RELEASE_URL:-https://github.com/Qianzhong-Chen/simscale/releases/download/dish-rl-assets-v2}
LOCAL_DIR=${LOCAL_DIR:-}

BUNDLE=dish_rl_assets_v2.tar.zst
BUNDLE_SHA256=938d7fab502d3cb36310568f46fc248c62e7c78db797dfcfac2e9f01a181693f
MANIFEST=MANIFEST_v2.txt
FT1_DIR=ft1_pytorch_1999                                   # checkpoints/<dir> on the host
FT1_DEST=mvp_dish/policy_improve/online_rl/ft1_pytorch_1999  # under $YAMLAB_ASSETS
ANJ_DIR=alphanist_j_warm_start                             # checkpoints/<dir>/checkpoint_000040000.pt on the host
ANJ_DEST=rl_ckpt/delivery_single_dish/alphanist_all_plates_bins_reach_arm_starts/20261023/023930  # under $YAMLAB_CKPT
ANJ_FILE=checkpoint_000040000.pt
# trained policies for scripts/play_alphanist.sh: checkpoints/<dir> on the host -> run folder under $YAMLAB_CKPT
PLAY_DIRS="alphanist_mixed_j_v2_40k:rl_ckpt/delivery_single_dish/alphanist_j_v2/20261118_124646
alphanist_plates_013704_60k:rl_ckpt/delivery_single_dish/alphanist_all_plates_bins_reach/20261022/013704"
# sha256 of every checkpoint file (path relative to its checkpoints/<dir>)
CKPT_SHA256="
a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226  ft1_pytorch_1999/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json
3673272c04c1d5eb6bc187d087104b4912a3a33624eb6e02c2250904d593b836  ft1_pytorch_1999/config.json
c2074baf61d2498caa7577f8e0cd7400e4d704dd206473f6d5b32b01d67df41f  ft1_pytorch_1999/model.safetensors
52a7a6aaf0678a31c22fe142b46f3d7c5e191ac3b745faffb291132d410c01e5  alphanist_j_warm_start/checkpoint_000040000.pt
fc671bf6d66b013ed692cc6137c4f55e3ff35185b43408eb37547ae071d9b370  alphanist_mixed_j_v2_40k/checkpoint_000040000.pt
85f60a4fafb2425eb29815d743e93049c063d74dedfac130ceef949d5ae364b6  alphanist_mixed_j_v2_40k/mixed_j_v2_40k.yaml
ba40ba2f12d153db56e4d2a806aaf854827a66655876b95a9dde3e85b78d7c3a  alphanist_plates_013704_60k/checkpoint_000060000.pt
e3a7b732e7633f568442e057c1c7365c8bed9cc0a26e1d4b13aa493ba5569abf  alphanist_plates_013704_60k/plates_013704_60k.yaml
"

ROOT=$(mkdir -p "${1:-./dish_rl_data}" && cd "${1:-./dish_rl_data}" && pwd)
export YAMLAB_ASSETS=${YAMLAB_ASSETS:-$ROOT/yamlab_assets}
export YAMLAB_CKPT=${YAMLAB_CKPT:-$ROOT/ckpt}
export YAMLAB_OUTPUT=${YAMLAB_OUTPUT:-$ROOT/yamlab_output}
DL=$ROOT/download
mkdir -p "$YAMLAB_ASSETS" "$YAMLAB_CKPT" "$YAMLAB_OUTPUT" "$DL"

need() { command -v "$1" > /dev/null || { echo "missing command: $1" >&2; exit 1; }; }
need sha256sum
need tar
need zstd

DRIVE="${RCLONE_REMOTE},root_folder_id=${GDRIVE_FOLDER_ID}:"  # addresses the shared folder directly

# fetch_file assets/<file> <local dir>: the bundle or its manifest
fetch_file() {
  local src=$1 dst=$2
  mkdir -p "$dst"
  if [[ -n "$LOCAL_DIR" ]]; then cp "$LOCAL_DIR/$src" "$dst/"; return; fi
  case "$SOURCE" in
    gdrive) need rclone; rclone copy --progress "$DRIVE$src" "$dst" ;;
    hf) need curl; curl -fL --retry 3 -o "$dst/$(basename "$src")" "$RELEASE_URL/$(basename "$src")" ;;
    *) echo "SOURCE must be gdrive or hf" >&2; exit 1 ;;
  esac
}

# fetch_dir checkpoints/<name> <local dir>: a checkpoint directory, copied to <local dir>/<name>
fetch_dir() {
  local src=$1 dst=$2 name
  name=$(basename "$src")
  mkdir -p "$dst"
  if [[ -n "$LOCAL_DIR" ]]; then cp -r "$LOCAL_DIR/$src" "$dst/"; return; fi
  case "$SOURCE" in
    gdrive) need rclone; rclone copy --progress "$DRIVE$src" "$dst/$name" ;;
    hf)
      need huggingface-cli
      [[ "$HF_REPO" != "<org>/"* ]] || { echo "set HF_REPO=<org>/<repo>" >&2; exit 1; }
      # private repo: uses your own login (huggingface-cli login) or HF_TOKEN; nothing is stored here
      huggingface-cli download "$HF_REPO" --include "$name/*" --local-dir "$dst" > /dev/null ;;
    *) echo "SOURCE must be gdrive or hf" >&2; exit 1 ;;
  esac
}

# check_ckpt <dir name> <local dir>: every listed file present with the listed sha256
check_ckpt() {
  local name=$1 dir=$2 n=0
  while read -r sum rel; do
    [[ "$rel" == "$name/"* ]] || continue
    echo "$sum  $dir/${rel#"$name"/}" | sha256sum -c --quiet - || { echo "checksum mismatch: $rel" >&2; exit 1; }
    n=$((n + 1))
  done <<< "$CKPT_SHA256"
  (( n > 0 )) || { echo "no checksums listed for $name" >&2; exit 1; }
  echo "checkpoint $name ok ($n files)"
}

echo "== bundle ($SOURCE)"
fetch_file "assets/$MANIFEST" "$DL"
fetch_file "assets/$BUNDLE" "$DL"
echo "$BUNDLE_SHA256  $DL/$BUNDLE" | sha256sum -c - || { echo "bundle sha256 mismatch" >&2; exit 1; }
grep -q "sha256 $BUNDLE_SHA256" "$DL/$MANIFEST" || { echo "$MANIFEST is for another bundle" >&2; exit 1; }
zstd -dc "$DL/$BUNDLE" | tar -x -C "$YAMLAB_ASSETS"
# every file in the manifest, by size and sha256; symlinks by target
bad=0
while IFS=$'\t' read -r rel a b; do
  [[ -z "$rel" || "$rel" == \#* ]] && continue
  if [[ "$a" == "->" ]]; then
    [[ -L "$YAMLAB_ASSETS/$rel" && "$(readlink "$YAMLAB_ASSETS/$rel")" == "$b" ]] || { echo "bad link $rel"; bad=1; }
  else
    echo "$b  $YAMLAB_ASSETS/$rel" | sha256sum -c --quiet - || bad=1
  fi
done < "$DL/$MANIFEST"
(( bad == 0 )) || { echo "bundle verification failed" >&2; exit 1; }
echo "bundle ok: $(grep -c $'\t' "$DL/$MANIFEST") entries in $YAMLAB_ASSETS"
mv "$DL/$MANIFEST" "$YAMLAB_ASSETS/mvp_dish/${BUNDLE%.tar.zst}.MANIFEST.txt"
[[ -n "${KEEP_ARCHIVE:-}" ]] || rm -f "$DL/$BUNDLE"

if [[ -z "${SKIP_CKPT:-}" ]]; then
  if [[ -z "${SKIP_FT1:-}" ]]; then
    echo "== FT1 pi0.5 checkpoint (14 GB)"
    fetch_dir "checkpoints/$FT1_DIR" "$DL"
    check_ckpt "$FT1_DIR" "$DL/$FT1_DIR"
    mkdir -p "$(dirname "$YAMLAB_ASSETS/$FT1_DEST")"
    rm -rf "${YAMLAB_ASSETS:?}/$FT1_DEST" && mv "$DL/$FT1_DIR" "$YAMLAB_ASSETS/$FT1_DEST"
  fi
  echo "== AlphaNIST-J warm start"
  fetch_dir "checkpoints/$ANJ_DIR" "$DL"
  check_ckpt "$ANJ_DIR" "$DL/$ANJ_DIR"
  mkdir -p "$YAMLAB_CKPT/$ANJ_DEST"
  mv "$DL/$ANJ_DIR/$ANJ_FILE" "$YAMLAB_CKPT/$ANJ_DEST/$ANJ_FILE" && rm -rf "${DL:?}/$ANJ_DIR"
  if [[ -z "${SKIP_PLAY:-}" ]]; then
    while IFS=: read -r dir dest; do
      echo "== play policy $dir"
      fetch_dir "checkpoints/$dir" "$DL" < /dev/null   # keep the loop's here-string for read
      check_ckpt "$dir" "$DL/$dir"
      mkdir -p "$YAMLAB_CKPT/$dest"
      mv "$DL/$dir"/* "$YAMLAB_CKPT/$dest/" && rm -rf "${DL:?}/$dir"
    done <<< "$PLAY_DIRS"
  fi
fi
rmdir "$DL" 2> /dev/null || true

cat <<EOF

Done. Export these (e.g. in ~/.bashrc) before running the RL code:
  export YAMLAB_ASSETS=$YAMLAB_ASSETS
  export YAMLAB_CKPT=$YAMLAB_CKPT
  export YAMLAB_OUTPUT=$YAMLAB_OUTPUT
  export YAMLAB_DATA=$ROOT/dataset   # only needed to rebuild the AlphaNIST-J start pool from teleop data
EOF
