#!/usr/bin/env bash
# Play a trained AlphaNIST policy in Isaac: the code's own `--mode eval` on the checkpoint, with success counts and
# optional top-camera videos or the Isaac window.
#
#   bash scripts/play_alphanist.sh <mixed|plates> [--video] [--gui] [--num-envs N] [--episodes N] [--dist D]
#
#   mixed   AlphaNIST-J v2, 40k updates: 30 mixed dishes (plates, bowls, cups, tumblers) into 2 bins (train_anj.py)
#   plates  AlphaNIST 013704, 60k updates: 51 plates into 9 bins, the first batch (train_alphanist.py, old env)
#   --video        one top-camera MP4 per episode (evaluation.record_video)
#   --gui          open the Isaac window instead of running headless (ALPHANIST_GUI=1; needs a desktop session)
#   --num-envs N   parallel envs (default 4); --episodes N per distribution (default = num-envs)
#   --dist D       ordinary (default: fresh layout, arms at rest, full pick and place), balanced_bank (curriculum
#                  starts: placement, transport, near grasp, reach, ordinary), or another eval distribution
# Roots: YAMLAB_ASSETS / YAMLAB_CKPT / YAMLAB_OUTPUT (printed by scripts/fetch_dish_rl_assets.sh); unset = our NFS.
# ISAAC_PY: the Isaac Sim python (default: python). Results go under $YAMLAB_OUTPUT/mvp_dish/policy_improve/alphanist/play.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WHICH=${1:-}
[[ "$WHICH" == mixed || "$WHICH" == plates ]] || { sed -n '2,16p' "$0"; exit 2; }
shift
VIDEO=false GUI=0 NUM_ENVS=4 EPISODES="" DIST=ordinary
while [[ $# -gt 0 ]]; do
  case "$1" in
    --video) VIDEO=true ;;
    --gui) GUI=1 ;;
    --num-envs) NUM_ENVS=$2; shift ;;
    --episodes) EPISODES=$2; shift ;;
    --dist) DIST=$2; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
EPISODES=${EPISODES:-$NUM_ENVS}
PY=${ISAAC_PY:-python}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
[[ $GUI == 1 ]] && export ALPHANIST_GUI=1

resolve() { "$PY" -c "import sys; sys.path.insert(0, '$REPO/src'); from mvp_dish import paths; print(paths.resolve(sys.argv[1]))" "$1"; }
case "$WHICH" in
  mixed)
    ENTRY=src/mvp_dish/policy_improve/alphanist/anj/train_anj.py
    CONFIG=src/mvp_dish/policy_improve/alphanist/play/mixed_j_v2_40k.yaml
    CKPT=$(resolve '${CKPT}/delivery_single_dish/alphanist_j_v2/20261118_124646/checkpoint_000040000.pt') ;;
  plates)
    ENTRY=src/mvp_dish/policy/train_alphanist.py
    CONFIG=src/mvp_dish/policy_improve/alphanist/play/plates_013704_60k.yaml
    CKPT=$(resolve '${CKPT}/delivery_single_dish/alphanist_all_plates_bins_reach/20261022/013704/checkpoint_000060000.pt') ;;
esac
[[ -f "$CKPT" ]] || { echo "missing checkpoint $CKPT (run scripts/fetch_dish_rl_assets.sh, export YAMLAB_CKPT)" >&2; exit 1; }
OUT=$(resolve '${OUTPUT}/mvp_dish/policy_improve/alphanist/play')/$WHICH
LOG=$(mktemp)
trap 'rm -f "$LOG"' EXIT
echo "play $WHICH: $EPISODES episodes ($DIST), $NUM_ENVS envs, video=$VIDEO gui=$GUI; checkpoint $CKPT"
"$PY" "$REPO/$ENTRY" --mode eval --config "$REPO/$CONFIG" --checkpoint "$CKPT" \
  --set "evaluation.distributions=[\"$DIST\"]" --set "evaluation.trajectories=$EPISODES" \
  --set "evaluation.num_envs=$NUM_ENVS" --set "evaluation.record_video=$VIDEO" \
  --set 'evaluation.action_mode="deterministic"' --set "evaluation.output_root=\"$OUT\"" 2>&1 | tee "$LOG"
RESULT=$(grep -oE "\"output\": \"[^\"]+\"|Results: .*$|Evaluation folder: .*$" "$LOG" | tail -1 | sed -E 's/^"output": "//; s/"$//; s/^(Results|Evaluation folder): //')
[[ -n "$RESULT" && -f "$RESULT/results.json" ]] || { echo "evaluation did not finish (no results.json)" >&2; exit 1; }
"$PY" - "$RESULT/results.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
rows = r["trajectories"]
print(f"\n{sum(x['success'] for x in rows)}/{len(rows)} successes ({', '.join(r['distributions'])}); results: {sys.argv[1]}")
for x in rows:
    print(f"  episode {x['trajectory']:3d} {x['asset']:<34} {'success' if x['success'] else x['termination']:<9} "
          f"{x['seconds']:5.1f} s  {x.get('video') or ''}")
EOF
