#!/usr/bin/env bash
# OBSOLETE (2026-11-17): kept for the record only; do not run. See README.md.
echo "OBSOLETE: see README.md" >&2; exit 1
# Launch one pim fine-tune on dgx01 (2 x H100). DO NOT RUN without the user's go via the manager.
#   GPUS=0,6 bash launch_pim_run.sh r3_combined                 # full run (5k steps)
#   GPUS=0,6 bash launch_pim_run.sh r3_combined --dry-run       # 50-step memory/step-time check, then delete its dir
# Extra args after the run name go to scripts/train.py (e.g. --batch-size 64 if batch 96 OOMs, --resume).
set -euo pipefail
RUN=${1:?run: r3_combined | r0_real | r1_scenario | r2_object}; shift
GPUS=${GPUS:?set GPUS to two idle H100 indices, checked with nvidia-smi right before launch}
ROOT=/nfs_data/david_chen/policy_improve_20261117
CONFIG=pi05_yam_dish_pim_${RUN}
EXP=${EXP:-pim_${RUN}_20261117}
EXTRA=()
if [[ "${1:-}" == "--dry-run" ]]; then shift; EXP=dryrun_${RUN}_$(date +%H%M); EXTRA=(--num-train-steps 50 --save-interval 100000); fi

cd /mnt/data/david_chen/openpi
[[ "$(git rev-parse --abbrev-ref HEAD)" == dev/davidchen/pi05_pim ]] || { echo "openpi not on dev/davidchen/pi05_pim"; exit 1; }
[[ -z "$(git status --porcelain -- src scripts)" ]] || { echo "openpi has uncommitted changes in src/scripts"; exit 1; }
source /mnt/data/david_chen/openpi-env.sh
export HF_LEROBOT_HOME=$ROOT/lerobot OPENPI_DATA_HOME=/mnt/data/david_chen/cache/openpi UV_NO_SYNC=true
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline

# Refuse GPUs that already have processes on them, except a GPU the user approved for sharing
# (SHARED_GPUS, e.g. "0": user OK 2026-11-17 to share GPU 0 with fred's ffmpeg decode) while others use < 10 GB on it.
for g in ${GPUS//,/ }; do
  n=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [[ ",${SHARED_GPUS:-}," == *",$g,"* ]]; then
    [[ "$used" -lt 10240 ]] || { echo "shared GPU $g has ${used} MiB used by others (>10 GB); not launching"; exit 1; }
    echo "GPU $g shared (user-approved): $n other processes, ${used} MiB"
  else
    [[ "$n" == 0 ]] || { echo "GPU $g is in use ($n processes); pick idle GPUs"; exit 1; }
  fi
done

DS=$HF_LEROBOT_HOME/pim_20261117/$RUN
NS=/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json
[[ -f $DS/meta/info.json && -f $DS/meta/pim_provenance.jsonl ]] || { echo "dataset missing: $DS"; exit 1; }
[[ "$(sha256sum < $NS | cut -c1-64)" == a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226 ]] || { echo "10k norm stats changed"; exit 1; }
for c in dl_check verify; do
  grep -q '"pass": true' $ROOT/checks/final/${c}_${RUN}.json 2>/dev/null || { echo "checks/final/${c}_${RUN}.json missing or failed"; exit 1; }
done

mkdir -p $ROOT/logs
META=$ROOT/logs/${EXP}_launch.json
python - "$META" "$RUN" "$CONFIG" "$EXP" "$GPUS" "$DS" "$*" "${EXTRA[*]:-}" <<'PY'
import json, subprocess, sys, datetime, hashlib
meta, run, config, exp, gpus, ds, extra, dry = sys.argv[1:]
sh = lambda c: subprocess.check_output(c, shell=True, text=True).strip()
m = json.load(open(f"{ds}/meta/pim_manifest.json"))
json.dump({"launched": datetime.datetime.now().isoformat(timespec="seconds"), "run": run, "config": config, "exp_name": exp,
           "gpus": gpus, "host": sh("hostname"), "openpi_branch": sh("git rev-parse --abbrev-ref HEAD"),
           "openpi_commit": sh("git rev-parse HEAD"), "dataset": ds,
           "dataset_summary": json.load(open(f"{ds}/meta/pim_summary.json")),
           "manifest_sha256": hashlib.sha256(open(f"{ds}/meta/pim_manifest.json", "rb").read()).hexdigest(),
           "real_prefix_len": m.get("real_prefix_len"), "real_seed": m.get("seed"),
           "yamlab_commit": m.get("yamlab_commit"), "extra_args": extra, "dry_run_args": dry,
           "checkpoint_dir": f"/nfs_exp/david_chen/policy_improve_20261117/{config}/{exp}"}, open(meta, "w"), indent=1)
print("wrote", meta)
PY
CKPT_PARENT=/nfs_exp/david_chen/policy_improve_20261117/$CONFIG
mkdir -p "$CKPT_PARENT"
echo "train log: $CKPT_PARENT/$EXP.log"
exec python scripts/train.py "$CONFIG" --exp-name="$EXP" "${EXTRA[@]}" "$@" >> "$CKPT_PARENT/$EXP.log" 2>&1
