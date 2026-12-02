#!/usr/bin/env bash
# Superseded 2026-11-17: dgx02 now runs the git checkout /data/david_chen/yamlab with a runtime path remap
# (remapped.py / pyremap) and Isaac Sim 5.1.0 / IsaacLab 0.54.3 from /data/david_chen/envs/yam_lab (the old copy-based
# version used isaac62_test = Isaac Sim 6.2.0, not the baseline's 5.1.0). The hardware-parity run is the 10k baseline
# through eval_dgx02.sh; this wrapper keeps the old name:
#   bash parity_smoke.sh <run_name> [splits=e1,f7,f7h,obj] [gpu_index]
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0")")
exec bash "$HERE/eval_dgx02.sh" "${1:?run name}" \
  /nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000 "${2:-e1,f7,f7h,obj}" "${3:-}"
