"""Run us_mix_dish_real/eval_matched.py with a smaller per-batch env cap (import only; that file is unchanged).

eval_matched.MAX_ENVS (30) sets how many envs share one Isaac process; the shared GPU often leaves only
~16-18 GB, so pim-object runs batches of PIM_MAX_ENVS envs (default 12). PIM_RUNNER replaces the runner path
(the eval-physics probe runner of the 2026-11-16 baseline; its PROBE_* env vars pass through). All other flags
pass through.

    PIM_MAX_ENVS=12 ~/miniforge3/envs/yam_lab/bin/python eval_capped.py --run-name <abs dir> --repeats 1 \
        --port 8122 --scenes-dir <scene set>
"""
import os
import sys
from pathlib import Path

MATCHED_CODE = Path(__file__).resolve().parents[2] / "real2sim/us_mix_dish_real"
sys.path.insert(0, str(MATCHED_CODE))
import eval_matched  # noqa: E402

eval_matched.MAX_ENVS = int(os.environ.get("PIM_MAX_ENVS", "12"))
if os.environ.get("PIM_RUNNER"):  # e.g. the probe runner snapshot of jam_matched_10k_27eps_5trials (eval physics)
    eval_matched.RUNNER = Path(os.environ["PIM_RUNNER"])
# Hosts without /nfs_us_2 (dgx02): PIM_PATH_MAP="old_prefix=new_prefix[,old=new]" rewrites eval_matched's path
# constants at run time (no code edit). Scene JSONs come from the remapped asset mirror via --scenes-dir.
for pair in filter(None, os.environ.get("PIM_PATH_MAP", "").split(",")):
    old, new = pair.split("=", 1)
    for name in ("ASSETS", "OUTPUT", "SCENES", "BRACKET_STL"):
        val = str(getattr(eval_matched, name))
        if val.startswith(old):
            setattr(eval_matched, name, Path(new + val[len(old):]))
if os.environ.get("PIM_ISAAC_PY"):
    eval_matched.ISAAC_PY = Path(os.environ["PIM_ISAAC_PY"])

if __name__ == "__main__":
    os.chdir(MATCHED_CODE)  # same working directory as a direct eval_matched.py run
    eval_matched.main()
