"""Real-demo gripper closing delay (pim-scenario; sets the export validator's closing allowance).

For each contiguous run of ticks with commanded gripper < 0.3, the closing delay is the largest run index
(ticks since the command dropped below 0.3) at which the measured gripper state is still > 0.35; 0 if it closed at once.
Also reports per arm-episode maxima (the validator is per episode).
    ~/miniforge3/envs/yam_lab/bin/python grip_delay_stats.py [raw episode root]
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

ROOT = (sys.argv[1] if len(sys.argv) > 1 else
        "/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin")


def delays(g: np.ndarray, a: np.ndarray) -> list[int]:
    out, run, cur = [], 0, None
    for t in range(len(a)):
        if a[t] < 0.3:
            run += 1
            if cur is None:
                cur = 0
            if g[t] > 0.35:
                cur = run
        else:
            if cur is not None:
                out.append(cur)
            run, cur = 0, None
    if cur is not None:
        out.append(cur)
    return out


runs, per_ep = [], []
for ep in sorted(glob.glob(f"{ROOT}/episode_*")):
    for s in ("left", "right"):
        g = np.load(f"{ep}/{s}-gripper_pos.npy").reshape(-1)
        a = np.load(f"{ep}/action-{s}-pos.npy")[:, 6]
        d = delays(g, a)
        runs += d
        per_ep.append(max(d) if d else 0)
runs, per_ep = np.array(runs), np.array(per_ep)
pc = lambda x: {p: float(np.percentile(x, p)) for p in (50, 90, 95, 99, 99.5)} | {"max": int(x.max())}  # noqa: E731
res = {"root": ROOT, "closing_runs": int(len(runs)), "run_delay_ticks": pc(runs),
       "arm_episodes": int(len(per_ep)), "episode_max_delay_ticks": pc(per_ep),
       "top10_episode_max": sorted(per_ep.tolist())[-10:]}
print(json.dumps(res, indent=1))
