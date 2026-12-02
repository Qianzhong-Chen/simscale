"""Per-joint speed and acceleration percentiles of the real teleop commands (pim-scenario; the lead's CaP guard).

Reads action-{left,right}-pos.npy (30 Hz absolute commanded joints) from the 90 raw real demos and writes
p50/p95/p99/max of |dq/dt| (rad/s) and |d2q/dt2| (rad/s^2) per joint, over samples where that joint moves
(|dq/dt| > 0.05 rad/s), plus all-sample values. The CaP caps are the moving-sample p95.
    ~/miniforge3/envs/yam_lab/bin/python teleop_kin_limits.py [--compare <raw episode root>]
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

REAL = "/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin"
OUT = "/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/teleop_kin_limits.json"
HZ = 30.0


def stats(root: str) -> dict:
    v = {s: [] for s in ("left", "right")}
    a = {s: [] for s in ("left", "right")}
    for ep in sorted(glob.glob(f"{root}/episode_*")):
        for s in ("left", "right"):
            q = np.load(f"{ep}/action-{s}-pos.npy")[:, :6].astype(np.float64)
            if len(q) < 3:
                continue
            dq = np.diff(q, axis=0) * HZ
            ddq = np.diff(q, n=2, axis=0) * HZ * HZ
            v[s].append(np.abs(dq[1:]))
            a[s].append(np.abs(ddq))
    res = {}
    for s in ("left", "right"):
        V, A = np.concatenate(v[s]), np.concatenate(a[s])
        mv = V > 0.05
        res[s] = {}
        for j in range(6):
            vm, am = V[mv[:, j], j], A[mv[:, j], j]
            pc = lambda x: [round(float(np.percentile(x, p)), 3) for p in (50, 95, 99)] + [round(float(x.max()), 3)]  # noqa: E731
            res[s][f"joint{j+1}"] = {"speed_moving_p50_p95_p99_max": pc(vm), "acc_moving_p50_p95_p99_max": pc(am),
                                    "speed_all_p95": round(float(np.percentile(V[:, j], 95)), 3),
                                    "acc_all_p95": round(float(np.percentile(A[:, j], 95)), 3)}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", help="raw episode root (…/place_the_mixed_dishes_into_the_plastic_bin) to compare")
    args = ap.parse_args()
    if args.compare:
        print(json.dumps(stats(args.compare), indent=1))
    else:
        r = stats(REAL)
        r["caps"] = {s: {j: {"speed_rad_s": r[s][j]["speed_moving_p50_p95_p99_max"][1],
                             "acc_rad_s2": r[s][j]["acc_moving_p50_p95_p99_max"][1]} for j in r[s]}
                     for s in ("left", "right")}
        open(OUT, "w").write(json.dumps(r, indent=1))
        print(json.dumps(r["caps"], indent=1))
