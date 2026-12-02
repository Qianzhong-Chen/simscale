"""Teleop-match statistics of CaP episodes vs the real teleop profile (scenario/teleop_profile.json). CPU only.

Same definitions as scenario/teleop_profile.py, applied to the expert's commanded action (`action_raw` in each raw
episode's sim_state.npz = the exported action-{left,right}-pos.npy): per-tick max |d joint| x 30 (rad/s), all ticks
and moving ticks (> 0.05 rad/s); gripper close / open transition durations; hold (close -> open); share of ticks with
both arms moving.

    ~/miniforge3/envs/yam_lab/bin/python teleop_match.py <record_dir> [--kept-only] [--json out.json]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

PROFILE = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/teleop_profile.json")


def pc(x):
    x = np.asarray(x, float)
    return [round(float(np.percentile(x, p)), 3) for p in (10, 50, 90, 99)] if len(x) else None


def stats(actions: list[np.ndarray]) -> dict:
    spd = {"left": [], "right": []}
    trans_close, trans_open, hold, both = [], [], [], []
    for A in actions:
        T = len(A)
        mv = {}
        for s, off in (("left", 0), ("right", 7)):
            q, g = A[:, off:off + 6], np.clip(A[:, off + 6], 0, 1)
            v = np.abs(np.diff(q, axis=0)).max(1) * 30
            spd[s].append(v)
            mv[s] = v > 0.05
            closed = g < 0.5
            e1 = np.diff(closed.astype(int))
            st, en = np.where(e1 == 1)[0], np.where(e1 == -1)[0]
            for a in st:
                i = a
                while i > 0 and g[i - 1] > g[i] + 1e-4:
                    i -= 1
                j = a
                while j < T - 1 and g[j + 1] < g[j] - 1e-4:
                    j += 1
                trans_close.append((j - i) / 30)
                nx = en[en > a]
                if len(nx):
                    hold.append((nx[0] - a) / 30)
                    b = nx[0]
                    i = b
                    while i > 0 and g[i - 1] < g[i] - 1e-4:
                        i -= 1
                    j = b
                    while j < T - 1 and g[j + 1] > g[j] + 1e-4:
                        j += 1
                    trans_open.append((j - i) / 30)
        both.append(float(np.mean(mv["left"] & mv["right"])))
    res = {}
    for s in ("left", "right"):
        v = np.concatenate(spd[s]) if spd[s] else np.zeros(0)
        res[f"{s}_max_joint_speed_rad_s_all"] = pc(v)
        res[f"{s}_moving_only"] = pc(v[v > 0.05])
    res["close_transition_s"] = pc(trans_close)
    res["open_transition_s"] = pc(trans_open)
    res["hold_s(close->open)"] = pc(hold)
    res["frac_time_both_arms_moving_per_ep"] = pc(both)
    res["n_episodes"] = len(actions)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dirs", nargs="+", type=Path)
    ap.add_argument("--kept-only", action="store_true")
    ap.add_argument("--run", help="only episodes of this record_drive run name (runs/<run>/ batch dirs)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    acts = []
    for rd in args.record_dirs:
        for f in sorted(glob.glob(str(rd / "raw" / "episode_*" / "sim_state.npz"))):
            meta = json.loads((Path(f).parent / "raw_metadata.json").read_text())
            if args.kept_only and meta.get("sim", {}).get("verifier_status") != "pass":
                continue
            if args.run and f"/runs/{args.run}/" not in str(meta.get("sim", {}).get("batch", {}).get("output_dir", "")) + "/":
                continue
            acts.append(np.load(f)["action_raw"].astype(np.float64))
    cap = stats(acts)
    tele = json.loads(PROFILE.read_text())
    print(f"{'statistic (p10, p50, p90, p99)':40s} {'teleop (90 real eps)':32s} CaP ({cap['n_episodes']} eps)")
    for k in ("left_max_joint_speed_rad_s_all", "left_moving_only", "right_max_joint_speed_rad_s_all",
              "right_moving_only", "close_transition_s", "open_transition_s", "hold_s(close->open)",
              "frac_time_both_arms_moving_per_ep"):
        print(f"{k:40s} {str(tele.get(k)):32s} {cap.get(k)}")
    if args.json:
        args.json.write_text(json.dumps({"teleop": tele, "cap": cap}, indent=1))


if __name__ == "__main__":
    main()
