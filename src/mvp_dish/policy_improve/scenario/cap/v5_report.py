"""CaP v5 per-episode report (CPU, read-only): one-arm compliance, grasp type, swing in the pinch, placement, verifier.

From each raw episode of a record dir (raw/episode_*/sim_state.npz + raw_metadata.json) and, if present, the expert's
cap_debug logs (runs/*/cap_debug/*.jsonl, for the placement targets):
  * one arm at a time: each arm's working window = first..last tick its commanded joints/gripper change; the idle arm's
    max commanded and measured joint speed inside the other arm's window; seconds with both arms' commands moving;
    seconds with both grippers commanded closed (should be 0);
  * per object: which arm lifted it, hold opening (normalised finger opening while lifted: rim/wall pinch ~0.07,
    body wrap ~0.7), lift height, swing in the pinch = rotation of the object relative to link_6 since lift-off
    (max and a 0.5 s time series while carried), tilt from upright over time, final pose (bin frame), placement error
    vs the expert's target, the verifier's per-object checks.

    ~/miniforge3/envs/yam_lab/bin/python v5_report.py <record_dir> [--json out.json] [--series]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

SIDES = ("left", "right")


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def targets_from_logs(rec: Path):
    """(seed, asset) -> target xyz from the expert's place_target / plate_carry / tumbler_carry log events."""
    out = {}
    for f in glob.glob(str(rec / "runs" / "*" / "cap_debug" / "*.jsonl")):
        seeds = {}
        for line in open(f):
            r = json.loads(line)
            if r.get("event") == "reset":
                seeds = {x["env"]: x.get("scene") for x in r.get("envs", [])}
                continue
            s = seeds.get(r.get("env"))
            if r.get("event") == "place_target":
                out[(s, r["asset"])] = r["tgt"]
            elif r.get("event") == "plate_carry" and "tgt" in r:
                out[(s, "jade_plate")] = r["tgt"]
            elif r.get("event") == "tumbler_carry" and "tgt" in r:
                out[(s, "dark_tumbler")] = r["tgt"]
    return out


def episode(ep: Path, targets: dict, series: bool):
    d = np.load(ep / "sim_state.npz", allow_pickle=True)
    meta = json.loads((ep / "raw_metadata.json").read_text())["sim"]
    A = d["action_raw"].astype(np.float64)
    T = len(A)
    dt = 1 / 30
    res = {"episode": ep.name, "scene_id": meta.get("scene_id"), "seed": meta.get("seed"),
           "verifier": meta.get("verifier_status"), "duration_s": round(T * dt, 2)}
    # ---- one arm at a time
    win, vcmd, vmeas, closed = {}, {}, {}, {}
    for k, s in enumerate(SIDES):
        off = 7 * k
        cmd = A[:, off:off + 7]
        ch = np.abs(np.diff(cmd, axis=0)).max(1) > 1e-7
        idx = np.where(ch)[0]
        win[s] = (int(idx[0]), int(idx[-1]) + 1) if len(idx) else None
        vcmd[s] = np.r_[0.0, np.abs(np.diff(cmd[:, :6], axis=0)).max(1) / dt]
        vmeas[s] = np.abs(d["joint_vel"][:, k, :6]).max(1)
        closed[s] = cmd[:, 6] < 0.5
    one = {"window_s": {s: (None if win[s] is None else [round(win[s][0] * dt, 2), round(win[s][1] * dt, 2)])
                        for s in SIDES}}
    for s in SIDES:
        o = "right" if s == "left" else "left"
        if win[o] is None:
            continue
        a, b = win[o]
        one[f"{s}_idle_max_cmd_speed_rad_s"] = round(float(vcmd[s][a:b + 1].max()), 5)
        one[f"{s}_idle_max_meas_speed_rad_s"] = round(float(vmeas[s][a:b + 1].max()), 4)
    both_mov = (vcmd["left"] > 1e-4) & (vcmd["right"] > 1e-4)
    one["both_cmd_moving_s"] = round(float(both_mov.sum() * dt), 2)
    one["both_grippers_closed_s"] = round(float((closed["left"] & closed["right"]).sum() * dt), 2)
    if win["left"] and win["right"]:
        first = "left" if win["left"][0] < win["right"][0] else "right"
        second = "right" if first == "left" else "left"
        one["first_arm"] = first
        one["handoff_gap_s"] = round((win[second][0] - win[first][1]) * dt, 2)   # >= 0: strictly serial
    res["one_arm"] = one
    # ---- objects
    l6p, l6q = d["link6_pose"][:, :, :3].astype(np.float64), d["link6_pose"][:, :, 3:].astype(np.float64)
    pos, quat = d["obj_pos"].astype(np.float64), d["obj_quat"].astype(np.float64)
    fing = np.clip(d["finger_pos_m"].astype(np.float64).mean(2) / -0.0475, 0, 1)    # (T, 2) normalised opening
    bp, yaw = np.asarray(d["bin_pos"], float), float(d["bin_yaw"])
    Rb = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    vobj = {o.get("asset"): o for o in (meta.get("verifier") or {}).get("objects", [])}
    objs = []
    for j, asset in enumerate(d["obj_assets"]):
        asset = str(asset)
        z0 = pos[0, j, 2]
        up = np.where(pos[:, j, 2] > z0 + 0.03)[0]
        row = {"asset": asset}
        if len(up):
            t0 = int(up[0])
            dist = [float(np.linalg.norm(l6p[t0, k] - pos[t0, j])) for k in range(2)]
            k = int(np.argmin(dist))
            row["arm"] = SIDES[k]
            # lifted interval: from lift-off until it is back below 3 cm over its final resting height or released
            rel0 = qmat(l6q[t0, k]).T @ qmat(quat[t0, j])
            held = np.where(fing[:, k] < 0.5)[0]
            t1 = int(held[held >= t0][-1]) if len(held[held >= t0]) else t0
            # end of the contiguous closed stretch that contains t0
            cl = fing[:, k] < 0.5
            t1 = t0
            while t1 + 1 < T and cl[t1 + 1]:
                t1 += 1
            sw, tl = [], []
            for t in range(t0, t1 + 1):
                rel = qmat(l6q[t, k]).T @ qmat(quat[t, j])
                sw.append(rot_angle_deg(rel0.T @ rel))
                tl.append(float(np.degrees(np.arccos(np.clip(qmat(quat[t, j])[2, 2], -1, 1)))))
            sw, tl = np.asarray(sw), np.asarray(tl)
            row.update(lift_t_s=round(t0 * dt, 2), carry_s=round((t1 - t0) * dt, 2),
                       hold_opening_median=round(float(np.median(fing[t0:t1 + 1, k])), 3),
                       grasp_type=("narrow pinch" if np.median(fing[t0:t1 + 1, k]) < 0.3 else "wide (body wrap)"),
                       max_lift_m=round(float(pos[t0:t1 + 1, j, 2].max() - z0), 3),
                       swing_in_pinch_max_deg=round(float(sw.max()), 1),
                       swing_in_pinch_end_deg=round(float(sw[-1]), 1),
                       tilt_from_upright_max_deg=round(float(tl.max()), 1))
            if series:
                st = np.arange(0, len(sw), 15)
                row["swing_series_deg_0.5s"] = [round(float(x), 1) for x in sw[st]]
                row["tilt_series_deg_0.5s"] = [round(float(x), 1) for x in tl[st]]
        else:
            row["arm"] = None
            row["lifted"] = False
        pf = pos[-1, j]
        pb = Rb.T @ (pf - bp)
        row["final_bin_xyz_m"] = [round(float(x), 3) for x in pb]
        row["final_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(qmat(quat[-1, j])[2, 2], -1, 1)))), 1)
        tgt = targets.get((meta.get("seed"), asset))
        if tgt is not None:
            e = np.asarray(tgt, float)[:2] - pf[:2]
            row["place_err_xy_mm"] = round(float(1000 * np.linalg.norm(e)), 1)
        v = vobj.get(asset)
        if v:
            row["verifier_checks"] = {c: x.get("status") for c, x in v.get("checks", {}).items()}
        objs.append(row)
    res["objects"] = objs
    res["videos"] = {c: str(ep / f"{c}-images-rgb.mp4") for c in ("top_camera", "left_camera", "right_camera")
                     if (ep / f"{c}-images-rgb.mp4").exists()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--series", action="store_true")
    args = ap.parse_args()
    targets = targets_from_logs(args.record_dir)
    rows = [episode(Path(p), targets, args.series) for p in sorted(glob.glob(str(args.record_dir / "raw" / "episode_*")))]
    for r in rows:
        o = r["one_arm"]
        print(f"{r['scene_id']} {r['verifier']} {r['duration_s']}s first={o.get('first_arm')} gap={o.get('handoff_gap_s')}s"
              f" idle cmd L/R={o.get('left_idle_max_cmd_speed_rad_s')}/{o.get('right_idle_max_cmd_speed_rad_s')}"
              f" meas L/R={o.get('left_idle_max_meas_speed_rad_s')}/{o.get('right_idle_max_meas_speed_rad_s')}"
              f" both_moving={o['both_cmd_moving_s']}s both_closed={o['both_grippers_closed_s']}s")
        for b in r["objects"]:
            print("   ", {k: v for k, v in b.items() if not k.endswith("0.5s")})
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
