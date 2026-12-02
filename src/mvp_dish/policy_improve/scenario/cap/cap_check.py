"""Per-episode check of exported CaP episodes against the lead's guard: every commanded joint's speed and acceleration
(action-{left,right}-pos.npy, 30 Hz) within the real teleop moving-sample p95 caps over the whole episode
(scenario/teleop_kin_limits.json "caps"; all samples checked, no tolerance). Also lists verdict / time-to-pass.

    ~/miniforge3/envs/yam_lab/bin/python cap_check.py <record_dir> [--json out.json]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

CAPS = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/teleop_kin_limits.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--run", help="only episodes of this record_drive run name")
    args = ap.parse_args()
    caps = json.loads(CAPS.read_text())["caps"]
    rows = []
    for ep in sorted(glob.glob(str(args.record_dir / "place_the_mixed_dishes_into_the_plastic_bin" / "episode_*"))):
        meta = json.loads((Path(ep) / "metadata.json").read_text())
        sim = meta.get("sim", {})
        if args.run and f"/runs/{args.run}/" not in str(sim.get("batch", {}).get("output_dir", "")) + "/":
            continue
        worst = 0.0
        for s in ("left", "right"):
            q = np.load(f"{ep}/action-{s}-pos.npy")[:, :6].astype(np.float64)
            v = np.abs(np.diff(q, axis=0)) * 30
            a = np.abs(np.diff(q, n=2, axis=0)) * 900
            vc = np.array([caps[s][f"joint{j+1}"]["speed_rad_s"] for j in range(6)])
            ac = np.array([caps[s][f"joint{j+1}"]["acc_rad_s2"] for j in range(6)])
            worst = max(worst, float((v / vc).max()), float((a / ac).max()))
        rows.append({"episode": Path(ep).name, "scene_id": sim.get("scene_id"), "seed": sim.get("seed"),
                     "verdict": sim.get("verifier_status"), "time_to_pass_s": sim.get("time_to_pass_s"),
                     "max_ratio_to_cap": round(worst, 3), "within_caps": worst <= 1.0,
                     "expert_sha256": (sim.get("policy") or {}).get("module_sha256"),
                     "asset_defects": (sim.get("policy") or {}).get("asset_defects")})
    for r in rows:
        print(f"{r['episode']} {r['scene_id']} {r['verdict']} ttp={r['time_to_pass_s']} cap_ratio={r['max_ratio_to_cap']}"
              f" {'OK' if r['within_caps'] else 'OVER'}")
    good = [r for r in rows if r["verdict"] == "pass" and r["within_caps"]]
    print(f"exported (kept) {len(rows)}; verifier pass and within caps: {len(good)}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
