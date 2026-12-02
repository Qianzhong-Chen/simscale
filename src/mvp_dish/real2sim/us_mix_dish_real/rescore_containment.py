"""Re-score finished matched runs with the revised `inside_bin` rules, from their saved final states.

Three scorings per rollout, all through the repo verifier (`verify_episode`):
  as_run         the status recorded during the run (outer rectangle, bin yaw ignored)
  yaw_fixed      the same outer-rectangle rule evaluated in the bin's own frame
  opening        the contract's bin_opening_rule (inner opening, wall penetration, rim resting, stacks)

Limits: a run stopped each rollout as soon as the old rule passed, so a rollout re-scored here is judged at the
state where the old rule stopped it (or at its time limit); under a different rule the policy would have kept
going. Re-scored rates are therefore estimates; new runs judge online.

    ~/miniforge3/envs/yam_lab/bin/python rescore_containment.py <run dir> [<run dir> ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from reset_matched import bin_opening  # noqa: E402
from mvp_dish.real2sim.reset_manager.geometry import (bin_opening_containment, projected_bin_containment,  # noqa: E402
                                                      round_bounds_xy, to_bin_frame)
from mvp_dish.real2sim.verifier import verify_episode  # noqa: E402
from mvp_dish.real2sim.verifier.vectorized import DEFAULT_CONTRACT  # noqa: E402

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
CONTRACT = json.loads(DEFAULT_CONTRACT.read_text())
RULE = next(r for r in CONTRACT["required_outcomes"] if r["id"] == "inside_bin")
TOL = float(RULE["projected_bounds_overhang_tolerance_m"])
PEN = float(RULE["bin_opening_rule"]["penetration_tolerance_m"])
BAND = float(RULE["bin_opening_rule"]["rim_band_m"])


def rescore_episode(ep: Path, catalog: dict) -> dict:
    scene = json.loads((ep / "asset.json").read_text())
    result = json.loads((ep / "result.json").read_text())
    evidence = json.loads((ep / "evidence.json").read_text())
    objs = scene["objects"]
    origin = (np.array(result["initial_xyz_w_m"]) - np.array([o["position_m"] for o in objs]))[:, :2].mean(0)
    b = scene["bin"]
    yaw = float(b.get("yaw_rad", 0.0))
    opening = bin_opening(catalog[b["asset_id"]])
    poses = []
    for o, fin in zip(objs, result["final_xyz_w_m"]):
        poses.append({"xyz": [fin[0] - origin[0], fin[1] - origin[1], fin[2]],
                      "quat_wxyz": evidence[o["instance_id"]]["final_quaternion_wxyz"],
                      "rings": catalog[o["asset_id"]]["geometry"]["outer_profile"],
                      "local_bounds_m": o["local_bounds_m"]})
    out = {"episode": scene["source"]["episode_id"].removeprefix("episode_20261116_"),
           "group": scene["source"]["group"], "repeat": scene["source"].get("repeat"), "dir": str(ep),
           "elapsed_s": result["elapsed_sim_s"], "as_run": result["verifier"]["status"], "objects": []}
    ev_yaw, ev_open = {}, {}
    for j, (o, p) in enumerate(zip(objs, poses)):
        base = dict(evidence[o["instance_id"]])
        height_ok = scene["table_z_m"] + .002 < p["xyz"][2] < scene["table_z_m"] + .4
        pos_b, quat_b = to_bin_frame(p["xyz"], p["quat_wxyz"], b["position_m"], yaw)
        bounds = round_bounds_xy(pos_b, quat_b, o["local_bounds_m"])
        fp, overhang = projected_bin_containment(bounds, pos_b[:2], b["local_bounds_m"][0][:2], b["local_bounds_m"][1][:2], TOL)
        st_yaw = fp if fp == "fail" or height_ok else "unknown"
        ev_yaw[o["instance_id"]] = {**base, "projected_bounds_containment": st_yaw, "inside_bin": st_yaw == "pass",
                                    "bounding_box_overhang_m": overhang}
        st_open, flags, metrics = bin_opening_containment(poses, j, b["position_m"], yaw, opening,
                                                          penetration_tolerance_m=PEN, rim_band_m=BAND)
        if st_open == "pass" and not height_ok:
            st_open = "unknown"
        ev_open[o["instance_id"]] = {**base, "projected_bounds_containment": st_open, "inside_bin": st_open == "pass",
                                     "containment_rule": "sim_bin_opening_rule", "containment_flags": flags, **metrics}
        out["objects"].append({"asset": o["asset_id"], "as_run": base.get("projected_bounds_containment"),
                               "yaw_fixed": st_yaw, "opening": st_open, "flags": flags, **metrics})
    v_yaw = verify_episode(scene, ev_yaw, contract=CONTRACT)
    v_open = verify_episode(scene, ev_open, contract=CONTRACT)
    out["yaw_fixed"], out["opening"] = v_yaw["status"], v_open["status"]
    # per-object final verdicts under the opening rule (all checks combined)
    for row, vo in zip(out["objects"], v_open["objects"]):
        row["opening_object_status"] = vo["status"]
    out["opening_objects_pass"] = sum(r["opening_object_status"] == "pass" for r in out["objects"])
    out["physics_fault"] = any("wall_penetration" in r["flags"] for r in out["objects"])
    return out


def metrics(rows: list[dict], key: str, real: dict) -> dict:
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["episode"]].append(r)
    rate = {sid: float(np.mean([r[key] == "pass" for r in rs])) for sid, rs in by_ep.items()}
    group = {sid: rs[0]["group"] for sid, rs in by_ep.items()}
    pos = [rate[s] for s in rate if real[s]["episode_success"]]
    neg = [rate[s] for s in rate if not real[s]["episode_success"]]
    auc = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
    return {"groups": {g: round(float(np.mean([rate[s] for s in rate if group[s] == g])), 3) for g in ("solo", "success", "fail")},
            "agreement": f"{sum((rate[s] > 0.5) == real[s]['episode_success'] for s in rate)}/{len(rate)}",
            "auc": round(auc, 3), "statuses": dict(Counter(r[key] for r in rows)), "per_scene": rate}


def main() -> None:
    catalog = {a["id"]: a for a in json.loads((ASSETS / "catalog.json").read_text())["assets"]}
    real = json.loads((ASSETS / "metadata/real_outcomes.json").read_text())["episodes"]
    for run in map(Path, sys.argv[1:]):
        rows = [rescore_episode(ep, catalog) for ep in sorted(run.glob("*/episode_*"))
                if (ep / "result.json").exists() and (ep / "evidence.json").exists()]
        flags = Counter(f for r in rows for o in r["objects"] for f in o["flags"])
        summary = {"run": str(run), "rollouts": len(rows), "rule": RULE["bin_opening_rule"],
                   "scorings": {k: metrics(rows, k, real) for k in ("as_run", "yaw_fixed", "opening")},
                   "opening_flags": dict(flags), "rollouts_with_wall_penetration": sum(r["physics_fault"] for r in rows),
                   "changed_as_run_to_opening": dict(Counter(f"{r['as_run']}->{r['opening']}" for r in rows
                                                             if r["as_run"] != r["opening"])),
                   "rows": rows}
        out = run / "rescore_bin_opening.json"
        out.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"\n{run.name}: {len(rows)} rollouts -> {out}")
        for k, m in summary["scorings"].items():
            print(f"  {k:10s} solo {m['groups']['solo']:.2f}  success {m['groups']['success']:.2f}  "
                  f"fail {m['groups']['fail']:.2f}  agreement {m['agreement']}  AUC {m['auc']}  {m['statuses']}")
        print("  opening flags:", dict(flags), " rollouts with wall penetration:", summary["rollouts_with_wall_penetration"])
        print("  changes as_run -> opening:", summary["changed_as_run_to_opening"])


if __name__ == "__main__":
    main()
