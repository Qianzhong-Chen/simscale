"""Scenario-centric perturbations of the real-failed matched jam scenes (pim-scenario, planning phase).

Each output scene is one matched real-fail scene (`reset_scenes_sam3d_bins/<sid>.json`) with its initial state
perturbed, in the same schema, so it runs unchanged through `eval_matched.py --scenes-dir <set> --episodes <ids>`.

Tiers (per-scene seed -> reproducible; train / eval use disjoint seed ranges, see SPLIT_SEED_BASE):
  t0  exact layout; only physics DR (policy noise gives the rollout spread)
  t1  near: object xy within a 3 cm disc, yaw U(-pi, pi) (round objects: texture only),
      bin xy +-2 cm, bin yaw +-3 deg, physics DR
  t2  wide: object xy within a 6 cm disc, bin xy +-4 cm, bin yaw +-5 deg, physics DR, plus
      p=0.3 swap the positions of two same-class objects (order/assignment change) and
      p=0.2 drop one object (sub-scenario)
  fs  failure-state start: t1, plus the objects the real robot had already placed (PRESTATE) start
      flat inside the bin (bin-local pose +-2 cm), so collection never manipulates them
Physics DR (all tiers): per object mass x U(0.85, 1.15), static and dynamic friction x U(0.85, 1.15)
(dynamic <= static kept), around the matched eval's tuned values.
Every scene is certified with reset_manager.core.verify_reset_scene and a footprint clearance check
(objects >= 1 cm apart and >= 2 cm from the bin's outer rim, all inside the workspace).

    ~/miniforge3/envs/yam_lab/bin/python perturb_scenes.py --set-name smoke_v0 --tier t1 --split smoke \
        --per-scene 4 --episodes 083755_665_2062feba ...
Output: /nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario/scenes/<set>/<sid>__<tier>_s<seed>.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]
sys.path.insert(0, str(SRC))
from mvp_dish.real2sim.reset_manager.core import verify_reset_scene  # noqa: E402  (import only)

MATCHED = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins")
OUT_ROOT = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario/scenes")
REAL_FAIL = ["083755_665_2062feba", "085155_456_66c122ed", "085952_579_512f016d", "090215_558_4658e785",
             "091218_850_64f29a65", "091502_838_b7bdf76d", "092040_719_7324bcab"]
TIERS = {
    "t0": dict(obj_r=0.0, bin_xy=0.0, bin_yaw_deg=0.0, yaw=False, swap_p=0.0, drop_p=0.0, prestate=False),
    "t1": dict(obj_r=0.03, bin_xy=0.02, bin_yaw_deg=3.0, yaw=True, swap_p=0.0, drop_p=0.0, prestate=False),
    "t2": dict(obj_r=0.06, bin_xy=0.04, bin_yaw_deg=5.0, yaw=True, swap_p=0.3, drop_p=0.2, prestate=False),
    # failure-state start: t1 jitter, plus the objects the real robot had already placed start inside the bin
    "fs": dict(obj_r=0.03, bin_xy=0.02, bin_yaw_deg=3.0, yaw=True, swap_p=0.0, drop_p=0.0, prestate=True),
}
# Objects already in the bin at the real failure (from review/<id>.md), as bin-local (x, y) in metres.
# 091502: the right arm placed the small mustard plate in the tub (~24 s); cups and bowl were never attempted.
PRESTATE = {"091502_838_b7bdf76d": {"mustard_plate_small": (0.0, -0.10)}}
PRESTATE_JITTER_M = 0.02
PRESTATE_LIFT_M = 0.003  # spawn gap above the bin's inner floor
PHYS = (0.85, 1.15)
# sweep_plan_v2 D2: scenario training seeds 100000-199999; held-out eval perturbations 900000+.
SPLIT_SEED_BASE = {"train": 100_000, "probe": 110_000, "smoke": 500_000, "eval": 900_000}
OBJ_GAP_M, BIN_GAP_M, MAX_TRIES = 0.01, 0.02, 500


def radius(entry: dict) -> float:
    lo, hi = entry["local_bounds_m"]
    return max(abs(v) for v in (*lo[:2], *hi[:2]))


def gaps(scene: dict, skip: frozenset = frozenset()) -> tuple[float, float, float]:
    """(min object-to-bin-outer-rim gap, min object-object gap, min workspace margin), round footprints.
    Objects whose asset_id is in `skip` (pre-placed inside the bin) are left out."""
    (x0, x1), (y0, y1) = scene["workspace_xy_m"]
    b = scene["bin"]
    c, s = math.cos(b["yaw_rad"]), math.sin(b["yaw_rad"])
    half = np.array(b["opening"]["outer_half_xy_m"])
    objs = [o for o in scene["objects"] if o["asset_id"] not in skip]
    bin_gap = obj_gap = ws = math.inf
    for i, o in enumerate(objs):
        p, r = np.array(o["position_m"][:2]), radius(o)
        ws = min(ws, p[0] - r - x0, x1 - p[0] - r, p[1] - r - y0, y1 - p[1] - r)
        d = p - np.array(b["position_m"][:2])
        local = np.abs([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        outside = np.maximum(local - half, 0.0)
        # signed distance from the footprint circle to the bin's outer rectangle (negative = overlap)
        bin_gap = min(bin_gap, (np.linalg.norm(outside) if outside.any() else -float(np.min(half - local))) - r)
        for o2 in objs[i + 1:]:
            obj_gap = min(obj_gap, float(np.linalg.norm(p - np.array(o2["position_m"][:2]))) - r - radius(o2))
    return bin_gap, obj_gap, ws


def clear(scene: dict, base: dict, skip: frozenset = frozenset()) -> bool:
    """Clearances at least the defaults, or as tight as the real (base) layout already was, minus 2 mm.
    Keeps scenario features such as 091218's white ring plate tucked against the tub."""
    b_bin, b_obj, _ = gaps(base, skip)
    bin_gap, obj_gap, ws = gaps(scene, skip)
    return (ws >= 0 and bin_gap >= min(BIN_GAP_M, b_bin - 0.002) and
            obj_gap >= min(OBJ_GAP_M, b_obj - 0.002))


def perturb(base: dict, sid: str, tier: str, seed: int) -> dict:
    t = TIERS[tier]
    rng = np.random.default_rng(seed)
    for attempt in range(MAX_TRIES):
        sc = copy.deepcopy(base)
        log = {"swap": None, "drop": None, "objects": []}
        objs = sc["objects"]
        if t["swap_p"] and rng.random() < t["swap_p"]:
            by_class: dict[str, list[int]] = {}
            for i, o in enumerate(objs):
                by_class.setdefault(o["asset_class"], []).append(i)
            pairs = [v for v in by_class.values() if len(v) >= 2]
            if pairs:
                i, j = rng.choice(pairs[rng.integers(len(pairs))], 2, replace=False)
                objs[i]["position_m"][:2], objs[j]["position_m"][:2] = objs[j]["position_m"][:2], objs[i]["position_m"][:2]
                log["swap"] = [objs[i]["asset_id"], objs[j]["asset_id"]]
        if t["drop_p"] and len(objs) > 1 and rng.random() < t["drop_p"]:
            k = int(rng.integers(len(objs)))
            log["drop"] = objs.pop(k)["asset_id"]
            for n, o in enumerate(objs):
                o["instance_id"] = f"object_{n}"
            sc["requested_number_of_objects"] = sc["max_number_of_objects"] = len(objs)
        b = sc["bin"]
        b["position_m"][0] += float(rng.uniform(-t["bin_xy"], t["bin_xy"]))
        b["position_m"][1] += float(rng.uniform(-t["bin_xy"], t["bin_xy"]))
        b["yaw_rad"] = float(b.get("yaw_rad", 0.0) + math.radians(rng.uniform(-t["bin_yaw_deg"], t["bin_yaw_deg"])))
        pre = PRESTATE.get(sid, {}) if t["prestate"] else {}
        for o in objs:
            if o["asset_id"] in pre:
                # pre-placed inside the (perturbed) bin, flat on the inner floor
                lx, ly = (v + float(rng.uniform(-PRESTATE_JITTER_M, PRESTATE_JITTER_M))
                          for v in pre[o["asset_id"]])
                cb, sb = math.cos(b["yaw_rad"]), math.sin(b["yaw_rad"])
                o["position_m"][0] = b["position_m"][0] + cb * lx - sb * ly
                o["position_m"][1] = b["position_m"][1] + sb * lx + cb * ly
                o["position_m"][2] = b["position_m"][2] + b["opening"]["floor_z_m"] + PRESTATE_LIFT_M
                o["pim_prestate"] = {"bin_local_xy_m": [lx, ly]}
                rr = 0.0
            else:
                rr, th = t["obj_r"] * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
                o["position_m"][0] += rr * math.cos(th)
                o["position_m"][1] += rr * math.sin(th)
            if t["yaw"]:
                o["yaw_rad"] = float(rng.uniform(-math.pi, math.pi))
            ph = o["physics"]
            ms, fs, fd = (float(rng.uniform(*PHYS)) for _ in range(3))
            ph["mass_kg"] *= ms
            ph["static_friction"] *= fs
            ph["dynamic_friction"] = min(ph["dynamic_friction"] * fd, ph["static_friction"])
            ph["pim_scenario_dr"] = {"mass": ms, "static": fs, "dynamic": fd}
            log["objects"].append({"asset": o["asset_id"], "dxy_m": rr, "yaw_rad": o["yaw_rad"]})
        if not clear(sc, base, frozenset(pre)):
            continue
        cert = verify_reset_scene(sc)
        if cert["status"] != "pass":
            continue
        sc["seed"], sc["layout_attempt"] = int(seed), attempt
        sc["source"] = {**base["source"], "pim_scenario": {"base_scene": sid, "tier": tier, "seed": int(seed),
                                                            "attempt": attempt, "prestate": sorted(pre), **log}}
        return sc
    raise RuntimeError(f"{sid} {tier} seed {seed}: no valid layout in {MAX_TRIES} tries")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-name", required=True)
    ap.add_argument("--tier", choices=sorted(TIERS), required=True)
    ap.add_argument("--split", choices=sorted(SPLIT_SEED_BASE), required=True)
    ap.add_argument("--per-scene", type=int, default=4)
    ap.add_argument("--episodes", nargs="*", default=REAL_FAIL)
    ap.add_argument("--seed-offset", type=int, default=0, help="first n within the scene's 1000-seed block")
    args = ap.parse_args()
    if args.per_scene + args.seed_offset > 1000:
        raise SystemExit("per-scene seed block is 1000 wide")
    out = OUT_ROOT / args.set_name
    if out.exists():
        raise SystemExit(f"{out} exists; scene sets are write-once, pick a new --set-name")
    out.mkdir(parents=True)
    index = {}
    for k, sid in enumerate(args.episodes):
        base = json.loads((MATCHED / f"{sid}.json").read_text())
        for n in range(args.per_scene):
            seed = SPLIT_SEED_BASE[args.split] + 1000 * REAL_FAIL.index(sid) + args.seed_offset + n
            sc = perturb(base, sid, args.tier, seed)
            name = f"{sid}__{args.tier}_s{seed}"
            (out / f"{name}.json").write_text(json.dumps(sc, indent=1))
            index[name] = {"base": sid, "tier": args.tier, "split": args.split, "seed": seed,
                           "objects": [o["asset_id"] for o in sc["objects"]], **sc["source"]["pim_scenario"]}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps({"set": str(out), "scenes": len(index)}))


if __name__ == "__main__":
    main()
