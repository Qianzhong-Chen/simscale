"""Object-centric jam-station scene generator (pim-object, planning phase).

Builds randomized reset scenes around one TARGET object of the us_mix_dish_real (jam) catalog, in the
same scene schema as the matched scenes (`reset_matched.py --sam3d-bins`), so they run unchanged through
`eval_matched.py --scenes-dir <set>` / `run_reset_policy_verifier.py --scenes-file`.

Randomized per scene (seeded, reproducible):
  * bin type (gray tub / blue crate, SAM 3D versions with the verifier `opening`),
  * bin pose: x, y, yaw over a range that contains every real jam bin pose plus a margin,
  * target pose: x, y anywhere on the reachable table outside the bin, yaw uniform (texture),
  * optional neighbours (multi-object mode, final data only): other jam objects, no overlaps.
Physics, background, table height, workspace and object physics tuning are copied from the matched
scenes, so only the initial state differs from the matched eval.

Leakage guard: a scene is rejected when its target (same identity) lies within EXCLUDE_OBJ_M of that
identity's pose in ANY of the 27 matched scenes while the same bin type lies within EXCLUDE_BIN_M /
EXCLUDE_YAW of the matched bin pose. Training and eval sets use disjoint seed ranges (SPLIT_SEED_BASE).

    ~/miniforge3/envs/yam_lab/bin/python make_object_scenes.py --set-name smoke_v1 \
        --targets white_ring_plate green_cup --bins gray_bin blue_crate --per-cell 5 --split smoke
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
MATCHED_CODE = SRC / "mvp_dish/real2sim/us_mix_dish_real"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(MATCHED_CODE))
import reset_matched as rm  # noqa: E402  (import only; that file is not modified)
from mvp_dish.real2sim.reset_manager.core import verify_reset_scene  # noqa: E402
sys.path.insert(0, str(HERE.parent / "common/splits"))
from near_copy import load_protected, near_copy  # noqa: E402  (shared D2 checker)

JAM = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
MATCHED_SCENES = JAM / "reset_scenes_sam3d_bins"
OUT_ROOT = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/object/scenes")

# Real jam bin poses (27 matched scenes): x 0.666-0.812, y -0.283-0.307, yaw -4.2-4.2 deg. Margin ~2-3 cm / 1 deg.
BIN_X = (0.65, 0.83)
BIN_Y = (-0.31, 0.31)
BIN_YAW_DEG = 5.0
# Real object positions: x 0.372-0.932, y -0.508-0.508; the two at reach ~0.70 m (091502 cups) were never
# placed in real or sim. Sample the table up to REACH_M from the nearer arm base.
OBJ_X = (0.36, 0.95)
OBJ_Y = (-0.52, 0.52)
ARM_BASES = np.array([[0.2525, 0.305], [0.2525, -0.305]])  # left/right base in sim env-local (REAL_TO_SIM)
REACH_M = 0.66
MIN_REACH_M = 0.22  # closest real object: 0.23 m from an arm base
BIN_CLEARANCE_M = 0.03  # target edge to bin outer wall
OBJ_CLEARANCE_M = 0.02  # between objects (multi-object mode)
EXCLUDE_OBJ_M = 0.06
EXCLUDE_BIN_M = 0.06
EXCLUDE_YAW = math.radians(5.0)
# D2 seed namespace (splits/v1.json): pim-object trains on 200000-299999; held-out eval 900000+; 500000+ is the
# unassigned range used only for checks/smokes (never trained on, never evaluated as held-out).
SPLIT_SEED_BASE = {"train": 200_000, "smoke": 500_000, "eval": 900_000}
CELL_STRIDE = 3_000  # 13 objects x 2 bins x 3000 = 78000 < 100000 seeds per namespace
MAX_TRIES = 2000


def load_catalog() -> dict:
    return {a["id"]: a for a in json.loads((JAM / "catalog.json").read_text())["assets"]}


def matched_scenes() -> dict[str, dict]:
    index = json.loads((MATCHED_SCENES / "index.json").read_text())
    return {sid: json.loads((MATCHED_SCENES / f"{sid}.json").read_text()) for sid in sorted(index)}


def exclusion_table(scenes: dict[str, dict]) -> list[dict]:
    rows = []
    for sid, s in scenes.items():
        b = s["bin"]
        for o in s["objects"]:
            rows.append({"scene": sid, "identity": o["asset_id"], "bin": b["asset_id"],
                         "obj_xy": np.array(o["position_m"][:2]), "bin_xy": np.array(b["position_m"][:2]),
                         "bin_yaw": float(b["yaw_rad"])})
    return rows


def near_matched(identity: str, obj_xy, bin_id: str, bin_xy, bin_yaw: float, table: list[dict]) -> str | None:
    for r in table:
        if (r["identity"] == identity and r["bin"] == bin_id
                and np.linalg.norm(r["obj_xy"] - obj_xy) < EXCLUDE_OBJ_M
                and np.linalg.norm(r["bin_xy"] - bin_xy) < EXCLUDE_BIN_M
                and abs(r["bin_yaw"] - bin_yaw) < EXCLUDE_YAW):
            return r["scene"]
    return None


def bin_entry(bin_id: str, catalog: dict, xy, yaw: float) -> dict:
    asset = catalog[bin_id + "_sam3d"]
    z = rm.TABLE_Z_M + 0.001 - asset["bounds_m"][0][2]
    return {"instance_id": "bin_0", "asset_id": bin_id, "asset_class": asset["class"], "usd": str(JAM / asset["usd"]),
            "local_bounds_m": asset["bounds_m"], "position_m": [float(xy[0]), float(xy[1]), z],
            "yaw_rad": float(yaw), "opening": rm.bin_opening(asset)}


def object_entry(identity: str, idx: int, catalog: dict, xy, yaw: float) -> dict:
    asset = catalog[identity]
    z = rm.TABLE_Z_M + rm.DROP_M - asset["bounds_m"][0][2]
    return {"instance_id": f"object_{idx}", "asset_id": identity, "asset_class": asset["class"],
            "usd": str(JAM / asset["usd"]), "local_bounds_m": asset["bounds_m"],
            "position_m": [float(xy[0]), float(xy[1]), z], "yaw_rad": float(yaw), "footprint": "round",
            "physics": rm.tuned_physics(asset["physics"]), "outer_profile_m": asset["geometry"]["outer_profile"]}


def clear_of(entry: dict, others: list[dict], catalog: dict, gap_bin: float, gap_obj: float) -> bool:
    a = rm.footprint(entry, catalog_with_bins(catalog))
    for o in others:
        depth, _ = rm.penetration(rm.footprint(o, catalog_with_bins(catalog)), a)
        gap = gap_bin if o["instance_id"].startswith("bin") else gap_obj
        if depth > -gap:
            return False
    return True


_CAT_CACHE: dict = {}


def catalog_with_bins(catalog: dict) -> dict:
    """rm.footprint looks bins up by asset_id; scenes keep the base id ('gray_bin') with SAM 3D bounds."""
    key = id(catalog)
    if key not in _CAT_CACHE:
        cat = dict(catalog)
        for base in ("gray_bin", "blue_crate"):
            cat[base] = catalog[base + "_sam3d"]
        _CAT_CACHE[key] = cat
    return _CAT_CACHE[key]


def sample_object_pose(rng, identity: str, catalog: dict, workspace) -> tuple[np.ndarray, float]:
    """Yaw first (texture only: all jam objects are round), then xy so the rotated AABB stays on the table
    (verify_reset_scene checks the yaw-rotated bounds against the workspace)."""
    yaw = rng.uniform(0, 2 * math.pi)
    r = catalog[identity]["bounds_m"][1][0]
    h = r * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
    x = rng.uniform(max(OBJ_X[0], workspace[0][0] + h), min(OBJ_X[1], workspace[0][1] - h))
    y = rng.uniform(max(OBJ_Y[0], workspace[1][0] + h), min(OBJ_Y[1], workspace[1][1] - h))
    return np.array([x, y]), yaw


def reachable(xy, band=None) -> bool:
    d = np.linalg.norm(ARM_BASES - xy, axis=1).min()
    lo, hi = band or (MIN_REACH_M, REACH_M)
    return lo <= d <= hi


def make_scene(target: str, bin_id: str, seed: int, n_neighbours: int, catalog: dict, template: dict,
               excl: list[dict], neighbour_pool: list[str], band=None, protected=None) -> dict:
    rng = np.random.default_rng(seed)
    ws = template["workspace_xy_m"]
    rejected = {"reach": 0, "bin_overlap": 0, "near_matched": 0, "neighbour": 0, "preflight": 0, "near_copy": 0}
    for attempt in range(MAX_TRIES):
        bxy = np.array([rng.uniform(*BIN_X), rng.uniform(*BIN_Y)])
        byaw = math.radians(rng.uniform(-BIN_YAW_DEG, BIN_YAW_DEG))
        b = bin_entry(bin_id, catalog, bxy, byaw)
        oxy, oyaw = sample_object_pose(rng, target, catalog, ws)
        if not reachable(oxy, band):
            rejected["reach"] += 1
            continue
        t = object_entry(target, 0, catalog, oxy, oyaw)
        if not clear_of(t, [b], catalog, BIN_CLEARANCE_M, OBJ_CLEARANCE_M):
            rejected["bin_overlap"] += 1
            continue
        hit = near_matched(target, oxy, bin_id, bxy, byaw, excl)
        if hit:
            rejected["near_matched"] += 1
            continue
        objects = [t]
        ok = True
        for k in range(n_neighbours):
            ident = neighbour_pool[rng.integers(len(neighbour_pool))]
            for _ in range(200):
                nxy, nyaw = sample_object_pose(rng, ident, catalog, ws)
                cand = object_entry(ident, k + 1, catalog, nxy, nyaw)
                if reachable(nxy) and clear_of(cand, [b, *objects], catalog, BIN_CLEARANCE_M, OBJ_CLEARANCE_M):
                    objects.append(cand)
                    break
            else:
                ok = False
                break
        if not ok:
            rejected["neighbour"] += 1
            continue
        scene = {k: copy.deepcopy(template[k]) for k in ("schema_version", "object_physics_tuning", "background",
                                                        "table_z_m", "workspace_xy_m")}
        scene.update({"seed": int(seed), "layout_attempt": attempt, "requested_number_of_objects": len(objects),
                      "max_number_of_objects": len(objects), "varying_object_number": False,
                      "requested_object_type": None, "randomize_background": False, "min_pair_gap_m": -1.0,
                      "bin": b, "objects": objects})
        scene["source"] = {
            "episode_id": None, "group": "object_solo" if not n_neighbours else "object_multi",
            "real_outcome": None, "method": "policy_improve/object/make_object_scenes.py",
            "target": target, "bin": bin_id, "seed": int(seed),
            "target_reach_m": float(np.linalg.norm(ARM_BASES - oxy, axis=1).min()),
            "target_side": "left" if oxy[1] > 0 else "right", "target_reach_band_m": band,
            "rejections": rejected,
            "ranges": {"bin_x": BIN_X, "bin_y": BIN_Y, "bin_yaw_deg": BIN_YAW_DEG, "obj_x": OBJ_X, "obj_y": OBJ_Y,
                       "reach_m": [MIN_REACH_M, REACH_M], "bin_clearance_m": BIN_CLEARANCE_M,
                       "exclude": {"obj_m": EXCLUDE_OBJ_M, "bin_m": EXCLUDE_BIN_M,
                                   "yaw_deg": math.degrees(EXCLUDE_YAW)}},
        }
        if verify_reset_scene(scene)["status"] != "pass":
            rejected["preflight"] += 1
            continue
        if protected is not None and near_copy(scene, protected):
            rejected["near_copy"] += 1
            continue
        set_ids = protected.get("set_ids", set()) if protected else set()
        scene["source"]["near_copy_protected"] = sorted(set(protected["scenes"]) - set_ids) if protected else None
        if protected and protected.get("sets"):
            scene["source"]["near_copy_protect_sets"] = protected["sets"]
        return scene
    raise RuntimeError(f"no valid layout for {target}/{bin_id} seed {seed}: {rejected}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set-name", required=True, help="new folder under " + str(OUT_ROOT) + " (never overwritten)")
    p.add_argument("--targets", nargs="+", required=True)
    p.add_argument("--bins", nargs="+", default=["gray_bin", "blue_crate"], choices=["gray_bin", "blue_crate"])
    p.add_argument("--per-cell", type=int, default=5, help="scenes per (target, bin)")
    p.add_argument("--split", choices=sorted(SPLIT_SEED_BASE), default="train")
    p.add_argument("--first-index", type=int, default=0, help="first seed index inside the split")
    p.add_argument("--neighbours", type=int, nargs=2, default=(0, 0), metavar=("MIN", "MAX"),
                   help="extra jam objects per scene (0 0 = single-object development scenes)")
    p.add_argument("--reach-band", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="target distance from the nearer arm base (m); default 0.22-0.66")
    p.add_argument("--include-matched", nargs="*", default=[],
                   help="also copy these matched scenes (reset_scenes_sam3d_bins) into the set, unchanged")
    p.add_argument("--neighbour-pool", nargs="*", default=None, help="restrict neighbour identities")
    p.add_argument("--protect-sets", nargs="*", default=[],
                   help="also reject near-copies of every scene in these scene sets (names under OUT_ROOT), e.g. the "
                        "training sets when generating a held-out eval set")
    args = p.parse_args()

    out = OUT_ROOT / args.set_name
    if out.exists():
        sys.exit(f"{out} exists; scene sets are write-once, pick a new --set-name")
    catalog = load_catalog()
    objects = sorted(a for a, v in catalog.items() if v["kind"] != "bin")
    for t in args.targets:
        if t not in objects:
            sys.exit(f"unknown target {t}; jam objects: {objects}")
    matched = matched_scenes()
    template = matched[next(iter(matched))]
    excl = exclusion_table(matched)
    # D2 near-copy rule (6 cm, 6 cm / 5 deg) via the shared checker, protecting E1 + F7, tightened to all 27 matched
    protected = load_protected(session="pim-object", extra=sorted(matched))
    if args.protect_sets:
        set_scenes = {}
        for name in args.protect_sets:
            files = sorted((OUT_ROOT / name).glob("*__s*.json"))
            if not files:
                sys.exit(f"--protect-sets {name}: no scenes under {OUT_ROOT / name}")
            set_scenes.update({f.stem: json.loads(f.read_text()) for f in files})
        protected["scenes"].update(set_scenes)
        protected["set_ids"], protected["sets"] = set(set_scenes), list(args.protect_sets)
    pool = args.neighbour_pool or objects
    band = tuple(args.reach_band) if args.reach_band else None
    out.mkdir(parents=True)
    index = {}
    base = SPLIT_SEED_BASE[args.split]
    for ti, target in enumerate(args.targets):
        for bi, bin_id in enumerate(args.bins):
            for k in range(args.per_cell):
                # seed = split base + stable per-(target, bin) offset + index: disjoint across splits and cells
                assert args.first_index + k < CELL_STRIDE
                seed = base + (objects.index(target) * 2 + ["gray_bin", "blue_crate"].index(bin_id)) * CELL_STRIDE \
                    + args.first_index + k
                rng = np.random.default_rng(seed + 7)
                n_nb = int(rng.integers(args.neighbours[0], args.neighbours[1] + 1))
                scene = make_scene(target, bin_id, seed, n_nb, catalog, template, excl, pool, band, protected)
                check = verify_reset_scene(scene)
                sid = f"{target}__{bin_id}__s{seed:06d}"
                scene["source"]["scene_id"] = sid
                scene["source"]["split"] = args.split
                (out / f"{sid}.json").write_text(json.dumps(scene, indent=1))
                index[sid] = {"group": scene["source"]["group"], "objects": [o["asset_id"] for o in scene["objects"]],
                              "bin": bin_id, "target": target, "seed": seed, "split": args.split,
                              "preflight": check["status"], "reasons": check["reasons"],
                              "target_xy": scene["objects"][0]["position_m"][:2],
                              "bin_xy_yaw": [*scene["bin"]["position_m"][:2], scene["bin"]["yaw_rad"]],
                              "target_reach_m": round(scene["source"]["target_reach_m"], 3),
                              "rejections": scene["source"]["rejections"]}
                print(f"{sid} {check['status']} reach={scene['source']['target_reach_m']:.2f} "
                      f"{scene['source']['rejections']} {check['reasons']}")
    for sid in args.include_matched:
        scene = copy.deepcopy(matched[sid])
        scene["source"]["included_by"] = "make_object_scenes.py --include-matched (unchanged matched scene)"
        (out / f"{sid}.json").write_text(json.dumps(scene, indent=1))
        index[sid] = {"group": "matched", "objects": [o["asset_id"] for o in scene["objects"]],
                      "bin": scene["bin"]["asset_id"], "target": None, "seed": None, "split": "matched",
                      "preflight": "pass", "reasons": []}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "README.md").write_text(
        f"# {args.set_name}\n\nGenerated by `src/mvp_dish/policy_improve/object/make_object_scenes.py` "
        f"(pim-object). Args: `{' '.join(sys.argv[1:])}`.\n\n{len(index)} scenes; split `{args.split}`; "
        f"write-once. Same schema/physics as `reset_scenes_sam3d_bins`; run with "
        f"`eval_matched.py --scenes-dir {out}`.\n")
    fails = [s for s, v in index.items() if v["preflight"] != "pass"]
    print(f"wrote {len(index)} scenes to {out}; preflight failures: {fails}")


if __name__ == "__main__":
    main()
