"""Combo scene generator for object RS (pim-object, 2026-11-18): random start layouts with 1-3 distinct jam dishes in
one bin (user: "more initialization combination of 1-3 assets and make the dataset to ~5 hours").

Built on make_object_scenes.py (same schema, physics, table and start-pose ranges as the collect_r0 scenes):
  * scene i gets n = counts[i % len(counts)] dishes and bin bins[(i // len(counts)) % 2], so every dish count is
    split evenly over the gray tub and the blue crate;
  * the n dishes are distinct, drawn without replacement with weights (default: the 10 objrs dishes x2, the other 3
    jam dishes x1);
  * bin pose, dish poses, reach band, clearances and the 27-matched-scene leakage guard (applied to every dish) are
    make_object_scenes' values; the shared D2 near-copy checker protects E1 + F7 + all 27 matched scenes plus every
    scene of the --protect-dirs sets (held-out eval sets);
  * bins are the black-bin-fixed v2 SAM 3D USDs (bin_v2_scenes.V1_TO_V2), written directly;
  * seed of scene i = --first-seed + i; refuses any seed already used by a scene set under OUT_ROOT, and seeds outside
    the pim-object training namespace 200000-299999 (splits v1.json).

    ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/object/make_combo_scenes.py \
        --set-name rs_combo_v1 --scenes 420 --first-seed 280000 \
        --protect-dirs <object scenes>/objrs_eval_v2 <scenario scenes>/f7_heldout_eval_t1_v1

Writes <OUT_ROOT>/<set-name>/{<scene_id>.json, index.json, README.md}; scene ids combo<n>__<bin>__s<seed>; index
entries carry the round (scene index // --round-size) so a set can be run in rounds. Write-once.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import make_object_scenes as mos  # noqa: E402  (reused, not modified)
from bin_v2_scenes import V1_TO_V2  # noqa: E402

WEAK = ["navy_plate", "green_bowl", "orange_cup", "red_bowl", "dark_tumbler", "white_ring_plate",
        "mustard_plate_small", "jade_plate", "teal_saucer", "green_cup"]  # the 10 objrs targets
TRAIN_NS = (200_000, 299_999)  # pim-object training seed namespace (splits v1.json)


def used_seeds() -> dict[int, str]:
    seen = {}
    for idx in glob.glob(str(mos.OUT_ROOT / "*" / "index.json")):
        for v in json.loads(Path(idx).read_text()).values():
            if v.get("seed") is not None:
                seen[int(v["seed"])] = Path(idx).parent.name
    return seen


def make_combo_scene(dishes: list[str], bin_id: str, seed: int, catalog: dict, template: dict, excl: list[dict],
                     protected: dict) -> dict:
    rng = np.random.default_rng(seed)
    ws = template["workspace_xy_m"]
    rejected = {"dish": 0, "preflight": 0, "near_copy": 0}
    for attempt in range(mos.MAX_TRIES):
        bxy = np.array([rng.uniform(*mos.BIN_X), rng.uniform(*mos.BIN_Y)])
        byaw = math.radians(rng.uniform(-mos.BIN_YAW_DEG, mos.BIN_YAW_DEG))
        b = mos.bin_entry(bin_id, catalog, bxy, byaw)
        objects = []
        for k, ident in enumerate(dishes):
            for _ in range(200):
                xy, yaw = mos.sample_object_pose(rng, ident, catalog, ws)
                if not mos.reachable(xy) or mos.near_matched(ident, xy, bin_id, bxy, byaw, excl):
                    continue
                cand = mos.object_entry(ident, k, catalog, xy, yaw)
                if mos.clear_of(cand, [b, *objects], catalog, mos.BIN_CLEARANCE_M, mos.OBJ_CLEARANCE_M):
                    objects.append(cand)
                    break
            else:
                break
        if len(objects) < len(dishes):
            rejected["dish"] += 1
            continue
        scene = {k: copy.deepcopy(template[k]) for k in ("schema_version", "object_physics_tuning", "background",
                                                        "table_z_m", "workspace_xy_m")}
        scene.update({"seed": int(seed), "layout_attempt": attempt, "requested_number_of_objects": len(objects),
                      "max_number_of_objects": len(objects), "varying_object_number": False,
                      "requested_object_type": None, "randomize_background": False, "min_pair_gap_m": -1.0,
                      "bin": b, "objects": objects})
        reach = [float(np.linalg.norm(mos.ARM_BASES - np.array(o["position_m"][:2]), axis=1).min()) for o in objects]
        scene["source"] = {
            "episode_id": None, "group": "object_combo", "real_outcome": None,
            "method": "policy_improve/object/make_combo_scenes.py", "target": dishes[0], "dishes": list(dishes),
            "n_dishes": len(dishes), "bin": bin_id, "seed": int(seed), "dish_reach_m": [round(r, 3) for r in reach],
            "rejections": rejected,
            "ranges": {"bin_x": mos.BIN_X, "bin_y": mos.BIN_Y, "bin_yaw_deg": mos.BIN_YAW_DEG, "obj_x": mos.OBJ_X,
                       "obj_y": mos.OBJ_Y, "reach_m": [mos.MIN_REACH_M, mos.REACH_M],
                       "bin_clearance_m": mos.BIN_CLEARANCE_M, "obj_clearance_m": mos.OBJ_CLEARANCE_M,
                       "exclude": {"obj_m": mos.EXCLUDE_OBJ_M, "bin_m": mos.EXCLUDE_BIN_M,
                                   "yaw_deg": math.degrees(mos.EXCLUDE_YAW)}},
        }
        if mos.verify_reset_scene(scene)["status"] != "pass":
            rejected["preflight"] += 1
            continue
        if mos.near_copy(scene, protected):
            rejected["near_copy"] += 1
            continue
        scene["source"]["near_copy_protect_sets"] = protected.get("sets", [])
        v1 = scene["bin"]["usd"]
        if v1 not in V1_TO_V2:
            raise RuntimeError(f"bin usd {v1} is not a v1 SAM 3D bin")
        scene["bin"]["usd"] = V1_TO_V2[v1]
        return scene
    raise RuntimeError(f"no valid layout for {dishes}/{bin_id} seed {seed}: {rejected}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set-name", required=True, help="new folder under " + str(mos.OUT_ROOT) + " (never overwritten)")
    p.add_argument("--scenes", type=int, required=True)
    p.add_argument("--first-seed", type=int, required=True)
    p.add_argument("--counts", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--bins", nargs=2, default=["gray_bin", "blue_crate"])
    p.add_argument("--weak-weight", type=float, default=2.0, help="draw weight of the 10 objrs dishes (others 1)")
    p.add_argument("--round-size", type=int, default=140)
    p.add_argument("--protect-dirs", nargs="*", default=[], help="scene-set folders whose scenes are also protected")
    args = p.parse_args()

    out = mos.OUT_ROOT / args.set_name
    if out.exists():
        sys.exit(f"{out} exists; scene sets are write-once, pick a new --set-name")
    seeds = range(args.first_seed, args.first_seed + args.scenes)
    if seeds[0] < TRAIN_NS[0] or seeds[-1] > TRAIN_NS[1]:
        sys.exit(f"seeds {seeds[0]}-{seeds[-1]} leave the pim-object training namespace {TRAIN_NS}")
    clash = {s: n for s, n in used_seeds().items() if s in seeds}
    if clash:
        sys.exit(f"{len(clash)} seeds already used, e.g. {sorted(clash.items())[:5]}")
    catalog = mos.load_catalog()
    dishes = sorted(a for a, v in catalog.items() if v["kind"] != "bin")
    assert set(WEAK) <= set(dishes), set(WEAK) - set(dishes)
    w = np.array([args.weak_weight if d in WEAK else 1.0 for d in dishes])
    w = w / w.sum()
    matched = mos.matched_scenes()
    template = matched[next(iter(matched))]
    excl = mos.exclusion_table(matched)
    protected = mos.load_protected(session="pim-object", extra=sorted(matched))
    sets = []
    for d in args.protect_dirs:
        files = [f for f in sorted(Path(d).glob("*.json")) if f.name != "index.json"]
        if not files:
            sys.exit(f"--protect-dirs {d}: no scene files")
        protected["scenes"].update({f"{Path(d).name}/{f.stem}": json.loads(f.read_text()) for f in files})
        sets.append(str(d))
    protected["sets"] = sets
    out.mkdir(parents=True)
    index = {}
    for i, seed in enumerate(seeds):
        n = args.counts[i % len(args.counts)]
        bin_id = args.bins[(i // len(args.counts)) % 2]
        pick = list(np.random.default_rng(seed + 11).choice(dishes, size=n, replace=False, p=w))
        scene = make_combo_scene(pick, bin_id, seed, catalog, template, excl, protected)
        check = mos.verify_reset_scene(scene)
        sid = f"combo{n}__{bin_id}__s{seed:06d}"
        scene["source"].update({"scene_id": sid, "split": "train", "round": i // args.round_size})
        (out / f"{sid}.json").write_text(json.dumps(scene, indent=1))
        index[sid] = {"group": "object_combo", "objects": [o["asset_id"] for o in scene["objects"]], "n_dishes": n,
                      "bin": bin_id, "bin_usd": Path(scene["bin"]["usd"]).name, "target": pick[0], "seed": seed,
                      "split": "train", "round": i // args.round_size, "preflight": check["status"],
                      "reasons": check["reasons"], "dish_reach_m": scene["source"]["dish_reach_m"],
                      "bin_xy_yaw": [*scene["bin"]["position_m"][:2], scene["bin"]["yaw_rad"]],
                      "rejections": scene["source"]["rejections"]}
        print(f"{sid} {check['status']} {pick} {scene['source']['rejections']}", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    per = {}
    for v in index.values():
        for o in v["objects"]:
            per[o] = per.get(o, 0) + 1
    (out / "README.md").write_text(
        f"# {args.set_name}\n\nGenerated by `src/mvp_dish/policy_improve/object/make_combo_scenes.py` (pim-object). "
        f"Args: `{' '.join(sys.argv[1:])}`.\n\n{len(index)} scenes, seeds {seeds[0]}-{seeds[-1]} (train), "
        f"dish counts {args.counts} in turn, bins alternating, v2 SAM 3D bins; write-once.\n\n"
        f"Dish appearances: {json.dumps(dict(sorted(per.items())))}\n")
    fails = [s for s, v in index.items() if v["preflight"] != "pass"]
    print(f"wrote {len(index)} scenes to {out}; preflight failures: {fails}; dish appearances: {per}")


if __name__ == "__main__":
    main()
