"""Single-dish collection scenes for the AlphaNIST-J v2 expert (pim-alphanist, 2026-11-18).

One jam dish per scene, in the v2 bins (gray_bin_sam3d_v2, blue_crate_sam3d_v2), placed inside the anj_v2 training
layout (config/anj_v2.yaml env.randomization, the 013704 sampler): object centre uniform in plate_xy, bin centre
uniform in bin_xy, no bin yaw, the arm nearest the object, footprints separated by `clearance` on x or y (training
AABBs from the an_j_v1 catalog) and both centres within max_arm_reach_xy of that arm (anj/layout.py
sample_layouts_nearest's rule). Scene schema, physics, table and workspace come from object/make_object_scenes.py
(object_entry / bin_entry, reused unmodified), so the scenes run unchanged through record_drive.py.

Held-out protection (as object/make_combo_scenes.py): the shared D2 near-copy checker (common/splits/near_copy.py,
6 cm object / 6 cm + 5 deg bin) protects E1 + F7 plus all 27 matched scenes plus every scene of the held-out eval
sets (--protect-dirs, default: object objrs_eval_v2 / objrs_eval_single_v2 / objrs_eval_mixed_v2 and scenario
f7_heldout_eval_t1_v1); the reset preflight (verify_reset_scene) must pass; the object keeps BIN_CLEARANCE_M from the
bin's real footprint. Seeds: scene i = --first-seed + i inside the pim-alphanist namespace 300000-399999 (splits
v1.json), refusing any seed already used by a scene set under policy_improve. Scenes are ordered round-robin over
(dish, bin), so any prefix spreads over dishes and both bins.

    ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/alphanist/anj/make_collect_scenes.py \
        --set-name scenes_collect_v1 --per-cell 2 --first-seed 300000

Writes <assets>/mvp_dish/policy_improve/alphanist/<set-name>/{<scene_id>.json, index.json, README.md}; scene ids
<dish>__<bin>__s<seed>. Write-once.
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
PI = HERE.parents[1]  # src/mvp_dish/policy_improve
for _p in (HERE.parent, PI / "object", PI / "common"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import make_object_scenes as mos  # noqa: E402  (reused, not modified)
from bin_v2_scenes import V1_TO_V2  # noqa: E402

ASSETS_ROOT = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve")
OUT_ROOT = ASSETS_ROOT / "alphanist"
NAMESPACE = (300_000, 399_999)  # pim-alphanist (splits v1.json seed_namespaces)
HELD_OUT = [ASSETS_ROOT / "object/scenes" / n for n in ("objrs_eval_v2", "objrs_eval_single_v2", "objrs_eval_mixed_v2")] + \
           [ASSETS_ROOT / "scenario/scenes/f7_heldout_eval_t1_v1"]
BINS = {"gray_bin": "gray_bin_sam3d_v2", "blue_crate": "blue_crate_sam3d_v2"}  # scene bin id -> training catalog id
ARM_BASES = mos.ARM_BASES  # (2, 2) env frame; same as the training env (alphanist arm_positions)


def used_seeds() -> dict[int, str]:
    seen = {}
    for idx in glob.glob(str(ASSETS_ROOT / "**" / "index.json"), recursive=True):
        try:
            values = json.loads(Path(idx).read_text()).values()
        except (json.JSONDecodeError, AttributeError):
            continue
        for v in values:
            if isinstance(v, dict) and v.get("seed") is not None:
                seen[int(v["seed"])] = str(Path(idx).parent)
    return seen


def training_rule(obj_xy, bin_xy, half_obj, half_bin, rnd) -> tuple[bool, int]:
    """anj/layout.sample_layouts_nearest acceptance for one candidate: (accepted, nearest arm)."""
    arm = int(np.argmin(((ARM_BASES - obj_xy) ** 2).sum(-1)))
    separated = bool((np.abs(obj_xy - bin_xy) > half_obj + half_bin + rnd["clearance"]).any())
    reach = rnd["max_arm_reach_xy"]
    ok = separated and np.linalg.norm(bin_xy - ARM_BASES[arm]) <= reach and np.linalg.norm(obj_xy - ARM_BASES[arm]) <= reach
    return ok, arm


def make_scene(dish: str, bin_id: str, seed: int, catalog: dict, train_rows: dict, rnd: dict, template: dict,
               protected: dict) -> dict:
    rng = np.random.default_rng(seed)
    ws = template["workspace_xy_m"]
    box, bin_box = np.array(rnd["plate_xy"]), np.array(rnd["bin_xy"])
    ob, bb = np.array(train_rows[dish]["bounds_m"]), np.array(train_rows[BINS[bin_id]]["bounds_m"])
    half_obj, half_bin = (ob[1, :2] - ob[0, :2]) / 2, (bb[1, :2] - bb[0, :2]) / 2
    rejected = {"training_rule": 0, "workspace": 0, "bin_overlap": 0, "preflight": 0, "near_copy": 0}
    for attempt in range(mos.MAX_TRIES):
        oxy = box[0] + rng.random(2) * (box[1] - box[0])
        bxy = bin_box[0] + rng.random(2) * (bin_box[1] - bin_box[0])
        oyaw = rng.uniform(0, 2 * math.pi)  # texture only (round dishes)
        ok, arm = training_rule(oxy, bxy, half_obj, half_bin, rnd)
        if not ok:
            rejected["training_rule"] += 1
            continue
        r = catalog[dish]["bounds_m"][1][0]
        h = r * (abs(math.cos(oyaw)) + abs(math.sin(oyaw)))
        if not (ws[0][0] + h <= oxy[0] <= ws[0][1] - h and ws[1][0] + h <= oxy[1] <= ws[1][1] - h):
            rejected["workspace"] += 1
            continue
        b = mos.bin_entry(bin_id, catalog, bxy, 0.0)
        t = mos.object_entry(dish, 0, catalog, oxy, oyaw)
        if not mos.clear_of(t, [b], catalog, mos.BIN_CLEARANCE_M, mos.OBJ_CLEARANCE_M):
            rejected["bin_overlap"] += 1
            continue
        scene = {k: copy.deepcopy(template[k]) for k in ("schema_version", "object_physics_tuning", "background",
                                                        "table_z_m", "workspace_xy_m")}
        scene.update({"seed": int(seed), "layout_attempt": attempt, "requested_number_of_objects": 1,
                      "max_number_of_objects": 1, "varying_object_number": False, "requested_object_type": None,
                      "randomize_background": False, "min_pair_gap_m": -1.0, "bin": b, "objects": [t]})
        scene["source"] = {
            "episode_id": None, "group": "alphanist_collect", "real_outcome": None,
            "method": "policy_improve/alphanist/anj/make_collect_scenes.py", "target": dish, "bin": bin_id,
            "seed": int(seed), "arm": ("left", "right")[arm],
            "target_reach_m": round(float(np.linalg.norm(ARM_BASES[arm] - oxy)), 3),
            "bin_reach_m": round(float(np.linalg.norm(ARM_BASES[arm] - bxy)), 3), "rejections": rejected,
            "layout": {"rule": "anj_v2 env.randomization (anj/layout.sample_layouts_nearest)", **rnd,
                       "bin_yaw_rad": 0.0, "bin_clearance_m": mos.BIN_CLEARANCE_M},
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
    raise RuntimeError(f"no valid layout for {dish}/{bin_id} seed {seed}: {rejected}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set-name", required=True, help=f"new folder under {OUT_ROOT} (never overwritten)")
    p.add_argument("--per-cell", type=int, default=2, help="scenes per (dish, bin)")
    p.add_argument("--first-seed", type=int, required=True)
    p.add_argument("--config", type=Path, default=HERE / "config/anj_v2.yaml")
    p.add_argument("--protect-dirs", nargs="*", type=Path, default=HELD_OUT)
    args = p.parse_args()

    out = OUT_ROOT / args.set_name
    if out.exists():
        sys.exit(f"{out} exists; scene sets are write-once, pick a new --set-name")
    catalog = mos.load_catalog()
    dishes = sorted(a for a, v in catalog.items() if v["kind"] != "bin")
    assert len(dishes) == 13, dishes
    # passes over the 13 dishes with alternating bins (pass k: dish i -> bin (i + k) % 2): any prefix spreads over
    # dishes and both bins; every (dish, bin) gets per_cell scenes
    cells = [(d, ("gray_bin", "blue_crate")[(i + k) % 2]) for k in range(2 * args.per_cell) for i, d in enumerate(dishes)]
    seeds = range(args.first_seed, args.first_seed + len(cells))
    if seeds[0] < NAMESPACE[0] or seeds[-1] > NAMESPACE[1]:
        sys.exit(f"seeds {seeds[0]}-{seeds[-1]} leave the pim-alphanist namespace {NAMESPACE}")
    clash = {s: n for s, n in used_seeds().items() if s in seeds}
    if clash:
        sys.exit(f"{len(clash)} seeds already used, e.g. {sorted(clash.items())[:5]}")
    from anj.assignment import load_config
    cfg = load_config(args.config)
    rnd = {k: cfg["env"]["randomization"][k] for k in ("plate_xy", "bin_xy", "clearance", "max_arm_reach_xy")}
    train_rows = {r["id"]: r for r in cfg["env"]["_assets"]["plates"] + cfg["env"]["_assets"]["bins"]}
    matched = mos.matched_scenes()
    template = matched[next(iter(matched))]
    protected = mos.load_protected(session="pim-alphanist", extra=sorted(matched))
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
    for (dish, bin_id), seed in zip(cells, seeds):
        scene = make_scene(dish, bin_id, seed, catalog, train_rows, rnd, template, protected)
        check = mos.verify_reset_scene(scene)
        sid = f"{dish}__{bin_id}__s{seed:06d}"
        scene["source"].update({"scene_id": sid, "split": "train"})
        (out / f"{sid}.json").write_text(json.dumps(scene, indent=1))
        index[sid] = {"group": "alphanist_collect", "objects": [dish], "bin": bin_id,
                      "bin_usd": Path(scene["bin"]["usd"]).name, "target": dish, "seed": seed, "split": "train",
                      "arm": scene["source"]["arm"], "preflight": check["status"], "reasons": check["reasons"],
                      "target_xy": scene["objects"][0]["position_m"][:2], "bin_xy_yaw": [*scene["bin"]["position_m"][:2],
                                                                                         scene["bin"]["yaw_rad"]],
                      "target_reach_m": scene["source"]["target_reach_m"], "rejections": scene["source"]["rejections"]}
        print(f"{sid} {check['status']} arm={scene['source']['arm']} {scene['source']['rejections']}", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "README.md").write_text(
        f"# {args.set_name}\n\nGenerated by `src/mvp_dish/policy_improve/alphanist/anj/make_collect_scenes.py` "
        f"(pim-alphanist). Args: `{' '.join(sys.argv[1:])}`.\n\n{len(index)} single-dish scenes, 13 jam dishes x "
        f"{{gray_bin, blue_crate}} x {args.per_cell}, v2 SAM 3D bins, seeds {seeds[0]}-{seeds[-1]} (train), "
        f"placement inside the anj_v2 training layout ({json.dumps(rnd)}, bin yaw 0), held-out protection: "
        f"E1 + F7 + all 27 matched + {[Path(s).name for s in sets]}. Ordered round-robin over (dish, bin). Write-once.\n")
    fails = [s for s, v in index.items() if v["preflight"] != "pass"]
    print(f"wrote {len(index)} scenes to {out}; preflight failures: {fails}")


if __name__ == "__main__":
    main()
