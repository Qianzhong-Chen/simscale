"""AlphaNIST-J asset catalog: the 13 jam-station dishes, 17 generic catalog objects and the two v2 SAM 3D bins.

Rows carry what the instrument applies (record_runner + apply_scene_physics): tuned object physics
(mass x0.65, static friction x1.6 cap 1.2, dynamic x1.45 cap min(1.0, 0.95 static); reset_matched.tuned_physics
and reset_manager.physics_for_asset), the outer profile used by the verifier's bin-opening rule, and each bin's
`opening` (reset_matched.bin_opening). USD paths are stored relative to the asset root (roots.py).

    python catalog.py --write      # writes an_j_v1/catalog_anj_v1.json (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from anj import roots  # noqa: E402

JAM_CATALOG = "mvp_dish/us_mix_dish_real/catalog.json"
GENERIC_CATALOG = "mvp_dish/real2sim/objects/real2sim/catalog.json"
JAM_IDS = ("navy_plate", "jade_plate", "charcoal_plate", "orange_plate_large", "white_ring_plate", "sunflower_plate",
           "mustard_plate_small", "teal_saucer", "green_bowl", "red_bowl", "orange_cup", "green_cup", "dark_tumbler")
GENERIC_IDS = ("white_square_platter", "stone_gray_plate", "white_red_blue_landscape_plate", "black_marble_pink_plate",
               "cream_blue_round_plate", "fruit_graphic_plate",
               "blue_green_floral_bowl", "blue_dark_bowl", "blue_table_cream_bowl", "gold_glaze_bowl", "black_glaze_bowl",
               "stone_green_cup", "red_teal_cup", "black_marble_coral_cup", "olive_translucent_cup",
               "marble_green_tumbler", "taupe_tumbler")
# v2 = v1 SAM 3D geometry with the black-bin ColorReader fallback (common/bin_v2_scenes.py); bounds/opening from v1 rows.
BINS = {"gray_bin_sam3d_v2": ("gray_bin_sam3d", "mvp_dish/us_mix_dish_real/bins/gray_bin_sam3d_v2.usd"),
        "blue_crate_sam3d_v2": ("blue_crate_sam3d", "mvp_dish/us_mix_dish_real/bins/blue_crate_sam3d_v2.usd")}
TYPES = {"dishes": "plate", "bowls": "bowl", "cups": "cup", "tumblers": "cup"}
PHYSICS_TUNING = {"mass_scale": 0.65, "static_scale": 1.60, "dynamic_scale": 1.45}  # record_runner defaults
WALL_PRIOR_M = {"plate": 0.004, "bowl": 0.004, "cup": 0.003}  # jam catalog priors (geometry.wall_m)
CATALOG_NAME = "catalog_anj_v1.json"


def tuned_physics(mass: float, static: float, dynamic: float, tuning: dict = PHYSICS_TUNING) -> dict:
    """reset_matched.tuned_physics / reset_manager.physics_for_asset, copied (identical bounded rule)."""
    m = max(mass * .5, min(max(.03, mass * tuning["mass_scale"]), mass))
    s = min(1.2, static * tuning["static_scale"])
    d = min(1.0, s * .95, dynamic * tuning["dynamic_scale"])
    return {"mass_kg": m, "static_friction": s, "dynamic_friction": d, "source_mass_kg": mass,
            "source_static_friction": static, "source_dynamic_friction": dynamic, "tuning": dict(tuning)}


def bin_opening(asset: dict) -> dict:
    """reset_matched.bin_opening, copied: inner opening in the bin frame (origin at the bottom centre)."""
    g, hi = asset["geometry"], asset["bounds_m"][1]
    inner = {side: [w["at_floor_m"], w["at_rim_m"]] for side, w in g["inner"]["walls"].items()}
    return {"rim_z_m": g["inner"]["rim_top_m"], "floor_z_m": g["inner"]["floor_top_m"],
            "outer_half_xy_m": [hi[0], hi[1]], "inner_half_m": inner, "source": "sam3d_mesh_inner_profile"}


def _generic_physics(asset_id: str, usd: str) -> dict:
    from mvp_dish.real2sim.reset_manager.physics import DEFAULT_PHYSICS_PRIORS
    records = json.loads(Path(DEFAULT_PHYSICS_PRIORS).read_text())["assets"]
    prior = records[asset_id]
    if Path(prior["usd"]).name != Path(usd).name:
        raise ValueError(f"physics prior USD mismatch for {asset_id}")
    out = tuned_physics(float(prior["mass_kg"]), float(prior["static_friction"]), float(prior["dynamic_friction"]))
    out["source"] = "reset_manager/physics_priors.json (authored USD prior)"
    return out


def build_catalog() -> dict:
    src = HERE.parents[3]  # .../src
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    jam = json.loads(roots.asset_path(JAM_CATALOG).read_text())
    jam_rows = {row["id"]: row for row in jam["assets"]}
    generic_rows = {row["id"]: row for row in json.loads(roots.asset_path(GENERIC_CATALOG).read_text())["assets"]}
    jam_root = Path(JAM_CATALOG).parent
    rows = []
    for ident in JAM_IDS:
        r = jam_rows[ident]
        kind_type = TYPES[r["class"]]
        g = r["geometry"]
        p = r["physics"]
        physics = tuned_physics(p["mass_kg"], p["static_friction"], p["dynamic_friction"])
        physics["source"] = "us_mix_dish_real catalog prior"
        rows.append({"id": ident, "kind": "object", "class": r["class"], "type": kind_type, "set": "jam",
                     "usd": str(jam_root / r["usd"]), "bounds_m": r["bounds_m"], "footprint": "round",
                     "physics": physics,
                     "geometry": {"rim_radius_m": g["rim_radius_m"], "height_m": g["height_m"],
                                  "wall_m": g.get("wall_m", WALL_PRIOR_M[kind_type]),
                                  "outer_profile_m": g["outer_profile"], "inner_profile_m": g.get("inner_profile")}})
    for ident in GENERIC_IDS:
        r = generic_rows[ident]
        kind_type = TYPES[r["class"]]
        lo, hi = r["bounds_m"]
        usd = roots.relative_to_assets(r["usd"])
        square = "square" in ident
        rows.append({"id": ident, "kind": "object", "class": r["class"], "type": kind_type, "set": "generic",
                     "usd": usd, "bounds_m": r["bounds_m"], "footprint": "box" if square else "round",
                     "physics": _generic_physics(ident, r["usd"]),
                     # No measured profile: the verifier falls back to the 8 bound corners (record_runner.containment)
                     "geometry": {"rim_radius_m": float(min(hi[0] - lo[0], hi[1] - lo[1]) / 2),
                                  "height_m": float(hi[2] - lo[2]), "wall_m": WALL_PRIOR_M[kind_type],
                                  "outer_profile_m": None, "inner_profile_m": None}})
    for ident, (v1, usd) in BINS.items():
        r = jam_rows[v1]
        if not roots.asset_path(usd).is_file():
            raise FileNotFoundError(usd)
        rows.append({"id": ident, "kind": "bin", "class": "bins", "type": "bin", "set": "jam", "usd": usd,
                     "bounds_m": r["bounds_m"], "opening": bin_opening(r),
                     "physics": {"kinematic": True, "source": "record_runner: kinematic, gravity off"},
                     "geometry_source": f"{v1} (v2 differs only in the displayColor fallback)"})
    for row in rows:
        if not roots.asset_path(row["usd"]).is_file():
            raise FileNotFoundError(row["usd"])
    return {"name": "anj_v1", "root": "ASSETS (roots.py: ANJ_ASSET_ROOT, default " + roots.NFS_ASSETS + ")",
            "sources": {"jam": JAM_CATALOG, "generic": GENERIC_CATALOG}, "physics_tuning": PHYSICS_TUNING,
            "types": {"plate": "dishes", "bowl": "bowls", "cup": "cups + tumblers"}, "assets": rows}


def object_type(row: dict) -> str:
    return row.get("type") or TYPES[row["class"]]


def rim_radius(row: dict) -> float:
    g = row.get("geometry") or {}
    if g.get("rim_radius_m"):
        return float(g["rim_radius_m"])
    lo, hi = row["bounds_m"]
    return float(min(hi[0] - lo[0], hi[1] - lo[1]) / 2)


def verifier_points(row: dict, samples: int = 36) -> tuple[list, list]:
    """Local points and centre the instrument's opening rule uses: outer-profile rings, else the 8 bound corners
    (reset_manager.geometry._object_points)."""
    rings = (row.get("geometry") or {}).get("outer_profile_m")
    if rings:
        local = []
        for radius, z in rings:
            if radius <= 1e-6:
                local.append((0.0, 0.0, z))
                continue
            local += [(radius * math.cos(2 * math.pi * k / samples), radius * math.sin(2 * math.pi * k / samples), z)
                      for k in range(samples)]
        zs = [z for _, z in rings]
        return local, [0.0, 0.0, (min(zs) + max(zs)) / 2]
    lo, hi = row["bounds_m"]
    local = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return local, [(lo[k] + hi[k]) / 2 for k in range(3)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    catalog = build_catalog()
    print(json.dumps({"objects": sum(r["kind"] == "object" for r in catalog["assets"]),
                      "bins": sum(r["kind"] == "bin" for r in catalog["assets"])}))
    if args.write:
        out = args.out or roots.an_j_dir() / CATALOG_NAME
        if out.exists():
            sys.exit(f"{out} exists; write a new file")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(catalog, indent=1) + "\n")
        print(out)


if __name__ == "__main__":
    main()
