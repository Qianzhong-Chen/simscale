"""Object/bin pair assignment and config loading for AlphaNIST-J.

The old reader (alphanist/configuration.read_assignment) accepts only class `dishes` and checks a flat fit against
the bin's OUTER bounds. AlphaNIST-J adds bowls and cups/tumblers, so this reader accepts every object class and
records three checks per pair, all with the old 1 cm margin:
  * flat_fit_outer     the old rule: object XY extent <= bin outer extent - 2 margin
  * fit_opening        object XY extent <= the bin's INNER opening at the floor - 2 margin (what the instrument's
                       bin-opening rule needs for a flat plate / an upright bowl or cup)
  * lean_fit_opening   plates only: standing/leaning on edge, diameter <= inner Y width - 2 margin and the centre
                       ends below the rim (radius < rim height); the demos place plates "flat or leaning"
A pair is compatible when fit_opening holds, or for plates when lean_fit_opening holds (no flat-tilt assumption).
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from anj import roots  # noqa: E402
from anj.catalog import object_type, rim_radius  # noqa: E402

ASSIGNMENT_NAME = "assets_assignment_anj_v1.json"


def opening_width(opening: dict, axis: str, level: str) -> float:
    """Inner width along x or y at the floor or the rim (sum of the two half distances)."""
    k = 0 if level == "floor" else 1
    return float(opening["inner_half_m"]["+" + axis][k] + opening["inner_half_m"]["-" + axis][k])


def pair_checks(obj: dict, bin_asset: dict, margin: float) -> dict:
    lo, hi = obj["bounds_m"]
    ext = [hi[0] - lo[0], hi[1] - lo[1]]
    blo, bhi = bin_asset["bounds_m"]
    outer = [bhi[0] - blo[0] - 2 * margin, bhi[1] - blo[1] - 2 * margin]
    flat_outer = (ext[0] <= outer[0] and ext[1] <= outer[1]) or (ext[1] <= outer[0] and ext[0] <= outer[1])
    op = bin_asset["opening"]
    inner = [opening_width(op, "x", "floor") - 2 * margin, opening_width(op, "y", "floor") - 2 * margin]
    fit = (ext[0] <= inner[0] and ext[1] <= inner[1]) or (ext[1] <= inner[0] and ext[0] <= inner[1])
    kind = object_type(obj)
    lean = False
    if kind == "plate":
        diameter = max(ext)
        rim_height = op["rim_z_m"] - op["floor_z_m"]
        lean = diameter <= max(inner) and diameter / 2 < rim_height + 0.02
    return {"flat_fit_outer": bool(flat_outer), "fit_opening": bool(fit), "lean_fit_opening": bool(lean),
            "compatible": bool(fit or lean),
            "object_xy_m": [round(e, 4) for e in ext], "inner_floor_minus_margin_m": [round(v, 4) for v in inner],
            "outer_minus_margin_m": [round(v, 4) for v in outer]}


def read_assignment_anj(path, margin: float) -> dict:
    """Same output keys as configuration.read_assignment (plates/bins/pairs/...), for every object class."""
    path = Path(path).resolve()
    raw = path.read_bytes()
    assignment = json.loads(raw)
    catalog_path = roots.asset_path(assignment["catalog"])
    catalog = {row["id"]: row for row in json.loads(catalog_path.read_text())["assets"]}

    def select(key, kind):
        ids = assignment[key]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{key} must contain distinct asset IDs")
        rows = []
        for name in ids:
            row = copy.deepcopy(catalog[name])
            if row["kind"] != kind:
                raise ValueError(f"{name} is not a {kind}")
            row["usd"] = str(roots.asset_path(row["usd"]))
            if not Path(row["usd"]).is_file():
                raise FileNotFoundError(row["usd"])
            rows.append(row)
        return rows

    objects, bins = select("object_ids", "object"), select("bin_ids", "bin")
    pairs, excluded, checks = [], [], {}
    for bin_index, bin_asset in enumerate(bins):
        for index, obj in enumerate(objects):
            result = pair_checks(obj, bin_asset, margin)
            checks[f"{obj['id']}|{bin_asset['id']}"] = result
            if result["compatible"] or not assignment.get("require_fit", True):
                pairs.append([index, bin_index])
            else:
                excluded.append([obj["id"], bin_asset["id"]])
    if not pairs or {p[0] for p in pairs} != set(range(len(objects))) or {p[1] for p in pairs} != set(range(len(bins))):
        raise ValueError("every assigned object and bin needs at least one compatible pair")
    jam = [obj.get("set") == "jam" for obj in objects]
    return dict(name=assignment["name"], mode="fixed_pairs", assignment_path=str(path),
                sha256=hashlib.sha256(raw).hexdigest(), catalog=str(catalog_path.resolve()),
                plates=objects, bins=bins, pairs=pairs, excluded_flat_pairs=excluded, held_out_pairs=[],
                pairing={}, pair_checks=checks, margin=margin,
                object_types=[object_type(o) for o in objects], jam_objects=jam,
                rim_radius=[rim_radius(o) for o in objects],
                jam_fraction=assignment.get("jam_fraction", 2 / 3))


def slot_pair_indices(num_envs: int, pairs: list, jam_objects: list, jam_fraction: float) -> list:
    """Fixed slot -> pair map: round(jam_fraction * num_envs) slots cycle over jam pairs, the rest over the others.

    Each slot keeps its pair for the run (MultiUsdFileCfg), so this sets the episode share of jam objects."""
    jam_pairs = [i for i, (o, _) in enumerate(pairs) if jam_objects[o]]
    other = [i for i, (o, _) in enumerate(pairs) if not jam_objects[o]]
    if not jam_pairs or not other:
        return [i % len(pairs) for i in range(num_envs)]
    n_jam = round(jam_fraction * num_envs)
    if num_envs >= 2:
        n_jam = min(max(n_jam, 1), num_envs - 1)
    n_other = num_envs - n_jam
    keyed = [((k + .5) / n_jam, 0, jam_pairs[k % len(jam_pairs)]) for k in range(n_jam)]
    keyed += [((k + .5) / n_other, 1, other[k % len(other)]) for k in range(n_other)]
    # Interleave by fractional position so a small prefix of slots still mixes both sets.
    return [pair for _, _, pair in sorted(keyed)]


PATH_KEYS_ENV = ("robot_usd", "geometry_cache", "assets_assignment")


def load_config(path) -> dict:
    """alphanist.configuration.load_config with ${ROOT} expansion and the AlphaNIST-J assignment reader."""
    from alphanist.configuration import resolve_numbers
    from rsl_rl.utils.dish_utils import load_config as load_yaml_config
    path = Path(path).resolve()
    config = roots.expand(resolve_numbers(load_yaml_config(path)))
    env = config["env"]
    for key in ("start_pool",):
        if env.get(key):
            env[key] = str(roots.asset_path(env[key]))
    assignment_path = env.get("assets_assignment")
    if assignment_path and "_assets" not in env:
        candidate = Path(assignment_path).expanduser()
        if not candidate.is_absolute():
            candidate = path.parent / candidate
        resolved = read_assignment_anj(candidate, env["outcome"]["containment_margin"])
        env["assets_assignment"], env["_assets"] = str(candidate.resolve()), resolved
        env["dish_ids"] = [row["id"] for row in resolved["plates"]]
        env["bin_ids"] = [row["id"] for row in resolved["bins"]]
    return config


def write_assignment(out: Path | None = None) -> Path:
    from anj.catalog import CATALOG_NAME, GENERIC_IDS, JAM_IDS
    out = out or roots.an_j_dir() / ASSIGNMENT_NAME
    if out.exists():
        raise FileExistsError(f"{out} exists; write a new file")
    body = {"name": "anj_v1_30_objects_2_bins", "catalog": f"{roots.AN_J_V1}/{CATALOG_NAME}", "mode": "fixed_pairs",
            "require_fit": True, "jam_fraction": 2 / 3,
            "object_ids": list(JAM_IDS) + list(GENERIC_IDS), "bin_ids": ["gray_bin_sam3d_v2", "blue_crate_sam3d_v2"],
            "note": "13 jam-station objects + 17 generic; fit checks in assignment.py (1 cm margin)"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=1) + "\n")
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="write or check the AlphaNIST-J asset assignment")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--margin", type=float, default=0.01)
    args = parser.parse_args()
    target = write_assignment() if args.write else args.check
    if target:
        resolved = read_assignment_anj(target, args.margin)
        flags = resolved["pair_checks"]
        print(json.dumps({"objects": len(resolved["plates"]), "bins": len(resolved["bins"]),
                          "pairs": len(resolved["pairs"]), "excluded": resolved["excluded_flat_pairs"],
                          "lean_only": [k for k, v in flags.items() if v["compatible"] and not v["fit_opening"]],
                          "outer_rule_fails": [k for k, v in flags.items() if not v["flat_fit_outer"]]}, indent=1))
