"""Compile seeded, per-instance USD variants of video-derived objects.

The object identity, texture, topology, and material family remain fixed.
Only bounded metric geometry and provisional physical parameters are sampled.
These are training priors, not measurements of real instance variability.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
ASSETS = ASSET_ROOT / "objects/real2sim"
CONFIG = ROOT / "configs/asset_randomization.json"
DEFAULT_OUT = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim") / "randomized_assets"


def sample(rng, pair):
    return float(rng.uniform(*pair))


def area(diameter, height):
    radius = diameter / 2
    return math.pi * radius**2 + 2 * math.pi * radius * height


def draw_variant(entry, config, rng):
    geometry = config["class_scale_bounds"][entry["class_id"]]
    physical = config["physical_scale_bounds"]
    scale_xy = sample(rng, geometry["diameter"])
    scale_z = sample(rng, geometry["height"])
    density_factor = sample(rng, physical["density"])
    mass_residual = sample(rng, physical["mass_residual"])
    static_factor = sample(rng, physical["static_friction"])
    dynamic_factor = sample(rng, physical["dynamic_friction"])
    restitution_offset = sample(rng, physical["restitution_offset"])
    diameter = entry.get("nominal_diameter_m", entry["bounds_m"][1][0] * 2)
    height = entry.get("nominal_height_m", entry["bounds_m"][1][2] - entry["bounds_m"][0][2])
    mass = (entry["initial_mass_kg"] * area(diameter * scale_xy, height * scale_z)
            / area(diameter, height) * density_factor * mass_residual)
    prior = entry["initial_physics_material"]
    static_friction = prior["static_friction"] * static_factor
    dynamic_friction = min(prior["dynamic_friction"] * dynamic_factor,
                           static_friction * .95)
    return {
        "diameter_scale": scale_xy, "height_scale": scale_z,
        "sampled_diameter_m": diameter * scale_xy,
        "sampled_height_m": height * scale_z,
        "density_scale": density_factor, "mass_residual_scale": mass_residual,
        "mass_kg": mass,
        "density_kg_m3": prior["density_kg_m3"] * density_factor,
        "static_friction": static_friction,
        "dynamic_friction": dynamic_friction,
        "restitution": max(0.0, min(1.0, prior["restitution"] + restitution_offset)),
    }


def compile_variant(entry, sampled, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = ASSET_ROOT / entry["usd"]
    shutil.copy2(source, destination)
    stage = Usd.Stage.Open(str(destination))
    if stage is None:
        raise RuntimeError(f"cannot open copied USD: {destination}")
    scale_xy, scale_z = sampled["diameter_scale"], sampled["height_scale"]
    mesh_count = 0
    texture_count = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            transformed = [Gf.Vec3f(float(p[0]) * scale_xy,
                                    float(p[1]) * scale_xy,
                                    float(p[2]) * scale_z) for p in points]
            mesh.GetPointsAttr().Set(transformed)
            mesh.GetExtentAttr().Set([
                Gf.Vec3f(*(min(p[i] for p in transformed) for i in range(3))),
                Gf.Vec3f(*(max(p[i] for p in transformed) for i in range(3))),
            ])
            mesh_count += 1
        if prim.IsA(UsdShade.Shader):
            file_input = UsdShade.Shader(prim).GetInput("file")
            if file_input:
                value = file_input.Get()
                if value and value.path:
                    texture = source.parent / value.path
                    if not texture.exists():
                        raise FileNotFoundError(texture)
                    file_input.Set(Sdf.AssetPath(os.path.relpath(texture, destination.parent)))
                    texture_count += 1
    root = stage.GetDefaultPrim()
    if not root or not UsdPhysics.RigidBodyAPI(root):
        raise ValueError(f"source is not a dynamic rigid body: {source}")
    UsdPhysics.MassAPI(root).GetMassAttr().Set(sampled["mass_kg"])
    material = UsdPhysics.MaterialAPI.Get(stage, "/Asset/Looks/initial_physics")
    if not material.GetPrim().IsValid():
        raise ValueError(f"missing physical material: {source}")
    material.GetDensityAttr().Set(sampled["density_kg_m3"])
    material.GetStaticFrictionAttr().Set(sampled["static_friction"])
    material.GetDynamicFrictionAttr().Set(sampled["dynamic_friction"])
    material.GetRestitutionAttr().Set(sampled["restitution"])
    stage.GetRootLayer().Save()
    if mesh_count < 2 or texture_count < 1:
        raise ValueError(f"incomplete variant: {source}, meshes={mesh_count}, textures={texture_count}")
    return {"mesh_count": mesh_count, "texture_count": texture_count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", action="append", help="asset name; repeat for multiple; default all 50")
    parser.add_argument("--count", type=int, default=1, help="variants per asset")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        raise ValueError("count must be in [1,100]")
    config = json.loads(CONFIG.read_text())
    registry = {entry["name"]: entry for entry in json.loads((ASSETS / "registry.json").read_text())["assets"]}
    names = sorted(args.asset or registry)
    unknown = set(names) - registry.keys()
    if unknown:
        raise ValueError(f"unknown assets: {sorted(unknown)}")
    rng = np.random.default_rng(args.seed)
    out = args.out / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in names:
        entry = registry[name]
        for variant_index in range(args.count):
            sampled = draw_variant(entry, config, rng)
            path = out / f"{name}_v{variant_index:02d}.usd"
            compiled = compile_variant(entry, sampled, path)
            rows.append({"asset": name, "class_id": entry["class_id"],
                         "material_id": entry["material_id"],
                         "variant_index": variant_index,
                         "source_usd": str(ASSET_ROOT / entry["usd"]),
                         "variant_usd": str(path.resolve()),
                         "source_mass_kg": entry["initial_mass_kg"],
                         **sampled, **compiled})
    manifest = {"status": config["status"], "seed": args.seed,
                "randomization_config": str(CONFIG), "variants": rows}
    destination = out / "manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"manifest": str(destination), "variants": len(rows),
                      "seed": args.seed}))


if __name__ == "__main__":
    main()
