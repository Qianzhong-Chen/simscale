"""Copy the pinned textured dishes and author one isolated physics candidate.

These are bounded contact priors for evaluation, not measured dish properties.
The source real2sim assets and the pinned appearance bundle are never edited.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from pxr import Usd, UsdPhysics, UsdShade

VLA_ASSETS = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/vla")
SOURCE = VLA_ASSETS / "textured_variants/manifest.json"
DEST = VLA_ASSETS / "physics_rounds"


def build(name: str, mass_scale: float, static_scale: float, dynamic_scale: float) -> Path:
    if not name.startswith("round_") or "/" in name or ".." in name:
        raise ValueError("name must be round_x without path separators")
    if not .5 <= mass_scale <= 1.0 or not 1.0 <= static_scale <= 2.5 or not 1.0 <= dynamic_scale <= 2.5:
        raise ValueError("candidate outside permitted scale range")
    source = json.loads(SOURCE.read_text())
    root = DEST / name
    (root / "variants").mkdir(parents=True, exist_ok=True)
    (root / "textures").mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in source["variants"]:
        name_asset = entry["asset"]
        variant = root / "variants" / Path(entry["variant_usd"]).name
        texture = root / "textures" / f"{name_asset}.png"
        shutil.copy2(entry["variant_usd"], variant)
        shutil.copy2(entry["texture_file"], texture)
        stage = Usd.Stage.Open(str(variant))
        if stage is None:
            raise ValueError(f"cannot open {variant}")
        mass = max(.03, entry["mass_kg"] * mass_scale)
        mass = max(entry["mass_kg"] * .5, min(mass, entry["mass_kg"]))
        static = min(1.2, entry["static_friction"] * static_scale)
        dynamic = min(1.0, static * .95, entry["dynamic_friction"] * dynamic_scale)
        root_prim = stage.GetDefaultPrim()
        UsdPhysics.MassAPI(root_prim).GetMassAttr().Set(mass)
        material = UsdPhysics.MaterialAPI.Get(stage, "/Asset/Looks/initial_physics")
        if not material.GetPrim().IsValid():
            raise ValueError(f"missing physics material: {variant}")
        material.GetStaticFrictionAttr().Set(static)
        material.GetDynamicFrictionAttr().Set(dynamic)
        textures = [UsdShade.Shader(p).GetInput("file") for p in stage.Traverse()
                    if p.IsA(UsdShade.Shader)]
        textures = [x for x in textures if x]
        if len(textures) != 1 or not textures[0].Get().resolvedPath:
            raise ValueError(f"missing copied texture: {variant}")
        stage.GetRootLayer().Save()
        rows.append({**entry, "variant_usd": str(variant.resolve()),
                     "texture_file": str(texture.resolve()), "mass_kg": mass,
                     "static_friction": static, "dynamic_friction": dynamic,
                     "source_mass_kg": entry["mass_kg"],
                     "source_static_friction": entry["static_friction"],
                     "source_dynamic_friction": entry["dynamic_friction"]})
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({**source, "variants": rows,
        "physics_tuning": {"mass_scale": mass_scale, "static_scale": static_scale,
                           "dynamic_scale": dynamic_scale,
                           "source_manifest": str(SOURCE)}}, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--mass-scale", type=float, required=True)
    parser.add_argument("--static-scale", type=float, required=True)
    parser.add_argument("--dynamic-scale", type=float, required=True)
    args = parser.parse_args()
    print(build(args.name, args.mass_scale, args.static_scale, args.dynamic_scale))
