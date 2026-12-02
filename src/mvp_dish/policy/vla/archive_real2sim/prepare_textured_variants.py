"""Pin the 20 evaluation variants with their current video-derived textures.

The original variant USDs contain absolute texture paths from an older asset
layout. Copying the USDs and textures here keeps the visual evaluation stable
without changing the shared real2sim assets.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pxr import Sdf, Usd, UsdShade


SOURCE_MANIFEST = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim") / "reset_2026_10_13/variants/seed_20261013/manifest.json"
REAL2SIM_ASSETS = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
REGISTRY = REAL2SIM_ASSETS / "objects/real2sim/registry.json"
DESTINATION = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/vla") / "textured_variants"


def build() -> Path:
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    registry = {entry["name"]: entry for entry in json.loads(REGISTRY.read_text())["assets"]}
    if len(manifest["variants"]) != 20:
        raise ValueError("expected exactly 20 seeded variants")

    variant_dir = DESTINATION / "variants"
    texture_dir = DESTINATION / "textures"
    variant_dir.mkdir(parents=True, exist_ok=True)
    texture_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in manifest["variants"]:
        name = entry["asset"]
        source_texture = REAL2SIM_ASSETS / registry[name]["texture"]
        if not source_texture.is_file():
            raise FileNotFoundError(source_texture)
        texture = texture_dir / f"{name}.png"
        shutil.copy2(source_texture, texture)

        source_variant = Path(entry["variant_usd"])
        variant = variant_dir / source_variant.name
        shutil.copy2(source_variant, variant)
        stage = Usd.Stage.Open(str(variant))
        if stage is None:
            raise ValueError(f"cannot open {variant}")
        shader_inputs = [UsdShade.Shader(prim).GetInput("file") for prim in stage.Traverse()
                         if prim.IsA(UsdShade.Shader)]
        shader_inputs = [item for item in shader_inputs if item]
        if len(shader_inputs) != 1:
            raise ValueError(f"{name}: expected one video texture, found {len(shader_inputs)}")
        shader_inputs[0].Set(Sdf.AssetPath(f"../textures/{name}.png"))
        stage.GetRootLayer().Save()
        resolved = shader_inputs[0].Get().resolvedPath
        if not resolved or not Path(resolved).samefile(texture):
            raise ValueError(f"{name}: USD texture did not resolve to {texture}")

        rows.append({**entry, "source_usd": str(REAL2SIM_ASSETS / registry[name]["usd"]),
                     "variant_usd": str(variant.resolve()), "texture_file": str(texture.resolve())})

    output = DESTINATION / "manifest.json"
    output.write_text(json.dumps({**manifest, "variants": rows,
                                  "texture_fix": "pinned video textures with relative USD asset paths"},
                                 indent=2) + "\n")
    return output


if __name__ == "__main__":
    print(build())
