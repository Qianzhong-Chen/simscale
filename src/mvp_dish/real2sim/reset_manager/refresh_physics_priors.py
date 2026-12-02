"""Extract the reset catalog's authored object physics into a CPU-readable snapshot.

Run with the Isaac Python environment after changing or adding catalog USDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pxr import Usd, UsdPhysics

try:
    from .core import DEFAULT_CATALOG
    from .physics import DEFAULT_PHYSICS_PRIORS
except ImportError:
    from reset_manager.core import DEFAULT_CATALOG
    from reset_manager.physics import DEFAULT_PHYSICS_PRIORS


def extract(catalog_path: Path) -> dict:
    records = {}
    for asset in json.loads(catalog_path.read_text())["assets"]:
        if asset["kind"] != "object":
            continue
        stage = Usd.Stage.Open(asset["usd"])
        if stage is None or not stage.GetDefaultPrim():
            raise ValueError(f"cannot open USD for {asset['id']}")
        root = stage.GetDefaultPrim()
        mass = UsdPhysics.MassAPI(root).GetMassAttr().Get()
        materials = [prim for prim in stage.Traverse()
                     if prim.HasAPI(UsdPhysics.MaterialAPI)]
        if mass is None or len(materials) != 1:
            raise ValueError(f"expected authored mass and one physics material for {asset['id']}")
        material = UsdPhysics.MaterialAPI(materials[0])
        static = material.GetStaticFrictionAttr().Get()
        dynamic = material.GetDynamicFrictionAttr().Get()
        if static is None or dynamic is None:
            raise ValueError(f"missing authored friction for {asset['id']}")
        records[asset["id"]] = {
            "usd": asset["usd"], "mass_kg": float(mass),
            "static_friction": float(static), "dynamic_friction": float(dynamic),
            "material_path": str(materials[0].GetPath()),
        }
    return {"description": "Authored USD object physics snapshot for CPU reset generation; regenerate when catalog assets change.",
            "assets": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_PHYSICS_PRIORS)
    args = parser.parse_args()
    args.output.write_text(json.dumps(extract(args.catalog), indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
