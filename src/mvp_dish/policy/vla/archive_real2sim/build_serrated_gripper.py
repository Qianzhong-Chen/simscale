"""Build a reversible crankshaft gripper variant with raised pad contact nubs.

The source preview has three rows of 0.6 mm collision spheres on each finger.
This variant keeps its articulation and meshes, enlarges those nubs, and adds
interleaved rows. The nubs approximate the real pad texture at simulator scale;
they are not a metrology reconstruction of the hardware teeth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

SOURCE = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim") / "robots/crankshaft/yam_xdof_crankshaft_preview.usd"
DEST = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/vla") / "yam_xdof_crankshaft_serrated.usd"
NUB_RADIUS_M = 0.0015


def build() -> dict:
    stage = Usd.Stage.Open(str(SOURCE))
    if stage is None:
        raise FileNotFoundError(SOURCE)
    material = UsdShade.Material.Get(stage, "/yam_new_gripper/xdof_crankshaft_material")
    counts = {}
    for finger, travel_axis in (("left_finger", 0), ("right_finger", 1)):
        root = f"/yam_new_gripper/arm/{finger}"
        collisions = stage.GetPrimAtPath(root + "/collisions")
        original = [p for p in collisions.GetChildren() if p.IsA(UsdGeom.Sphere)]
        if len(original) != 6:
            raise RuntimeError(f"{finger}: expected six source pad nubs, found {len(original)}")
        centers = []
        for prim in original:
            sphere = UsdGeom.Sphere(prim)
            sphere.GetRadiusAttr().Set(NUB_RADIUS_M)
            pos = np.asarray(UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Get(), dtype=float)
            centers.append(pos)
        across_axis = 1 - travel_axis
        for across in sorted(set(round(p[across_axis], 4) for p in centers)):
            row = sorted((p for p in centers if round(p[across_axis], 4) == across),
                         key=lambda p: p[travel_axis])
            if len(row) != 3:
                raise RuntimeError(f"{finger}: unexpected nub pattern")
            for i, (a, b) in enumerate(zip(row, row[1:])):
                midpoint = (a + b) / 2
                name = f"pad_nub_{int(round(across * 10000))}_{i}"
                sphere = UsdGeom.Sphere.Define(stage, root + "/collisions/" + name)
                sphere.CreateRadiusAttr(NUB_RADIUS_M)
                sphere.AddTranslateOp().Set(Gf.Vec3d(*midpoint))
                UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
                centers.append(midpoint)
            # The visual claw reaches 146.8 mm from link 6, matching the
            # pinned crank_4310 TCP. Source contact spheres stop near 140 mm.
            # Carry the final tooth row to the visible tapered tip.
            # USD finger-local travel points toward the wrist as it increases.
            tip = row[0].copy()
            tip[travel_axis] -= 0.006
            name = f"pad_tip_{int(round(across * 10000))}"
            sphere = UsdGeom.Sphere.Define(stage, root + "/collisions/" + name)
            sphere.CreateRadiusAttr(NUB_RADIUS_M)
            sphere.AddTranslateOp().Set(Gf.Vec3d(*tip))
            UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
            centers.append(tip)
        # A matching dark visual makes the raised texture inspectable in renders.
        for i, pos in enumerate(centers):
            visual = UsdGeom.Sphere.Define(stage, root + f"/visuals/pad_nub_{i:02d}")
            visual.CreateRadiusAttr(NUB_RADIUS_M)
            visual.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)
        counts[finger] = len(centers)
    root = stage.GetDefaultPrim()
    root.CreateAttribute("real2sim:padNubRadiusM", Sdf.ValueTypeNames.Double).Set(NUB_RADIUS_M)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    stage.Export(str(DEST))
    info = {"source_usd": str(SOURCE), "usd": str(DEST),
            "nub_radius_m": NUB_RADIUS_M, "nubs_per_finger": counts,
            "purpose": "raised contact texture approximation; friction set by policy runner"}
    (DEST.parent / "gripper_variant.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
