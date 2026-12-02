"""Jam-station background: white table (visual + static collider extension), lavender walls, posts.

Geometry (sim env-local frame): the calibrated top camera puts the jam back wall at real x ~0.77 m
and the side walls at real y ~+0.30 / -0.86 m (left_arm frame), i.e. sim x ~1.03, y ~ +/-0.585.
The YAMLab workstation table collider ends at sim x 0.8975, short of the jam table, so a static
collider slab extends it to the wall (objects in several real first frames sit beyond 0.8975).
Colours are medians of clean table / wall pixels of the median first frame (median_first_top.png).

    ~/miniforge3/envs/yam_lab/bin/python build_jam_background.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real")
USD = ASSETS / "background/jam_station.usd"
TABLE_Z = 0.7517
X0, X1, HALF_Y = 0.27, 1.03, 0.585
WALL_TOP = 1.95
# clean regions in the 640x480 median first frame
TABLE_PIX = [(230, 290, 420, 350)]
WALL_PIX = [(250, 20, 420, 90)]
POST_PIX = [(120, 60, 132, 100)]


def median_rgb(img: np.ndarray, boxes) -> tuple[float, float, float]:
    pix = np.concatenate([img[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in boxes])
    b, g, r = np.median(pix, 0) / 255.0
    return float(r), float(g), float(b)


def material(stage, name, rgb, roughness=0.6):
    m = UsdShade.Material.Define(stage, f"/Background/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"/Background/Looks/{name}/PBR")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def panel(stage, name, corners, mat):
    mesh = UsdGeom.Mesh.Define(stage, f"/Background/{name}")
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([Gf.Vec3f(*np.min(corners, 0)), Gf.Vec3f(*np.max(corners, 0))])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def box(stage, name, lo, hi, mat=None, collider=False, visible=True):
    cube = UsdGeom.Cube.Define(stage, f"/Background/{name}")
    cube.CreateSizeAttr(1.0)
    lo, hi = np.array(lo), np.array(hi)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    xf.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if not visible:
        cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return cube


def main() -> None:
    img = cv2.imread(str(OUT / "median_first_top.png"))
    table_rgb, wall_rgb, post_rgb = median_rgb(img, TABLE_PIX), median_rgb(img, WALL_PIX), median_rgb(img, POST_PIX)
    USD.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(USD))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Background")
    stage.SetDefaultPrim(root.GetPrim())
    t_mat = material(stage, "jam_table", table_rgb, 0.7)
    w_mat = material(stage, "jam_walls", wall_rgb, 0.9)
    p_mat = material(stage, "aluminium_posts", post_rgb, 0.4)
    z = TABLE_Z + 0.0004
    panel(stage, "table_surface", [(X0, -HALF_Y, z), (X1, -HALF_Y, z), (X1, HALF_Y, z), (X0, HALF_Y, z)], t_mat)
    panel(stage, "back_wall", [(X1, -HALF_Y, TABLE_Z), (X1, HALF_Y, TABLE_Z), (X1, HALF_Y, WALL_TOP), (X1, -HALF_Y, WALL_TOP)], w_mat)
    for name, y in (("left_wall", HALF_Y), ("right_wall", -HALF_Y)):
        panel(stage, name, [(-0.2, y, TABLE_Z), (X1, y, TABLE_Z), (X1, y, WALL_TOP), (-0.2, y, WALL_TOP)], w_mat)
    for name, y in (("left_back_post", HALF_Y - 0.015), ("right_back_post", -HALF_Y + 0.015)):
        box(stage, name, (X1 - 0.03, y - 0.015, TABLE_Z), (X1, y + 0.015, WALL_TOP), p_mat)
    # static collider: the jam table beyond the workstation collider (top flush with the table)
    box(stage, "table_extension_collider", (X0, -HALF_Y, TABLE_Z - 0.05), (X1, HALF_Y, TABLE_Z), collider=True, visible=False)
    stage.GetRootLayer().Save()
    meta = {"usd": str(USD), "table_rgb": table_rgb, "wall_rgb": wall_rgb, "post_rgb": post_rgb,
            "table_xy_sim_m": [[X0, X1], [-HALF_Y, HALF_Y]], "source": "median_first_top.png"}
    (ASSETS / "background/jam_station.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
