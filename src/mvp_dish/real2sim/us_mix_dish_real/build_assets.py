"""Compile the 13 jam objects and 2 bins into simulator USDs + one catalog.

Geometry comes from measure_assets.py (multi-view silhouette fit in the calibrated jam cameras):
round objects use the measured rim radius R, base ratio and height h; bins use the measured top
L x W, wall taper and height H. What a silhouette cannot see is an explicit, recorded prior:
wall thickness, floor height, well depth (plates), bowl curvature, density and friction.

Appearance: the visible top surface (plate face / vessel interior and rim) is baked into a planar
texture by projecting each texel's 3-D surface point into the identity's solo-episode views (top
and wrist cameras, highest-resolution view whose SAM mask contains the point and the robot does not
hide it). The outer wall gets the median observed exterior colour. Bins use their median colour.

Physics: shell volume from the revolved profile x density (melamine/plastic prior 1500 kg/m3),
friction .55/.40, restitution .08; convex-hull collider strips on the inner and outer surfaces keep
cavities open. Bins: convex wall/floor slabs, mass 1.0 kg (they are made kinematic in evaluation).

    ~/miniforge3/envs/yam_lab/bin/python build_assets.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from station_model import Camera  # noqa: E402

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real")
MEAS = OUT / "measure"
FRAMES = OUT / "s0_frames"
VIEWS = OUT / "views"
TABLE_Z = 0.7517 - 0.76
SEGMENTS = 96
DENSITY = 1500.0
FRICTION = {"static_friction": 0.55, "dynamic_friction": 0.40, "restitution": 0.08}
WALL = {"dishes": 0.004, "bowls": 0.004, "cups": 0.003, "tumblers": 0.003}


# ----------------------------------------------------------------------------- profiles
def profiles(cls: str, R: float, ratio: float, h: float) -> tuple[list, list, dict]:
    """Outer (base centre -> rim) and inner (rim -> floor centre) (r, z) polylines + priors."""
    t = WALL[cls]
    rb = R * ratio
    if cls == "dishes":
        well = max(0.003, 0.35 * h)  # top of the plate face; rim rises to h
        outer = [(0.0, 0.0), (rb, 0.0), (rb + 0.45 * (R - rb), 0.45 * h), (R, h)]
        inner = [(R - t, h), (rb + 0.25 * (R - rb), well + 0.15 * (h - well)), (rb * 0.85, well), (0.0, well)]
        priors = {"wall_m": t, "well_height_m": well, "profile": "flat face, straight flared rim"}
    elif cls == "bowls":
        zs = np.linspace(0, 1, 9)
        outer = [(0.0, 0.0)] + [(rb + (R - rb) * z ** 0.55, h * z) for z in zs]
        floor = 0.006
        zi = np.linspace(1, 0, 9)
        inner = [(max(rb + (R - rb) * z ** 0.55 - t, 0.0), floor + (h - floor) * z) for z in zi] + [(0.0, floor)]
        inner[0] = (R - t, h)
        priors = {"wall_m": t, "floor_m": floor, "profile": "r(z) = rb + (R-rb)(z/h)^0.55"}
    else:  # cups, tumblers: straight taper
        floor = 0.005
        outer = [(0.0, 0.0), (rb, 0.0), (R, h)]
        inner = [(R - t, h), (rb - t, floor), (0.0, floor)]
        priors = {"wall_m": t, "floor_m": floor, "profile": "straight taper"}
    return outer, inner, priors


def surface_z(inner: list, r: float) -> float:
    """Height of the inner (top-visible) surface at radius r."""
    pts = sorted(inner, key=lambda p: p[0])
    rs = np.array([p[0] for p in pts])
    zs = np.array([p[1] for p in pts])
    return float(np.interp(r, rs, zs))


def shell_volume(outer: list, inner: list, wall: float) -> float:
    """Material volume of a wall of thickness `wall` under the inner (visible) surface, plus a foot ring.

    The space between a plate face and the table is hollow (foot ring), so the solid between the
    outer and inner profiles is not material; use inner surface area x wall thickness instead.
    """
    area = 0.0
    for (r0, z0), (r1, z1) in zip(inner, inner[1:]):
        area += 2 * math.pi * 0.5 * (r0 + r1) * math.hypot(r1 - r0, z1 - z0)
    rb = outer[1][0]
    foot = 2 * math.pi * rb * 0.006 * wall
    return float(area * wall + foot)


# ----------------------------------------------------------------------------- appearance
def load_mask(sid: str, idx: int, view: str) -> np.ndarray | None:
    path = MEAS / "masks" / f"{sid}_{idx}_{view}.npy"
    if not path.exists():
        return None
    return np.unpackbits(np.load(path))[:480 * 640].reshape(480, 640).astype(bool)


def bake_top_texture(R: float, inner: list, pose: list, sid: str, idx: int, cams: dict, group: str,
                     size: int = 256) -> tuple[np.ndarray, dict]:
    """Planar texture over [-R, R]^2 (u = +x, v = -y) sampled from the best view per texel."""
    xs = (np.arange(size) + 0.5) / size * 2 * R - R
    X, Y = np.meshgrid(xs, -xs)
    r = np.hypot(X, Y)
    Z = np.vectorize(lambda rr: surface_z(inner, min(rr, R)))(r)
    P = np.stack([X + pose[0], Y + pose[1], Z + TABLE_Z], -1).reshape(-1, 3)
    best = np.zeros((size * size, 3), np.float32)
    best_score = np.zeros(size * size)
    used = {}
    for view, cam in cams.items():
        img = cv2.imread(str(FRAMES / f"{group}_{sid}_{view}_first.png"))
        mask = load_mask(sid, idx, view)
        if img is None or mask is None:
            continue
        mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        robot = cv2.imread(str(VIEWS / f"{sid}_{view}_robot.png"), 0) > 0
        uv, depth = cam.project(P)
        ok = (depth > 0.02) & (uv[:, 0] >= 0) & (uv[:, 0] < 639) & (uv[:, 1] >= 0) & (uv[:, 1] < 479)
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, 639)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, 479)
        ok &= mask[vi, ui] & ~robot[vi, ui] & (r.reshape(-1) <= R)
        # resolution score: pixels per metre at that depth
        score = np.where(ok, cam.fx / np.maximum(depth, 1e-3), 0)
        colors = cv2.remap(img, uv[:, 0].astype(np.float32).reshape(size, size), uv[:, 1].astype(np.float32).reshape(size, size),
                           cv2.INTER_LINEAR).reshape(-1, 3)
        take = score > best_score
        best[take] = colors[take]
        best_score[take] = score[take]
        used[view] = int(take.sum())
    tex = best.reshape(size, size, 3).astype(np.uint8)
    known = (best_score > 0).reshape(size, size)
    inside = (r <= R)
    fill = np.median(tex[known], 0) if known.any() else np.array([128, 128, 128])
    missing = inside & ~known
    if known.any() and missing.any():
        tex = cv2.inpaint(tex, missing.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    tex[~inside] = fill.astype(np.uint8)
    return tex, {"views_used_texels": used, "coverage": float(known[inside].mean()), "fill_bgr": fill.tolist()}


def exterior_color(sid: str, idx: int, group: str) -> list[float]:
    """Median BGR of the object's mask in the wrist view where it is largest (else top)."""
    best = None
    for view in ("left", "right", "top"):
        mask = load_mask(sid, idx, view)
        if mask is None or mask.sum() < 100:
            continue
        if best is None or (view != "top" and mask.sum() > best[1].sum()):
            best = (view, mask)
        if view == "top" and best[0] == "top":
            best = (view, mask)
    view, mask = best
    img = cv2.imread(str(FRAMES / f"{group}_{sid}_{view}_first.png"))
    pix = img[cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)]
    return np.median(pix, 0).tolist()


# ----------------------------------------------------------------------------- USD
def preview_material(stage, path: str, rgb, roughness: float, texture: str | None = None):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if texture:
        uv = UsdShade.Shader.Define(stage, path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def revolve_mesh(stage, path: str, rings: list, uv_radius: float | None):
    pts, faces, counts, face_uv = [], [], [], []
    for r, z in rings:
        for i in range(SEGMENTS):
            a = 2 * math.pi * i / SEGMENTS
            pts.append(Gf.Vec3f(r * math.cos(a), r * math.sin(a), z))
    for row in range(len(rings) - 1):
        for i in range(SEGMENTS):
            a = row * SEGMENTS + i
            b = row * SEGMENTS + (i + 1) % SEGMENTS
            c = (row + 1) * SEGMENTS + (i + 1) % SEGMENTS
            d = (row + 1) * SEGMENTS + i
            faces += [a, b, c, d]
            counts.append(4)
            if uv_radius:
                for k in (a, b, c, d):
                    p = pts[k]
                    face_uv.append(Gf.Vec2f(0.5 + p[0] / (2 * uv_radius), 0.5 + p[1] / (2 * uv_radius)))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    rmax = max(r for r, _ in rings)
    mesh.CreateExtentAttr([Gf.Vec3f(-rmax, -rmax, min(z for _, z in rings)), Gf.Vec3f(rmax, rmax, max(z for _, z in rings))])
    if uv_radius:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(face_uv)
    return mesh


def convex_piece(stage, path: str, points: np.ndarray, physics_material) -> None:
    mesh = UsdGeom.Mesh.Define(stage, path)
    hull = cv2.convexHull  # noqa: F841  (points are already a convex set: a thick quad or box)
    pts = [Gf.Vec3f(*map(float, p)) for p in points]
    mesh.CreatePointsAttr(pts)
    # Faces of an 8-point hexahedron in the order: top quad (0..3), bottom quad (4..7)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 7, 6, 5, 4, 4, 5, 1, 0, 3, 2, 6, 7, 0, 3, 7, 4, 5, 6, 2, 1])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(physics_material, materialPurpose="physics")


def band_strips(stage, prefix: str, rings: list, thickness: float, inward: bool, pm, sectors: int = 16) -> int:
    """Thick convex strips along a revolved polyline; thickness offset along the in-plane normal."""
    count = 0
    for k, ((r0, z0), (r1, z1)) in enumerate(zip(rings, rings[1:])):
        if abs(r1 - r0) < 1e-6 and abs(z1 - z0) < 1e-6:
            continue
        tx, tz = r1 - r0, z1 - z0
        norm = math.hypot(tx, tz)
        nx, nz = -tz / norm, tx / norm  # left normal of the polyline in the (r, z) plane
        if not inward:
            nx, nz = -nx, -nz
        for s in range(sectors):
            a0, a1 = 2 * math.pi * s / sectors, 2 * math.pi * (s + 1) / sectors
            pts = []
            for off in (0.0, thickness):
                for (r, z), a in (((r0, z0), a0), ((r0, z0), a1), ((r1, z1), a1), ((r1, z1), a0)):
                    rr = max(r + nx * off, 0.0)
                    pts.append((rr * math.cos(a), rr * math.sin(a), max(z + nz * off, 0.0)))
            convex_piece(stage, f"{prefix}_{k}_{s}", np.array(pts), pm)
            count += 1
    return count


def physics_prior(stage, root, mass: float) -> UsdShade.Material:
    pm = UsdShade.Material.Define(stage, "/Asset/Looks/PhysicsPrior")
    api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION["static_friction"])
    api.CreateDynamicFrictionAttr(FRICTION["dynamic_friction"])
    api.CreateRestitutionAttr(FRICTION["restitution"])
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
    return pm


def build_round(ident: str, info: dict, meas: dict, labels: dict, manifest: dict, cams_all: dict) -> dict:
    cls = info["class"]
    shape = meas["shape"]
    R, ratio, h = shape["rim_radius_m"], shape["base_ratio"], shape["height_m"]
    outer, inner, priors = profiles(cls, R, ratio, h)
    solo = info["solo"]
    rec = next(i for i in meas["instances"] if i["episode"] == solo)
    idx = rec["index"]
    group = manifest[solo]["group"]
    cams = {k: Camera.from_dict(v) for k, v in cams_all[solo].items()}
    tex, tex_info = bake_top_texture(R, inner, rec["pose"], solo, idx, cams, group)
    if cls != "dishes":
        # Vessel interiors are plain; texels on the near inner wall are hidden behind the rim from every
        # first-frame view and pick up rim highlights, so use the median observed interior colour.
        inside = np.hypot(*np.meshgrid(np.linspace(-1, 1, tex.shape[1]), np.linspace(-1, 1, tex.shape[0]))) <= 0.95
        tex[:] = np.median(tex[inside], 0).astype(np.uint8)
        tex_info["interior"] = "uniform median of observed interior texels"
    tex_dir = ASSETS / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    tex_path = tex_dir / f"{ident}_top.png"
    cv2.imwrite(str(tex_path), tex)
    side_bgr = exterior_color(solo, idx, group)
    volume = shell_volume(outer, inner, priors["wall_m"])
    mass = float(np.clip(volume * DENSITY, 0.03, 0.8))
    usd_path = ASSETS / cls / f"{ident}.usd"
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    top_mat = preview_material(stage, "/Asset/Looks/ObservedTop", (1, 1, 1), 0.35, f"../textures/{ident}_top.png")
    side_mat = preview_material(stage, "/Asset/Looks/ObservedExterior", tuple(float(c) / 255 for c in side_bgr[::-1]), 0.4)
    rim = [outer[-1], inner[0]]
    m_outer = revolve_mesh(stage, "/Asset/Visual/Outer", outer + [rim[1]], None)
    m_inner = revolve_mesh(stage, "/Asset/Visual/Inner", inner, R)
    UsdShade.MaterialBindingAPI.Apply(m_outer.GetPrim()).Bind(side_mat)
    UsdShade.MaterialBindingAPI.Apply(m_inner.GetPrim()).Bind(top_mat)
    pm = physics_prior(stage, root, mass)
    UsdGeom.Xform.Define(stage, "/Asset/Collisions").CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    t = priors["wall_m"]
    n = band_strips(stage, "/Asset/Collisions/Inner", inner, t, inward=True, pm=pm)
    n += band_strips(stage, "/Asset/Collisions/Outer", outer[1:], t, inward=True, pm=pm)
    # solid floor slab so contact on the base is continuous
    floor_top = min(p[1] for p in inner if p[0] == 0.0)
    for s in range(8):
        a0, a1 = 2 * math.pi * s / 8, 2 * math.pi * (s + 1) / 8
        rb = max(outer[1][0], 0.01)
        pts = [(0, 0, floor_top), (rb * math.cos(a0), rb * math.sin(a0), floor_top), (rb * math.cos(a1), rb * math.sin(a1), floor_top), (0, 0, floor_top),
               (0, 0, 0), (rb * math.cos(a0), rb * math.sin(a0), 0), (rb * math.cos(a1), rb * math.sin(a1), 0), (0, 0, 0)]
        pts[3] = (0.0005 * math.cos((a0 + a1) / 2), 0.0005 * math.sin((a0 + a1) / 2), floor_top)
        pts[7] = (0.0005 * math.cos((a0 + a1) / 2), 0.0005 * math.sin((a0 + a1) / 2), 0)
        convex_piece(stage, f"/Asset/Collisions/Floor_{s}", np.array(pts), pm)
        n += 1
    root.GetPrim().CreateAttribute("real2sim:source", Sdf.ValueTypeNames.String).Set(
        f"jam 20261116 solo {solo}; measure_assets.py multi-view frustum fit")
    stage.GetRootLayer().Save()
    return {"id": ident, "kind": "object", "class": cls, "usd": str(usd_path.relative_to(ASSETS)),
            "texture": str(tex_path.relative_to(ASSETS)),
            "bounds_m": [[-R, -R, 0.0], [R, R, h]],
            "physics": {"mass_kg": mass, **FRICTION, "density_kg_m3": DENSITY, "shell_volume_m3": volume,
                        "source": "inner surface area x wall prior x density prior (+ foot ring); unmeasured"},
            "geometry": {"rim_radius_m": R, "base_radius_m": R * ratio, "height_m": h, **priors,
                         "outer_profile": outer, "inner_profile": inner},
            "appearance": {"exterior_bgr": side_bgr, **tex_info},
            "source": {"solo_episode": solo, "instances": len(meas["instances"]), "fit_loss": meas["loss"],
                       "dropped_views": meas["dropped_views"]},
            "status": "provisional: silhouette-measured hull, prior interior"}


def build_bin(ident: str, info: dict, meas: dict, labels: dict, manifest: dict, cams_all: dict,
              collider_margin: float = 0.0, suffix: str = "") -> dict:
    """collider_margin > 0 thickens the wall/floor colliders outward/downward (interior and visual
    unchanged): 5 mm convex walls let plates pressed against them interpenetrate (v2 fix)."""
    s = meas["shape"]
    L, W, H, taper = s["length_m"], s["width_m"], s["height_m"], s["taper_m"]
    solo = info["solo"]
    rec = next(i for i in meas["instances"] if i["episode"] == solo)
    group = manifest[solo]["group"]
    mask = load_mask(solo, rec["index"], "top")
    img = cv2.imread(str(FRAMES / f"{group}_{solo}_top_first.png"))
    bgr = np.median(img[cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)], 0).tolist()
    usd_path = ASSETS / "bins" / f"{ident}{suffix}.usd"
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    mat = preview_material(stage, "/Asset/Looks/ObservedColor", tuple(float(c) / 255 for c in bgr[::-1]), 0.45)
    t = 0.005
    floor_t = 0.006

    def rect(z, inset):
        hx, hy = L / 2 - inset, W / 2 - inset
        return [(-hx, -hy, z), (hx, -hy, z), (hx, hy, z), (-hx, hy, z)]

    # visual: outer walls + rim + inner walls + floor, as one closed mesh of quads
    outer_top, outer_bot = rect(H, 0.0), rect(0.0, taper)
    inner_top, inner_bot = rect(H, t), rect(floor_t, taper + t)
    pts = outer_top + outer_bot + inner_top + inner_bot
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces += [[i, j, 4 + j, 4 + i]]            # outer wall
        faces += [[8 + i, 12 + i, 12 + j, 8 + j]]  # inner wall
        faces += [[i, 8 + i, 8 + j, j]]            # rim
    faces += [[4, 7, 6, 5], [12, 13, 14, 15]]      # outer bottom, inner floor
    mesh = UsdGeom.Mesh.Define(stage, "/Asset/Visual/Shell")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([k for f in faces for k in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([Gf.Vec3f(-L / 2, -W / 2, 0), Gf.Vec3f(L / 2, W / 2, H)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    pm = physics_prior(stage, root, 1.0)
    UsdGeom.Xform.Define(stage, "/Asset/Collisions").CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    m = collider_margin
    c_outer_top, c_outer_bot = rect(H, -m), rect(-m, taper - m)
    for i in range(4):
        j = (i + 1) % 4
        slab = np.array([c_outer_top[i], c_outer_top[j], c_outer_bot[j], c_outer_bot[i],
                         inner_top[i], inner_top[j], inner_bot[j], inner_bot[i]])
        # convexHull approximation: vertex order is irrelevant
        convex_piece(stage, f"/Asset/Collisions/Wall_{i}", slab, pm)
    floor = np.array(rect(floor_t, taper) + rect(-m, taper - m))
    convex_piece(stage, "/Asset/Collisions/Floor", floor, pm)
    root.GetPrim().CreateAttribute("real2sim:source", Sdf.ValueTypeNames.String).Set(
        f"jam 20261116 solo {solo}; measure_assets.py multi-view box-frustum fit")
    stage.GetRootLayer().Save()
    return {"id": ident, "kind": "bin", "class": "bins", "usd": str(usd_path.relative_to(ASSETS)),
            "collider_margin_m": m,
            "bounds_m": [[-L / 2, -W / 2, 0.0], [L / 2, W / 2, H]],
            "physics": {"mass_kg": 1.0, **FRICTION, "source": "prior; bin is kinematic in evaluation"},
            "geometry": {"length_m": L, "width_m": W, "height_m": H, "bottom_inset_m": taper, "wall_m": t, "floor_m": floor_t},
            "appearance": {"median_bgr": bgr},
            "source": {"solo_episode": solo, "instances": len(meas["instances"]), "fit_loss": meas["loss"]},
            "status": "provisional: silhouette-measured box frustum"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--bin-v2", action="store_true",
                        help="Only write bins/<id>_v2.usd with 15 mm-thicker wall/floor colliders (catalog untouched)")
    args = parser.parse_args()
    labels = json.loads((ASSETS / "metadata/first_frame_labels.json").read_text())
    measurements = json.loads((MEAS / "measurements.json").read_text())
    manifest = {e["episode_id"].removeprefix("episode_20261116_"): e for e in
                json.loads((ASSETS / "metadata/source_manifest.json").read_text())["episodes"]}
    cams_all = json.loads((VIEWS / "cameras.json").read_text())
    if args.bin_v2:
        for ident, info in labels["identities"].items():
            if info["class"] == "bins":
                e = build_bin(ident, info, measurements[ident], labels, manifest, cams_all, collider_margin=0.015, suffix="_v2")
                print("v2", ident, e["usd"])
        return
    catalog_path = ASSETS / "catalog.json"
    catalog = json.loads(catalog_path.read_text()) if catalog_path.exists() else {"assets": []}
    by_id = {a["id"]: a for a in catalog["assets"]}
    for ident, info in labels["identities"].items():
        if args.ids and ident not in args.ids:
            continue
        meas = measurements[ident]
        entry = (build_bin if info["class"] == "bins" else build_round)(ident, info, meas, labels, manifest, cams_all)
        by_id[ident] = entry
        print(ident, entry["class"], {k: round(v, 4) for k, v in entry["geometry"].items() if isinstance(v, float)},
              "mass", round(entry["physics"]["mass_kg"], 3))
    catalog = {"name": "us_mix_dish_real", "root": str(ASSETS),
               "paths": "usd/texture paths are relative to root",
               "source": "jam station real VLA eval, 2026-11-16 (solo episodes)",
               "assets": [by_id[k] for k in labels["identities"] if k in by_id]}
    catalog_path.write_text(json.dumps(catalog, indent=1))
    print("wrote", catalog_path)


if __name__ == "__main__":
    main()
