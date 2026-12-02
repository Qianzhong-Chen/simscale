"""SAM 3D bins for the jam station: source masks -> official SAM 3D mesh -> metric USD.

    # 1. SAM2 masks of the selected wrist views (yam_lab env)
    ~/miniforge3/envs/yam_lab/bin/python sam3d_bins.py masks
    # 2. official SAM 3D Objects, one model load (SAM 3D env, needs ~25 GiB free GPU)
    /nfs_us/david_chen/dataset/sam3d_blender_ab_tools/sam3d_env/bin/python \
        ../ab_test/team_a/scripts/run_sam3d_batch.py --inputs <OUT>/inputs/index.json --output-dir <OUT>/candidates
    # 3. orient, scale to the measured outer size, CoACD collision, USD (yam_lab env)
    ~/miniforge3/envs/yam_lab/bin/python sam3d_bins.py compile --pick gray_bin=<candidate> blue_crate=<candidate>

The candidates are single-view reconstructions. Their footprint and height are scaled per axis to the
multi-view silhouette measurement (catalog `geometry`), so the metric size stays the measured one
and SAM 3D supplies the shape detail (ribs, lip, sloped walls, feet) and colour.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/sam3d_bins")
FRAMES = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/s0_frames")

# (bin, frame stem, box x0 y0 x1 y1 in 640x480, extra positive points (shadowed walls),
#  negative points (gripper fingers)); the box centre is always a positive point.
VIEWS = [
    ("gray_bin", "solo_083559_804_238caec3_right", [5, 50, 340, 335], [], [[90, 400], [520, 400]]),
    ("gray_bin", "solo_084139_204_7aea37c0_right", [5, 50, 305, 330], [], [[90, 400], [520, 400]]),
    ("gray_bin", "success_091028_181_243b9f62_right", [15, 55, 335, 335], [], [[90, 400], [520, 400]]),
    ("blue_crate", "solo_084806_932_8723790b_right", [150, 0, 545, 330],
     [[333, 267], [453, 120], [507, 240]], [[90, 420], [560, 420]]),
    ("blue_crate", "solo_084235_847_2932afe5_right", [120, 35, 480, 330], [], [[90, 420], [520, 420]]),
    ("blue_crate", "success_090355_861_32712a7a_left", [165, 0, 585, 335],
     [[320, 267], [493, 147], [547, 267]], [[90, 420], [480, 420]]),
]


def cmd_masks(_: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import torch
    from transformers import Sam2Model, Sam2Processor

    name = "facebook/sam2.1-hiera-large"
    processor = Sam2Processor.from_pretrained(name)
    model = Sam2Model.from_pretrained(name).to("cuda").eval()
    (OUT / "inputs").mkdir(parents=True, exist_ok=True)
    rows, sheet = [], []
    for ident, stem, box, positives, negatives in VIEWS:
        bgr = cv2.imread(str(FRAMES / f"{stem}_first.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        points = [[[[cx, cy]] + positives + negatives]]
        labels = [[[1] * (1 + len(positives)) + [0] * len(negatives)]]
        inputs = processor(images=rgb, input_boxes=[[box]], input_points=points, input_labels=labels,
                           return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inputs, multimask_output=False)
        mask = processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0][0, 0].numpy()
        mask = mask.astype(np.uint8)
        # keep the largest component, fill holes (the open bin interior must stay part of the object)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n > 1:
            mask = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        mask = cv2.drawContours(np.zeros_like(mask), contours, -1, 1, -1)
        cid = f"{ident}__{stem.split('_', 1)[1][:6]}_{stem.rsplit('_', 1)[1]}"
        image_path, mask_path = OUT / "inputs" / f"{cid}.png", OUT / "inputs" / f"{cid}_mask.png"
        cv2.imwrite(str(image_path), bgr)
        cv2.imwrite(str(mask_path), mask * 255)
        edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        rows.append({"id": cid, "asset_id": cid, "bin": ident, "frame": stem, "image": str(image_path),
                     "mask": str(mask_path), "mask_area_px": int(mask.sum()), "touches_frame_edge": edge,
                     "prompt": {"box": box, "positive": [[cx, cy]] + positives, "negatives": negatives}})
        over = bgr.copy()
        over[mask > 0] = (0.5 * over[mask > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        cv2.rectangle(over, tuple(box[:2]), tuple(box[2:]), (0, 255, 0), 2)
        cv2.putText(over, f"{cid} area={mask.sum()} edge={edge}", (6, 20), 0, 0.5, (0, 0, 255), 2)
        sheet.append(cv2.resize(over, (480, 360)))
        print(cid, int(mask.sum()), "edge" if edge else "")
    (OUT / "inputs" / "index.json").write_text(json.dumps(rows, indent=2) + "\n")
    grid = np.concatenate([np.concatenate(sheet[i:i + 3], 1) for i in range(0, len(sheet), 3)], 0)
    cv2.imwrite(str(OUT / "inputs" / "masks_sheet.jpg"), grid)


BACKING_M = 0.020  # minimum collider wall/floor thickness (5 mm walls let plates through, see findings)


def first_hits(mesh, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Distance to the first hit along each ray (nan if none)."""
    from trimesh.ray.ray_triangle import RayMeshIntersector
    locs, rays, _ = RayMeshIntersector(mesh).intersects_location(origins, dirs, multiple_hits=True)
    out = np.full(len(origins), np.nan)
    if len(rays):
        d = np.einsum("ij,ij->i", locs - origins[rays], dirs[rays])
        for r, dist in zip(rays, d):
            if dist > 1e-6 and not dist >= out[r]:
                out[r] = dist
    return out


def canonical(mesh, target: np.ndarray, probe):
    """Rotate the OBB to axes (x short footprint, y long, z up, opening +z); scale per axis to `target`."""
    import trimesh
    to_obb, ext = trimesh.bounds.oriented_bounds(mesh)
    m = mesh.copy()
    m.apply_transform(to_obb)
    order = np.argsort(ext)  # height is the smallest extent of an open bin
    v = np.asarray(m.vertices)[:, [order[1], order[2], order[0]]].copy()
    perm = np.eye(3)[[order[1], order[2], order[0]]]
    if np.linalg.det(perm) < 0:  # keep a proper rotation (no mirror)
        v[:, 0] *= -1
    m = trimesh.Trimesh(v, np.asarray(m.faces), vertex_colors=m.visual.vertex_colors, process=False)
    # opening side: rays into the middle of the footprint stop far deeper from the open side
    lo, hi = m.bounds
    gx, gy = np.meshgrid(np.linspace(-0.2, 0.2, 5) * (hi[0] - lo[0]), np.linspace(-0.2, 0.2, 5) * (hi[1] - lo[1]))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    small = probe(m)
    down = first_hits(small, np.column_stack([pts, np.full(len(pts), hi[2] + 1)]), np.tile([0, 0, -1.0], (len(pts), 1))) - 1
    up = first_hits(small, np.column_stack([pts, np.full(len(pts), lo[2] - 1)]), np.tile([0, 0, 1.0], (len(pts), 1))) - 1
    flipped = bool(np.nanmedian(up) > np.nanmedian(down))
    if flipped:  # rotate 180 degrees about x
        m.vertices = np.asarray(m.vertices) * [1, -1, -1]
    raw_ext = m.extents.copy()
    scale = target / raw_ext
    v = np.asarray(m.vertices) * scale
    v -= [(v[:, 0].min() + v[:, 0].max()) / 2, (v[:, 1].min() + v[:, 1].max()) / 2, v[:, 2].min()]
    m.vertices = v
    return m, {"obb_extents_sam_units": ext.tolist(), "axis_order_xyz_from_obb": order.tolist(),
               "flipped_opening": flipped, "sam_extents_after_rotation": raw_ext.tolist(),
               "scale_xyz": scale.tolist(), "anisotropy": float(scale.max() / scale.min()),
               "sam_aspect_y_over_x": float(raw_ext[1] / raw_ext[0]), "measured_aspect_y_over_x": float(target[1] / target[0]),
               "sam_height_over_x": float(raw_ext[2] / raw_ext[0]), "measured_height_over_x": float(target[2] / target[0])}


def decimate(mesh, faces: int):
    import pymeshlab
    import trimesh
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)))
    if len(mesh.faces) > faces:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservetopology=True)
    s = ms.current_mesh()
    return trimesh.Trimesh(s.vertex_matrix(), s.face_matrix(), process=False)


def inner_profile(small, ext: np.ndarray) -> dict:
    """Floor top and the four inner wall planes (offset + slope with height) from rays cast in the cavity."""
    hx, hy, h = ext[0] / 2, ext[1] / 2, ext[2]
    g = np.column_stack([a.ravel() for a in np.meshgrid(np.linspace(-.25, .25, 5) * hx * 2, np.linspace(-.25, .25, 5) * hy * 2)])
    d = first_hits(small, np.column_stack([g, np.full(len(g), h + 0.5)]), np.tile([0, 0, -1.0], (len(g), 1)))
    floor = float(np.nanmedian(h + 0.5 - d))
    zs = np.linspace(floor + 0.012, h - 0.012, 6)
    walls = {}
    for name, axis, sign in (("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1)):
        other = 1 - axis
        lat = np.linspace(-.3, .3, 7) * ext[other]
        o = np.array([[0.0, 0.0, z] for z in zs for _ in lat])
        o[:, other] = np.tile(lat, len(zs))
        dirs = np.zeros_like(o)
        dirs[:, axis] = sign
        dist = first_hits(small, o, dirs)
        ok = np.isfinite(dist)
        z = o[ok, 2]
        coef = np.polyfit(z, dist[ok], 1)  # inner wall distance from the centre axis vs height
        walls[name] = {"axis": axis, "sign": sign, "slope": float(coef[0]), "offset": float(coef[1]),
                       "at_floor_m": float(np.polyval(coef, floor)), "at_rim_m": float(np.polyval(coef, h)),
                       "rays_hit": int(ok.sum()), "rays": int(len(dist)),
                       "residual_mm": float(np.std(dist[ok] - np.polyval(coef, z)) * 1000)}
    return {"floor_top_m": floor, "rim_top_m": float(h), "walls": walls}


def backing_slabs(profile: dict) -> list[np.ndarray]:
    """Convex slabs: each wall from its inner surface outward BACKING_M, the floor BACKING_M under its top."""
    f, h, w, t = profile["floor_top_m"], profile["rim_top_m"], profile["walls"], BACKING_M
    zb = max(0.0, f - t)

    def d(name, z):
        return w[name]["slope"] * z + w[name]["offset"]

    slabs = []
    for name in w:
        axis, sign = w[name]["axis"], w[name]["sign"]
        other = 1 - axis
        oname = ("+y", "-y") if axis == 0 else ("+x", "-x")
        pts = []
        for z in (zb, h):
            for off in (0.0, t):
                for lat in (d(oname[0], z) + t, -(d(oname[1], z) + t)):
                    p = np.zeros(3)
                    p[axis] = sign * (d(name, z) + off)
                    p[other] = lat
                    p[2] = z
                    pts.append(p)
        slabs.append(np.array(pts))
    floor = []
    for z in (zb, f):
        for sx, nx in ((1, "+x"), (-1, "-x")):
            for sy, ny in ((1, "+y"), (-1, "-y")):
                floor.append([sx * d(nx, f), sy * d(ny, f), z])
    slabs.append(np.array(floor))
    return slabs


def cavity_intrusion(hulls: list, profile: dict) -> float:
    """Fraction of a grid filling the inner cavity (5 mm clear of walls/floor) that lies inside any collider hull."""
    import trimesh
    w, f, h = profile["walls"], profile["floor_top_m"], profile["rim_top_m"]
    pts = []
    for z in np.linspace(f + 0.008, h - 0.005, 8):
        xs = np.linspace(-(w["-x"]["slope"] * z + w["-x"]["offset"]) + 0.005, w["+x"]["slope"] * z + w["+x"]["offset"] - 0.005, 12)
        ys = np.linspace(-(w["-y"]["slope"] * z + w["-y"]["offset"]) + 0.005, w["+y"]["slope"] * z + w["+y"]["offset"] - 0.005, 12)
        pts += [[x, y, z] for x in xs for y in ys]
    pts = np.array(pts)
    inside = np.zeros(len(pts), bool)
    for hull in hulls:
        hm = hull if isinstance(hull, trimesh.Trimesh) else trimesh.points.PointCloud(hull).convex_hull
        n, p0 = hm.face_normals, hm.triangles[:, 0]
        inside |= np.all(np.einsum("fk,pk->pf", n, pts) - np.einsum("fk,fk->f", n, p0)[None] <= 0, axis=1)
    return float(inside.mean())


def write_usd(path: Path, visual, hulls: list, slabs: list[np.ndarray], physics: dict) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    import trimesh

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())

    def mesh_prim(p, verts, faces):
        item = UsdGeom.Mesh.Define(stage, p)
        item.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(verts, np.float32)))
        item.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        item.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).reshape(-1)))
        item.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        item.CreateExtentAttr([Gf.Vec3f(*np.min(verts, 0).tolist()), Gf.Vec3f(*np.max(verts, 0).tolist())])
        return item

    vis = mesh_prim("/Asset/Visual/SAM3D", visual.vertices, visual.faces)
    vis.CreateDoubleSidedAttr(True)
    # GLB vertex colours are sRGB-encoded; displayColor (read through UsdPrimvarReader into diffuseColor) is linear
    srgb = np.asarray(visual.visual.vertex_colors[:, :3], np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    vis.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(linear))
    mat = UsdShade.Material.Define(stage, "/Asset/Looks/SAM3DVertexColor")
    reader = UsdShade.Shader.Define(stage, "/Asset/Looks/SAM3DVertexColor/ColorReader")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    # Fallback = mean linear vertex colour. Without it the reader defaults to (0,0,0): when RTX fails to bind the
    # displayColor primvar at process start, every bin of that process renders solid black (black-bin incidents
    # 2026-11-16/17). With it, a failed bind shows the bin's average colour; a working bind renders unchanged.
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*linear.mean(0).tolist()))
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader.Define(stage, "/Asset/Looks/SAM3DVertexColor/PBR")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(mat)

    pm = UsdShade.Material.Define(stage, "/Asset/Looks/PhysicsPrior")
    api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    api.CreateStaticFrictionAttr(physics["static_friction"])
    api.CreateDynamicFrictionAttr(physics["dynamic_friction"])
    api.CreateRestitutionAttr(physics["restitution"])
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(physics["mass_kg"])
    UsdGeom.Xform.Define(stage, "/Asset/Collisions").CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    pieces = [(f"Hull_{i:03d}", h.vertices, h.faces) for i, h in enumerate(hulls)]
    for i, s in enumerate(slabs):
        hull = trimesh.points.PointCloud(s).convex_hull
        pieces.append((f"Backing_{i}", hull.vertices, hull.faces))
    for name, verts, faces in pieces:
        item = mesh_prim(f"/Asset/Collisions/{name}", verts, faces)
        UsdPhysics.CollisionAPI.Apply(item.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(item.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(pm, materialPurpose="physics")
    root.GetPrim().CreateAttribute("real2sim:sourceMethod", Sdf.ValueTypeNames.String).Set(
        "official SAM 3D Objects mesh, per-axis scaled to multi-view silhouette measurement")
    stage.GetRootLayer().Save()


def cmd_compile(args: argparse.Namespace) -> None:
    import coacd
    import trimesh

    catalog_path = ASSETS / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    by_id = {a["id"]: a for a in catalog["assets"]}
    index = {r["id"]: r for r in json.loads((OUT / "inputs" / "index.json").read_text())}
    picks = dict(p.split("=") for p in args.pick)
    report = {}
    for ident, cid in picks.items():
        old = by_id[ident]
        g = old["geometry"]
        verify = OUT / "verify_report.json"
        if args.dims == "fit":
            # L/W/H of the SAM 3D template fitted to every top view and the wrist views (sam3d_bins.py verify)
            target = np.array(json.loads(verify.read_text())[ident]["sam3d_dims_fit"]["dims_m"])
        else:
            target = np.array([g["length_m"], g["width_m"], g["height_m"]])
        glb = OUT / "candidates" / cid / "sam3d_candidate.glb"
        raw = trimesh.load(glb, force="scene").to_geometry()
        if raw.visual.kind != "vertex":
            raw.visual = raw.visual.to_color()
        mesh, frame = canonical(raw, target, lambda m: decimate(m, 20000))
        small = decimate(mesh, 20000)
        profile = inner_profile(small, mesh.extents)
        coacd_in = decimate(mesh, 6000)
        parts = coacd.run_coacd(coacd.Mesh(np.asarray(coacd_in.vertices, np.float64), np.asarray(coacd_in.faces, np.int32)),
                                threshold=0.04, max_convex_hull=40, preprocess_resolution=50, resolution=1000,
                                mcts_iterations=100, seed=0)
        hulls = [trimesh.Trimesh(v, f, process=False) for v, f in parts]
        intr = [cavity_intrusion([h], profile) for h in hulls]
        # a hull that fills part of the cavity would block placement; the backing slabs carry the walls instead
        dropped = [i for i, x in enumerate(intr) if x > args.max_hull_intrusion]
        hulls_kept = [h for i, h in enumerate(hulls) if i not in dropped]
        slabs = backing_slabs(profile)
        intrusion_final = cavity_intrusion(hulls_kept + slabs, profile)
        new_id = f"{ident}_sam3d"
        usd_rel = f"bins/{new_id}.usd"
        if (ASSETS / usd_rel).exists() and not args.overwrite:
            raise SystemExit(f"{ASSETS / usd_rel} exists; pass --overwrite or pick a new id")
        write_usd(ASSETS / usd_rel, mesh, hulls_kept, slabs, old["physics"])
        lo, hi = mesh.bounds.tolist()
        entry = {
            "id": new_id, "kind": "bin", "class": "bins", "usd": usd_rel, "bounds_m": [lo, hi],
            "physics": old["physics"],
            "geometry": {"length_m": float(mesh.extents[0]), "width_m": float(mesh.extents[1]),
                         "height_m": float(mesh.extents[2]), "inner": profile,
                         "dims_source": ("SAM 3D template L/W/H fitted to all top-camera and 3 wrist silhouettes "
                                         "(verify_report.json); bin poses from the box-frustum fit"
                                         if args.dims == "fit" else "box-frustum silhouette measurement"),
                         "box_frustum_measurement_m": [g["length_m"], g["width_m"], g["height_m"]],
                         "collision": {"coacd_hulls": len(hulls), "coacd_hulls_dropped_cavity_intrusion": dropped,
                                       "backing_slabs": len(slabs), "backing_thickness_m": BACKING_M,
                                       "cavity_intrusion_fraction": intrusion_final},
                         "frame": frame, "visual_faces": int(len(mesh.faces))},
            "appearance": {"source": "SAM 3D vertex colours (sRGB GLB -> linear displayColor)"},
            "source": {**old["source"], "sam3d_view": {k: index[cid][k] for k in ("frame", "image", "mask")},
                       "sam3d_candidate": cid, "sam3d_glb": str(glb), "seed": 42},
            "supersedes": ident,
            "status": "provisional: SAM 3D single-view mesh, per-axis scaled to the silhouette measurement; not human reviewed",
        }
        catalog["assets"] = [a for a in catalog["assets"] if a["id"] != new_id] + [entry]
        for a in catalog["assets"]:
            if a["id"] == ident:
                a["superseded_by"] = new_id
        report[new_id] = {k: entry["geometry"][k] for k in ("length_m", "width_m", "height_m", "collision")}
        report[new_id]["frame"] = frame
        report[new_id]["inner"] = {"floor_top_m": profile["floor_top_m"],
                                   "walls": {k: {kk: round(vv, 4) for kk, vv in w.items() if kk in ("at_floor_m", "at_rim_m", "residual_mm")}
                                             for k, w in profile["walls"].items()}}
        print(json.dumps(report[new_id], indent=1))
    backup = catalog_path.with_name("catalog.before_sam3d_bins.json")
    if not backup.exists():
        backup.write_text(catalog_path.read_text())
    catalog_path.write_text(json.dumps(catalog, indent=1) + "\n")
    (OUT / "compile_report.json").write_text(json.dumps(report, indent=1) + "\n")


def cmd_verify(args: argparse.Namespace) -> None:
    """Silhouette IoU of candidate bin shapes against the real masks (every top view + the SAM 3D wrist views).

    Candidates: the box frustum (catalog v1), SAM 3D scaled per axis to the box measurement, SAM 3D with one
    isotropic scale, and SAM 3D with L/W/H fitted to these views. Bin poses are the top-camera fit."""
    import trimesh
    from scipy.optimize import minimize

    sys.path.insert(0, str(Path(__file__).parent))
    from measure_assets import TABLE_Z, View, bin_points
    from station_model import Camera

    meas = json.loads((OUT.parent / "measure" / "measurements.json").read_text())
    cams_all = json.loads((OUT.parent / "views" / "cameras.json").read_text())
    catalog = {a["id"]: a for a in json.loads((ASSETS / "catalog.json").read_text())["assets"]}
    index = json.loads((OUT / "inputs" / "index.json").read_text())
    report = {}
    sheets = []
    for ident in ("gray_bin", "blue_crate"):
        m = meas[ident]
        shape = [m["shape"][k] for k in ("length_m", "width_m", "height_m", "taper_m")]
        new = catalog[f"{ident}_sam3d"]
        # unit-scale canonical SAM 3D mesh = compiled mesh / per-axis scale
        raw = trimesh.load(new["source"]["sam3d_glb"], force="scene").to_geometry()
        if raw.visual.kind != "vertex":
            raw.visual = raw.visual.to_color()
        target = np.array([new["geometry"]["length_m"], new["geometry"]["width_m"], new["geometry"]["height_m"]])
        canon, frame = canonical(raw, target, lambda x: decimate(x, 20000))
        hull_unit = np.asarray(canon.convex_hull.vertices) / np.array(frame["scale_xyz"])
        sam_ext = hull_unit.max(0) - hull_unit.min(0)
        views = []
        for inst in m["instances"]:
            sid, idx = inst["episode"], inst["index"]
            pose = inst["pose"]
            cams = {k: Camera.from_dict(v) for k, v in cams_all[sid].items()}
            p = OUT.parent / "measure" / "masks" / f"{sid}_{idx}_top.npy"
            valid = cv2.imread(str(OUT.parent / "views" / f"{sid}_top_robot.png"), 0) == 0
            if p.exists():
                mk = np.unpackbits(np.load(p))[:480 * 640].reshape(480, 640).astype(bool)
                views.append(("top", sid, pose, View(cams["top"], mk, valid, "top")))
            for r in index:
                if r["bin"] == ident and r["frame"].split("_", 1)[1].startswith(sid):
                    side = r["frame"].rsplit("_", 1)[1]
                    mk = cv2.imread(r["mask"], 0) > 0
                    vw = cv2.imread(str(OUT.parent / "views" / f"{sid}_{side}_robot.png"), 0) == 0
                    views.append((side, sid, pose, View(cams[side], mk, vw | mk, side)))

        def place(pts_local, pose):
            x, y, yaw = pose
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            out = pts_local.copy()
            out[:, :2] = out[:, :2] @ rot.T + [x, y]
            out[:, 2] += TABLE_Z
            return out

        def ious(make):
            return [(kind, sid, v.iou(make(pose))) for kind, sid, pose, v in views]

        def sam_dims(d):
            return lambda pose: place(hull_unit * (np.asarray(d) / sam_ext), pose)

        def score(rows):
            top = [x for k, _, x in rows if k == "top"]
            wrist = [x for k, _, x in rows if k != "top"]
            return {"top_mean": float(np.mean(top)), "wrist_mean": float(np.mean(wrist)) if wrist else None,
                    "wrist": {f"{s[:6]}_{k}": round(x, 3) for k, s, x in rows if k != "top"}}

        def loss(d):
            rows = ious(sam_dims(d))
            top = np.mean([x for k, _, x in rows if k == "top"])
            wrist = np.mean([x for k, _, x in rows if k != "top"])
            return -(top + wrist) / 2

        measured = np.array(shape[:3])
        res = {"box_frustum_v1": score(ious(lambda pose: bin_points(np.array(shape), np.array(pose)))),
               "sam3d_per_axis_to_measured": score(ious(sam_dims(measured)))}
        iso = minimize(lambda s: loss(sam_ext * s[0]), [measured[0] / sam_ext[0]], method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 60}).x[0]
        res["sam3d_isotropic_fit"] = {**score(ious(sam_dims(sam_ext * iso))), "dims_m": (sam_ext * iso).tolist()}
        fit = minimize(loss, measured, method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 300, "initial_simplex":
                                [measured, measured + [0.03, 0, 0], measured + [0, 0.03, 0], measured + [0, 0, 0.02]]}).x
        res["sam3d_dims_fit"] = {**score(ious(sam_dims(fit))), "dims_m": fit.tolist(),
                                 "aspect_y_over_x": float(fit[1] / fit[0]), "height_over_x": float(fit[2] / fit[0])}
        res["measured_dims_m"] = measured.tolist()
        res["sam3d_unit_aspect_y_over_x"] = float(sam_ext[1] / sam_ext[0])
        res["sam3d_unit_height_over_x"] = float(sam_ext[2] / sam_ext[0])
        res["views"] = {"top": sum(k == "top" for k, *_ in views), "wrist": sum(k != "top" for k, *_ in views)}
        report[ident] = res
        print(ident, json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                                         for kk, vv in v.items()}) for k, v in res.items()}, indent=1))
        # overlay sheet for the wrist views: v1 (red), per-axis measured SAM (yellow), fitted SAM (green)
        for kind, sid, pose, v in views:
            if kind == "top":
                continue
            stem = next(r["frame"] for r in index if r["bin"] == ident and r["frame"].split("_", 1)[1].startswith(sid))
            img = cv2.imread(str(FRAMES / f"{stem}_first.png"))
            for make, col in ((lambda p: bin_points(np.array(shape), np.array(p)), (0, 0, 255)),
                              (sam_dims(measured), (0, 255, 255)), (sam_dims(fit), (0, 255, 0))):
                from measure_assets import silhouette
                hull = silhouette(v.cam, make(pose))
                if hull is not None:
                    cv2.polylines(img, [hull], True, col, 2)
            cv2.putText(img, f"{ident} {sid[:6]} {kind}: red v1, yellow SAM@measured, green SAM fit", (6, 18), 0, 0.45, (255, 255, 255), 1)
            sheets.append(cv2.resize(img, (480, 360)))
    (OUT / "verify_report.json").write_text(json.dumps(report, indent=1) + "\n")
    grid = np.concatenate([np.concatenate(sheets[i:i + 3], 1) for i in range(0, len(sheets), 3)], 0)
    cv2.imwrite(str(OUT / "verify_wrist_overlays.jpg"), grid)
    print(OUT / "verify_wrist_overlays.jpg")


def cmd_review(_: argparse.Namespace) -> None:
    """Contact sheet: source view + mask and four orthographic-ish views of every SAM 3D candidate."""
    import trimesh
    rows = []
    for r in json.loads((OUT / "inputs" / "index.json").read_text()):
        glb = OUT / "candidates" / r["id"] / "sam3d_candidate.glb"
        src = cv2.imread(r["image"])
        m = cv2.imread(r["mask"], 0) > 0
        src[~m] = (0.35 * src[~m]).astype(np.uint8)
        tiles = [cv2.resize(src, (320, 240))]
        if glb.exists():
            mesh = trimesh.load(glb, force="scene").to_geometry()
            if mesh.visual.kind != "vertex":
                mesh.visual = mesh.visual.to_color()
            v = np.asarray(mesh.vertices)
            c = np.asarray(mesh.visual.vertex_colors[:, :3])[:, ::-1]
            v = v - v.mean(0)
            for el, az in ((60, 30), (25, 120), (25, 250), (-60, 30)):
                a, e = np.radians(az), np.radians(el)
                R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                E = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
                p = v[:, [0, 2, 1]] * [1, 1, 1] @ R.T @ E.T  # SAM 3D GLB is y-up
                s = 200 / (np.ptp(p[:, :2], 0).max() + 1e-9)
                xy = (p[:, :2] * s + [160, 120]).astype(int)
                order = np.argsort(p[:, 2])
                img = np.full((240, 320, 3), 40, np.uint8)
                ok = (xy[:, 0] >= 0) & (xy[:, 0] < 320) & (xy[:, 1] >= 0) & (xy[:, 1] < 240)
                for i in order[ok[order]]:
                    img[239 - xy[i, 1], xy[i, 0]] = c[i]
                tiles.append(img)
            cv2.putText(tiles[0], f"{r['id']} v={len(v)}", (4, 16), 0, 0.45, (0, 255, 255), 1)
        else:
            tiles += [np.zeros((240, 320, 3), np.uint8)] * 4
            cv2.putText(tiles[0], f"{r['id']} FAILED", (4, 16), 0, 0.45, (0, 0, 255), 1)
        rows.append(np.concatenate(tiles, 1))
    cv2.imwrite(str(OUT / "candidates_sheet.jpg"), np.concatenate(rows, 0))
    print(OUT / "candidates_sheet.jpg")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("masks")
    sub.add_parser("review")
    sub.add_parser("verify")
    c = sub.add_parser("compile")
    c.add_argument("--pick", nargs="+", required=True, help="bin=candidate_id, e.g. gray_bin=gray_bin__083559_right")
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--dims", choices=("fit", "measured"), default="fit",
                   help="fit: L/W/H from `verify`; measured: the box-frustum measurement in the catalog")
    c.add_argument("--max-hull-intrusion", type=float, default=0.003,
                   help="drop CoACD hulls filling more than this fraction of the inner cavity (corner wedges)")
    args = parser.parse_args()
    {"masks": cmd_masks, "review": cmd_review, "verify": cmd_verify, "compile": cmd_compile}[args.cmd](args)


if __name__ == "__main__":
    main()
