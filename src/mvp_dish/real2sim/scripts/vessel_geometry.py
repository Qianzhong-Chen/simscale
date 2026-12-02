"""Reusable video-vessel geometry and compound collision constructors."""
import math
from pxr import Gf,Sdf,UsdGeom,UsdPhysics,UsdShade

def profile(spec):
    height = spec["height"]
    if spec["kind"] in ("plate_deep", "plate_square"):
        return [(0, .18 * height), (.45, .20 * height), (.70, .35 * height),
                (.88, .72 * height), (1, height)]
    if spec["kind"] == "plate":
        return [(0, .30 * height), (.55, .30 * height), (.76, .43 * height),
                (.89, .78 * height), (1, height)]
    if spec["kind"] == "bowl":
        return [(0, .16 * height), (.30, .18 * height), (.58, .31 * height),
                (.82, .75 * height), (1, height)]
    return [(0, .12 * height), (.60, .12 * height), (.83, .18 * height),
            (.86, .9 * height), (1, height)]


def polar_scale(theta, kind):
    if kind != "plate_square":
        return 1.0
    return 1.0 / max(abs(math.cos(theta)), abs(math.sin(theta))) ** .7


def mesh(stage, path, rings, radius, *, textured=False, kind="plate"):
    segments = 96
    points, uvs = [], []
    for frac, z in rings:
        for index in range(segments):
            theta = index * 2 * math.pi / segments
            scale = polar_scale(theta, kind)
            x, y = radius * frac * scale * math.cos(theta), radius * frac * scale * math.sin(theta)
            points.append(Gf.Vec3f(x, y, z))
            # Video frames and PNGs are top-down, while USD texture V points up.
            uvs.append(Gf.Vec2f(.5 + .5 * frac * scale * math.cos(theta),
                                .5 - .5 * frac * scale * math.sin(theta)))
    counts, indices, face_uvs = [], [], []
    for row in range(len(rings) - 1):
        for col in range(segments):
            a, b = row * segments + col, row * segments + (col + 1) % segments
            c, d = a + segments, b + segments
            counts.append(4)
            indices.extend((a, b, d, c))
            face_uvs.extend((uvs[a], uvs[b], uvs[d], uvs[c]))
    prim = UsdGeom.Mesh.Define(stage, path)
    prim.CreatePointsAttr(points)
    prim.CreateFaceVertexCountsAttr(counts)
    prim.CreateFaceVertexIndicesAttr(indices)
    prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    prim.CreateDoubleSidedAttr(True)
    extent_radius = radius * (1.12 if kind == "plate_square" else 1.0)
    prim.CreateExtentAttr([Gf.Vec3f(-extent_radius, -extent_radius, min(z for _, z in rings)),
                           Gf.Vec3f(extent_radius, extent_radius, max(z for _, z in rings))])
    if textured:
        st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                   UsdGeom.Tokens.faceVarying)
        st.Set(face_uvs)
    return prim


def convex_wedge(stage, path, inner_top, outer_top, inner_bottom, outer_bottom,
                 angle0, angle1, physics_material, kind):
    """One closed, convex contact strip spanning a small angular sector."""
    def point(radial_z, theta):
        radial, z = radial_z
        scale = polar_scale(theta, kind)
        return Gf.Vec3f(radial * scale * math.cos(theta), radial * scale * math.sin(theta), z)

    points = [point(inner_top, angle0), point(inner_top, angle1),
              point(outer_top, angle1), point(outer_top, angle0),
              point(inner_bottom, angle0), point(inner_bottom, angle1),
              point(outer_bottom, angle1), point(outer_bottom, angle0)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([
        0, 1, 2, 3, 7, 6, 5, 4,
        4, 5, 1, 0, 3, 2, 6, 7,
        0, 3, 7, 4, 5, 6, 2, 1,
    ])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateExtentAttr([
        Gf.Vec3f(*(min(p[i] for p in points) for i in range(3))),
        Gf.Vec3f(*(max(p[i] for p in points) for i in range(3))),
    ])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(physics_material, materialPurpose="physics")


def add_initial_physics(stage, root, spec, material_record):
    """Author provisional dynamic physics; contact fidelity remains unvalidated."""
    record = spec["record"]
    physics = record["physics"]
    if physics["status"] == "missing_measurements":
        return 0
    material = UsdShade.Material.Define(stage, "/Asset/Looks/initial_physics")
    physics_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_api.CreateDensityAttr(float(material_record["density_kg_m3"]))
    physics_api.CreateStaticFrictionAttr(float(material_record["static_friction"]))
    physics_api.CreateDynamicFrictionAttr(float(material_record["dynamic_friction"]))
    physics_api.CreateRestitutionAttr(float(material_record["restitution"]))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(physics["mass"]["value"]))
    collision_root = UsdGeom.Xform.Define(stage, "/Asset/Collisions")
    collision_root.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    radius = spec["diameter"] / 2
    thickness = record["geometry"]["wall_thickness"]["value"]
    rings = profile(spec)
    sectors = 12
    count = 0
    for band, ((fraction0, z0), (fraction1, z1)) in enumerate(zip(rings, rings[1:])):
        r0, r1 = max(.001 * radius, fraction0 * radius), fraction1 * radius
        # A solid center/foot supports the vessel; outer bands are thin shells.
        bottom0 = 0 if band == 0 else max(0, z0 - thickness)
        bottom1 = 0 if band == 0 else max(0, z1 - thickness)
        for sector in range(sectors):
            a0, a1 = (2 * math.pi * sector / sectors,
                      2 * math.pi * (sector + 1) / sectors)
            convex_wedge(stage, f"/Asset/Collisions/interior_{band}_{sector}",
                         (r0, z0), (r1, z1), (r0, bottom0), (r1, bottom1),
                         a0, a1, material, spec["kind"])
            count += 1
    # The separate outside strips let side contacts reach the visual foot.
    outer = [(radius, spec["height"]), (.99 * radius, .70 * spec["height"]),
             ((.92 if spec["kind"] == "cup" else .88) * radius, 0)]
    for band, ((r0, z0), (r1, z1)) in enumerate(zip(outer, outer[1:])):
        for sector in range(sectors):
            a0, a1 = (2 * math.pi * sector / sectors,
                      2 * math.pi * (sector + 1) / sectors)
            convex_wedge(stage, f"/Asset/Collisions/exterior_{band}_{sector}",
                         (r0, z0), (r1, z1),
                         (max(0, r0 - thickness), z0),
                         (max(0, r1 - thickness), z1), a0, a1, material, spec["kind"])
            count += 1
    return count

