"""Reusable hollow receptacle geometry constructors."""
from math import cos,pi,sin
from pathlib import Path
import numpy as np
import trimesh
from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,UsdShade
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'archive/assets/legacy_reset_bins'

def mat(stage, name, color, roughness=.32, opacity=1.0):
    path = f"/Asset/Materials/{name}"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/PBR")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def add(stage, name, mesh, material=None, collision=False, hidden=False):
    mesh = mesh.copy()
    name = name.replace("-", "minus_")
    path = f"/Asset/{'Collision' if hidden else 'Geometry'}/{name}"
    prim = UsdGeom.Mesh.Define(stage, path)
    prim.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in mesh.vertices])
    prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    prim.CreateFaceVertexIndicesAttr(np.asarray(mesh.faces, np.int32).ravel().tolist())
    prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    prim.CreateDoubleSidedAttr(True)
    prim.CreateExtentAttr([Gf.Vec3f(*map(float, p)) for p in mesh.bounds])
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr().Set("none")
    if hidden:
        prim.MakeInvisible()
    return prim


def box(extents, center):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


def round_loop(width, depth, radius, resolution=10):
    points = []
    for cx, cy, start in ((width/2-radius, -depth/2+radius, -pi/2),
                          (width/2-radius, depth/2-radius, 0),
                          (-width/2+radius, depth/2-radius, pi/2),
                          (-width/2+radius, -depth/2+radius, pi)):
        for angle in np.linspace(start, start+pi/2, resolution, endpoint=False):
            points.append((cx+radius*cos(angle), cy+radius*sin(angle)))
    return np.asarray(points)


def ring_strip(inner, outer, z_inner, z_outer):
    n = len(inner)
    vertices = np.vstack((np.column_stack((inner, np.full(n,z_inner))),
                          np.column_stack((outer, np.full(n,z_outer)))))
    faces = []
    for i in range(n):
        j = (i+1)%n
        faces.extend(((i,j,n+j),(i,n+j,n+i)))
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def rounded_shell(width, depth, height, radius, taper, wall=.005, floor=.005):
    lower = round_loop(width-2*taper, depth-2*taper, max(.012,radius-taper))
    upper = round_loop(width, depth, radius)
    lower_in = round_loop(width-2*taper-2*wall, depth-2*taper-2*wall,
                          max(.008,radius-taper-wall))
    upper_in = round_loop(width-2*wall, depth-2*wall, radius-wall)
    outer_wall = ring_strip(lower,upper,0,height)
    inner_wall = ring_strip(upper_in,lower_in,height,floor)
    top = ring_strip(upper,upper_in,height,height)
    inner_floor = trimesh.Trimesh(
        vertices=np.vstack(([[0,0,floor]],np.column_stack((lower_in,np.full(len(lower_in),floor))))),
        faces=[(0,i+1,(i+1)%len(lower_in)+1) for i in range(len(lower_in))],process=False)
    bottom = trimesh.Trimesh(
        vertices=np.vstack(([[0,0,0]],np.column_stack((lower,np.zeros(len(lower)))))),
        faces=[(0,(i+1)%len(lower)+1,i+1) for i in range(len(lower))],process=False)
    shell = trimesh.util.concatenate((outer_wall,inner_wall,top,inner_floor,bottom))
    # These patches share positions but concatenate with duplicate vertices.
    # Weld them so the static collision surface is a single closed shell.
    shell.merge_vertices(digits_vertex=7)
    if not shell.is_watertight or not shell.is_winding_consistent:
        raise ValueError("rounded bin collision shell must be closed and consistently wound")
    return shell


def rounded_lip(width, depth, height, radius, width_extra=.008, thickness=.006):
    outer = round_loop(width+2*width_extra,depth+2*width_extra,radius+width_extra)
    inner = round_loop(width-.010,depth-.010,radius-.005)
    top = ring_strip(outer,inner,height+thickness,height+thickness)
    outside = ring_strip(outer,outer,height,height+thickness)
    inside = ring_strip(inner,inner,height+thickness,height)
    return trimesh.util.concatenate((top,outside,inside))


def rounded_floor(width, depth, radius, z):
    """A visual insert for the tinted base of a translucent molded bin."""
    loop = round_loop(width, depth, radius)
    vertices = np.vstack(([[0, 0, z]], np.column_stack((loop, np.full(len(loop), z)))))
    faces = [(0, i + 1, (i + 1) % len(loop) + 1) for i in range(len(loop))]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def stage_for(name):
    OUT.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(OUT/(name+".usd")))
    UsdGeom.SetStageMetersPerUnit(stage,1.0)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(stage,"/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage,"/Asset/Geometry")
    UsdGeom.Xform.Define(stage,"/Asset/Collision")
    UsdGeom.Xform.Define(stage,"/Asset/Materials")
    root.GetPrim().CreateAttribute("real2sim:measurement_status",Sdf.ValueTypeNames.String).Set(
        "video-informed visual estimate; physical dimensions unmeasured")
    return stage

