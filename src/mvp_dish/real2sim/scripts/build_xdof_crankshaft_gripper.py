"""Transfer the xdof-sim YAM finger visuals onto YAMLab's Isaac articulation.

The source hardware is named crankshaft, but yam.xml models its fingers with
mirrored slide joints. This preview retains the YAMLab slide-joint dynamics and
collision proxies; it does not claim to reproduce a physical crank linkage.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

ASSET_ROOT = Path('/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim')
SOURCE = Path('/home/david_chen/xdof-sim/xdof_sim/models/assets/i2rt_yam')
STOCK = Path(__file__).resolve().parents[4] / 'yamlab/robot/yam/arm/yam.usd'
OUT = ASSET_ROOT / 'robots/crankshaft'
DEST = OUT / 'yam_xdof_crankshaft_preview.usd'
NAMES = {12: 'link_6', 13: 'link_6', 14: 'left_finger',
         15: 'left_finger', 16: 'right_finger', 17: 'right_finger'}
COLLISION_PARENT = {'link_6': 'link_6', 'lf_rot': 'left_finger',
                    'lf_down': 'left_finger', 'rf_rot': 'right_finger',
                    'rf_down': 'right_finger'}


def pose(position, rotation):
    result = np.eye(4)
    result[:3, :3] = np.asarray(rotation).reshape(3, 3)
    result[:3, 3] = position
    return result


def usd_pose(stage, name):
    prim = stage.GetPrimAtPath('/yam_new_gripper/arm/' + name)
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.asarray(matrix.GetTranspose())


def make_material(stage):
    path = '/yam_new_gripper/xdof_crankshaft_material'
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/PBR')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.012, .012, .014))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.72)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return material


def add_source_collisions(stage, model, data, source_frame, stock_frame):
    for parent in ('link_6', 'left_finger', 'right_finger'):
        path = f'/yam_new_gripper/arm/{parent}/collisions'
        stage.RemovePrim(path)
        collision_root = UsdGeom.Xform.Define(stage, path)
        collision_root.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    records = []
    for geom_id in range(model.ngeom):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                     int(model.geom_bodyid[geom_id]))
        if body_name not in COLLISION_PARENT or model.geom_group[geom_id] != 3:
            continue
        parent = COLLISION_PARENT[body_name]
        kind = model.geom_type[geom_id]
        path = f'/yam_new_gripper/arm/{parent}/collisions/xdof_geom_{geom_id}'
        box_scale = None
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            shape = UsdGeom.Capsule.Define(stage, path)
            shape.CreateRadiusAttr(float(model.geom_size[geom_id, 0]))
            shape.CreateHeightAttr(float(2 * model.geom_size[geom_id, 1]))
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            shape = UsdGeom.Cube.Define(stage, path)
            shape.CreateSizeAttr(1.0)
            box_scale = Gf.Vec3f(*map(float, 2 * model.geom_size[geom_id]))
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            shape = UsdGeom.Sphere.Define(stage, path)
            shape.CreateRadiusAttr(float(model.geom_size[geom_id, 0]))
        else:
            raise RuntimeError(f'unsupported xdof collision type {kind} at geom {geom_id}')
        geom_frame = pose(data.geom_xpos[geom_id], data.geom_xmat[geom_id])
        local = np.linalg.inv(usd_pose(stage, parent)) @ stock_frame @ np.linalg.inv(source_frame) @ geom_frame
        quat = Rotation.from_matrix(local[:3, :3]).as_quat()
        shape.AddTranslateOp().Set(Gf.Vec3f(*map(float, local[:3, 3])))
        shape.AddOrientOp().Set(Gf.Quatf(float(quat[3]), Gf.Vec3f(*map(float, quat[:3]))))
        if box_scale is not None:
            shape.AddScaleOp().Set(box_scale)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        records.append({'source_geom_id': geom_id, 'source_body': body_name,
                        'parent': parent, 'type': str(kind)})
    return records


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(STOCK))
    # Remove the stock gripper visuals, while retaining its joint/camera structure.
    for name, visual in [('link_6', 'gripper'), ('left_finger', 'tip_left'),
                         ('right_finger', 'tip_right')]:
        stage.RemovePrim(f'/yam_new_gripper/arm/{name}/visuals/{visual}')
    model = mujoco.MjModel.from_xml_path(str(SOURCE / 'yam.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    source_link6 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'link_6')
    source_frame = pose(data.xpos[source_link6], data.xmat[source_link6])
    stock_frame = usd_pose(stage, 'link_6')
    if not np.allclose(source_frame, stock_frame, atol=1e-4):
        raise RuntimeError('xdof-sim and YAMLab link-6 rest frames differ; transfer needs recalibration')
    for finger in ('left_finger', 'right_finger'):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, finger)
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_SLIDE:
            raise RuntimeError(f'{finger} is no longer a slide joint in the source')
    material = make_material(stage)
    records = []
    for index, parent in NAMES.items():
        mesh_name = f'model2__{index}'
        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
        geom_ids = [i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                    and model.geom_dataid[i] == mesh_id and model.geom_group[i] == 2]
        if len(geom_ids) != 1:
            raise RuntimeError(f'{mesh_name}: expected one visual geom, got {geom_ids}')
        geom_id = geom_ids[0]
        source_mesh = SOURCE / 'assets' / f'{mesh_name}.stl'
        # MuJoCo recenters and reorients STL vertices when compiling a mesh.
        # Use those compiled local vertices with geom_xpos/xmat; applying that
        # pose to the raw STL coordinates would double-count its offset.
        vertices = np.asarray(model.mesh_vert[model.mesh_vertadr[mesh_id]:
                                              model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]])
        faces = np.asarray(model.mesh_face[model.mesh_faceadr[mesh_id]:
                                           model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id]])
        geom_frame = pose(data.geom_xpos[geom_id], data.geom_xmat[geom_id])
        # Source and stock link-6 frames agree. Map the source visual into each
        # stock body frame, so it follows the existing prismatic articulation.
        local = np.linalg.inv(usd_pose(stage, parent)) @ stock_frame @ np.linalg.inv(source_frame) @ geom_frame
        points = vertices @ local[:3, :3].T + local[:3, 3]
        path = f'/yam_new_gripper/arm/{parent}/visuals/{mesh_name}'
        prim = UsdGeom.Mesh.Define(stage, path)
        prim.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in points])
        prim.CreateFaceVertexCountsAttr([3] * len(faces))
        prim.CreateFaceVertexIndicesAttr(np.asarray(faces, dtype=np.int32).reshape(-1).tolist())
        prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        prim.CreateDoubleSidedAttr(True)
        prim.CreateExtentAttr([Gf.Vec3f(*map(float, bound)) for bound in (points.min(axis=0), points.max(axis=0))])
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)
        records.append({'mesh': mesh_name, 'source': str(source_mesh), 'parent': parent})
    collisions = add_source_collisions(stage, model, data, source_frame, stock_frame)
    root = stage.GetDefaultPrim()
    root.CreateAttribute('real2sim:gripperSource', Sdf.ValueTypeNames.String).Set(str(SOURCE / 'yam.xml'))
    root.CreateAttribute('real2sim:kinematics', Sdf.ValueTypeNames.String).Set('mirrored slide joints; no crank linkage')
    stage.Export(str(DEST))
    copied = Usd.Stage.Open(str(DEST))
    for finger in ('left_finger', 'right_finger'):
        joint = copied.GetPrimAtPath('/yam_new_gripper/joints/' + finger)
        if not joint.IsA(UsdPhysics.PrismaticJoint):
            raise RuntimeError(f'{finger} was not preserved as a slide joint')
    registry = {'variant': 'crankshaft', 'source_xml': str(SOURCE / 'yam.xml'),
                'source_meshes': records, 'source_collision_primitives': collisions,
                'usd': str(DEST.relative_to(ASSET_ROOT)),
                'kinematics': 'slide-joint approximation; no crank linkage modeled',
                'collisions': 'xdof-sim capsule/box/sphere primitives transferred; contact behavior not validated',
                'visual_color': 'matte black on all six transferred gripper meshes',
                'physical_gripper_validation': False}
    (OUT / 'registry.json').write_text(json.dumps(registry, indent=2) + '\n')
    print(DEST)


if __name__ == '__main__':
    build()
