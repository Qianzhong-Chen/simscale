"""Exact mesh footprint extrema, cached per asset and transformed on the GPU."""
from __future__ import annotations
import numpy as np
import torch
import hashlib
import os
from pathlib import Path
from contextlib import contextmanager
from .outcome import quaternion_apply


def mesh_vertices(stage, root_path):
    """Collect all visual/collision vertices in the rigid body's local frame.

    USD uses row-vector transforms. ComputeRelativeTransform handles nested
    translations/rotations/scales; the rigid body's scale must also be retained
    because simulator poses contain translation and rotation only.
    """
    from pxr import Gf, Usd, UsdGeom
    root = stage.GetPrimAtPath(root_path)
    if not root:
        raise ValueError(f'missing mesh root: {root_path}')
    cache = UsdGeom.XformCache()
    scale = np.asarray(Gf.Transform(cache.GetLocalToWorldTransform(root)).GetScale())
    vertices = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if points is None or len(points) == 0:
            continue
        transform = cache.ComputeRelativeTransform(prim, root)[0]
        vertices.extend(np.asarray(transform.Transform(Gf.Vec3d(point))) * scale for point in points)
    if not vertices:
        raise ValueError(f'no mesh vertices under {root_path}')
    return np.asarray(vertices, dtype=np.float32)


def extreme_vertices(vertices):
    """A convex hull preserves every directional minimum/maximum exactly.

    This reduces work without random surface subsampling. Degenerate meshes
    retain all distinct vertices, preserving their footprint as well.
    """
    from scipy.spatial import ConvexHull, QhullError
    vertices = np.asarray(vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('expected finite, nonempty mesh vertices with shape (N,3)')
    vertices = np.unique(vertices, axis=0)
    if len(vertices) >= 4:
        try:
            vertices = vertices[ConvexHull(vertices).vertices]
        except QhullError:
            pass
    return vertices


class MeshFootprints:
    def __init__(self, vertices, device='cpu', batch_size=1024):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError('geometry_batch_size must be a positive integer')
        if not len(vertices):
            raise ValueError('at least one asset mesh is required')
        clouds = [torch.as_tensor(extreme_vertices(v), device=device) for v in vertices]
        self.vertex_counts = tuple(len(v) for v in clouds)
        self.vertices = torch.stack([torch.cat((v, v[:1].expand(max(self.vertex_counts)-len(v), -1)))
                                     for v in clouds])
        self.batch_size = batch_size

    @classmethod
    def from_stage(cls, stage, root_paths, **kwargs):
        return cls([mesh_vertices(stage, path) for path in root_paths], **kwargs)

    def world_bounds(self, state, asset_indices):
        """Transform cached hull vertices in bounded batches, returning (N,3) extrema."""
        low, high = torch.empty_like(state[:, :3]), torch.empty_like(state[:, :3])
        for start in range(0, len(state), self.batch_size):
            stop = min(start+self.batch_size, len(state))
            points = self.vertices[asset_indices[start:stop]]
            pose = state[start:stop]
            world = quaternion_apply(pose[:, None, 3:7], points) + pose[:, None, :3]
            low[start:stop], high[start:stop] = world.amin(1), world.amax(1)
        return low, high


def _usd_geometry(asset,num_points,device):
    """Reuse IsaacLab's mesh triangulation/FPS for a catalog USD, once per asset."""
    from pxr import Gf, Usd, UsdGeom
    import trimesh
    from trimesh.sample import sample_surface
    from isaaclab_tasks.manager_based.manipulation.dexsuite.mdp.utils import _triangulate_faces, farthest_point_sampling
    stage = Usd.Stage.Open(asset['usd'])
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    scale = torch.tensor(np.asarray(Gf.Transform(cache.GetLocalToWorldTransform(root)).GetScale()),device=device,dtype=torch.float32)
    samples = []
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=np.float32)
        faces = _triangulate_faces(prim)
        if not len(faces):
            continue
        mesh = trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
        if not np.isfinite(mesh.area_faces).all() or mesh.area<=0:
            continue
        points,_ = sample_surface(mesh,num_points*2,face_weight=mesh.area_faces)
        points = torch.tensor(points,device=device,dtype=torch.float32)
        points = points[farthest_point_sampling(points,num_points)]
        matrix = torch.tensor(np.asarray(cache.ComputeRelativeTransform(prim,root)[0]),device=device,dtype=torch.float32)
        samples.append((torch.cat((points,torch.ones(num_points,1,device=device)),-1)@matrix)[:,:3]*scale)
    if not samples:
        raise ValueError(f'no mesh surface in {asset["usd"]}')
    points = torch.cat(samples)
    points = points[farthest_point_sampling(points,num_points)] if len(points)>num_points else points
    return mesh_vertices(stage,root.GetPath()),points


@contextmanager
def geometry_random_seed(seed,device):
    """Sampling geometry must not depend on, or advance, the rollout RNG."""
    numpy_state = np.random.get_state()
    device_id = torch.device(device).index
    devices = [device_id if device_id is not None else torch.cuda.current_device()] if str(device).startswith('cuda') else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed);np.random.seed(seed)
            yield
    finally:
        np.random.set_state(numpy_state)


def usd_geometry(asset,num_points,device,cache_dir=None):
    """Keep surface point ordering identical in training and every evaluation."""
    digest = hashlib.sha256(Path(asset['usd']).read_bytes()).hexdigest()
    key = hashlib.sha256(f'surface_fps_v1:{asset["id"]}:{digest}:{num_points}'.encode()).hexdigest()
    path = Path(cache_dir)/f'{key}.pt' if cache_dir else None
    if path and path.exists():
        saved = torch.load(path,map_location='cpu',weights_only=True)
        return saved['vertices'].numpy(),saved['points'].to(device)
    with geometry_random_seed(int(key[:8],16),device):
        vertices,points = _usd_geometry(asset,num_points,device)
    if path:
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_suffix(f'.{os.getpid()}.tmp')
        torch.save(dict(vertices=torch.as_tensor(vertices),points=points.cpu()),temporary)
        temporary.replace(path)
    return vertices,points
