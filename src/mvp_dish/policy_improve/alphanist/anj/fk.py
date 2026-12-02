"""Whole-arm forward kinematics of a YAM articulation USD (every body, not only link_6), NumPy only at run time.

The chain is read once from the USD's physics joints (needs pxr) and can be saved as JSON so the collection
expert runs without pxr. Recipe (as alphanist/collection.ArmKinematics and cap/kinematics.py, extended to
prismatic and fixed joints): child = parent @ T(localPos0, localRot0) @ M(q) @ inv(T(localPos1, localRot1)),
M = rotation about local X (revolute), translation along local X (prismatic), identity (fixed).
Frames are relative to the articulation root body (`arm`), which the scene places at ROBOT.arm_position(side)
with identity rotation (info["arm_base_pos"] in the recorder).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def quat_to_mat(q_wxyz) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    m = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return m.reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m) -> np.ndarray:
    """Rotation matrices (...,3,3) -> unit quaternions wxyz (...,4) with w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    flat = m.reshape(-1, 3, 3)
    out = np.zeros((len(flat), 4))
    for i, r in enumerate(flat):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        else:
            k = int(np.argmax(np.diag(r)))
            if k == 0:
                s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
                q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
            elif k == 1:
                s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
                q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
            else:
                s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
                q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
        q = np.asarray(q)
        q = q / np.linalg.norm(q)
        out[i] = q if q[0] >= 0 else -q
    return out.reshape(m.shape[:-2] + (4,))


def quat_mul(a, b) -> np.ndarray:
    a, b = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64))
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _pose(p, q_wxyz) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q_wxyz)
    m[:3, 3] = p
    return m


class RobotFK:
    def __init__(self, spec: dict):
        self.spec = spec
        self.root = spec["root"]
        self.bodies = list(spec["bodies"])
        self.joints = spec["joints"]
        by_child = {j["child"]: j for j in self.joints if j["parent"] is not None}
        order, done = [], {self.root}
        while len(done) < len(self.bodies):
            progressed = False
            for body in self.bodies:
                joint = by_child.get(body)
                if body in done or joint is None or joint["parent"] not in done:
                    continue
                order.append(joint)
                done.add(body)
                progressed = True
            if not progressed:
                raise ValueError(f"bodies not connected to {self.root}: {sorted(set(self.bodies) - done)}")
        self.order = order
        self._parent = {j["name"]: _pose(j["pos0"], j["rot0"]) for j in order}
        self._child = {j["name"]: np.linalg.inv(_pose(j["pos1"], j["rot1"])) for j in order}

    @classmethod
    def from_usd(cls, path) -> "RobotFK":
        from pxr import Usd, UsdPhysics
        path = Path(path)
        stage = Usd.Stage.Open(str(path))
        bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        names = {str(p.GetPath()): p.GetName() for p in bodies}
        joints, root = [], None
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            b0, b1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            parent = names.get(str(b0[0])) if b0 else None
            child = names.get(str(b1[0])) if b1 else None
            if parent is None:
                root = child  # fixed joint of the root body to the world/articulation
                continue
            kind = ("revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else
                    "prismatic" if prim.IsA(UsdPhysics.PrismaticJoint) else
                    "fixed" if prim.IsA(UsdPhysics.FixedJoint) else None)
            if kind is None:
                raise ValueError(f"unsupported joint {prim.GetPath()}")
            if kind != "fixed" and prim.GetAttribute("physics:axis").Get() != "X":
                raise ValueError(f"{prim.GetName()} must act along its local X axis")
            r0, r1 = joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()
            limits = None
            if kind != "fixed":
                lo, hi = prim.GetAttribute("physics:lowerLimit").Get(), prim.GetAttribute("physics:upperLimit").Get()
                scale = np.pi / 180 if kind == "revolute" else 1.0
                limits = [float(lo) * scale, float(hi) * scale]
            joints.append({"name": prim.GetName(), "type": kind, "parent": parent, "child": child,
                           "pos0": list(map(float, joint.GetLocalPos0Attr().Get())),
                           "rot0": [float(r0.GetReal()), *map(float, r0.GetImaginary())],
                           "pos1": list(map(float, joint.GetLocalPos1Attr().Get())),
                           "rot1": [float(r1.GetReal()), *map(float, r1.GetImaginary())], "limits": limits})
        if root is None:
            raise ValueError("no articulation root body found")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return cls({"format": "anj_robot_fk_v1", "usd_name": path.name, "usd_sha256": digest, "root": root,
                    "bodies": [names[k] for k in names], "joints": joints})

    @classmethod
    def from_json(cls, path) -> "RobotFK":
        return cls(json.loads(Path(path).read_text()))

    def save(self, path) -> None:
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(self.spec, indent=1) + "\n")

    def body_frames(self, joint_pos, joint_names) -> dict:
        """joint_pos (..., J) in joint_names order -> {body: (..., 4, 4)} in the root-body frame."""
        q = np.asarray(joint_pos, dtype=np.float64)
        lead = q.shape[:-1]
        index = {name: i for i, name in enumerate(joint_names)}
        frames = {self.root: np.broadcast_to(np.eye(4), lead + (4, 4)).copy()}
        for joint in self.order:
            motion = np.broadcast_to(np.eye(4), lead + (4, 4)).copy()
            if joint["type"] != "fixed":
                value = q[..., index[joint["name"]]]
                if joint["type"] == "revolute":
                    c, s = np.cos(value), np.sin(value)
                    motion[..., 1, 1] = c
                    motion[..., 2, 2] = c
                    motion[..., 2, 1] = s
                    motion[..., 1, 2] = -s
                else:
                    motion[..., 0, 3] = value
            frames[joint["child"]] = frames[joint["parent"]] @ self._parent[joint["name"]] @ motion @ self._child[joint["name"]]
        return frames

    def body_quaternions(self, joint_pos, joint_names) -> dict:
        """{body: (..., 4) wxyz} with PhysX's sign: the product chain q_parent * rot0 * q(theta) * conj(rot1), each
        revolute angle wrapped to (-pi, pi] before halving. Matches the simulator's link_6 quaternion sign on 1.17M
        recorded ticks (tests); the sign matters because the policy's proprio contains the raw link_6 quaternion."""
        q = np.asarray(joint_pos, dtype=np.float64)
        lead = q.shape[:-1]
        index = {name: i for i, name in enumerate(joint_names)}
        out = {self.root: np.broadcast_to(np.array([1.0, 0, 0, 0]), lead + (4,)).copy()}
        for joint in self.order:
            current = quat_mul(out[joint["parent"]], np.asarray(joint["rot0"], np.float64))
            if joint["type"] == "revolute":
                theta = q[..., index[joint["name"]]]
                theta = np.arctan2(np.sin(theta), np.cos(theta))
                zero = np.zeros_like(theta)
                current = quat_mul(current, np.stack([np.cos(theta / 2), np.sin(theta / 2), zero, zero], -1))
            out[joint["child"]] = quat_mul(current, np.asarray(joint["rot1"], np.float64) * np.array([1, -1, -1, -1]))
        return out

    def body_poses(self, joint_pos, joint_names, bodies, base_pos=None) -> np.ndarray:
        """(..., B, 7) [x, y, z, qw, qx, qy, qz] of `bodies` (PhysX quaternion sign); base_pos (..., 3) shifts into
        the env/world frame (arm bases are world-aligned)."""
        frames = self.body_frames(joint_pos, joint_names)
        quats = self.body_quaternions(joint_pos, joint_names)
        pos = np.stack([frames[b][..., :3, 3] for b in bodies], -2)
        if base_pos is not None:
            pos = pos + np.asarray(base_pos, dtype=np.float64)[..., None, :]
        rot = np.stack([quats[b] for b in bodies], -2)
        return np.concatenate([pos, rot / np.linalg.norm(rot, axis=-1, keepdims=True)], -1)

    def joint_limits(self, joint_names) -> np.ndarray:
        by_name = {j["name"]: j["limits"] for j in self.joints if j["limits"] is not None}
        return np.asarray([by_name[n] for n in joint_names], dtype=np.float64)


def link_surface_points(usd_path, bodies, per_link: int = 48, seed: int = 0) -> dict:
    """Mesh vertices of each body (in the body frame), subsampled by farthest-point sampling, for clearance checks.

    Not the policy's observation points (those are sampled in Isaac and cached by env.py); a geometric proxy only."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.XformCache()
    paths = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() in bodies}
    out = {}
    rng = np.random.default_rng(seed)
    for body in bodies:
        prim = paths.get(body)
        if prim is None:
            continue
        verts = []
        for mesh in Usd.PrimRange(prim):
            if not mesh.IsA(UsdGeom.Mesh) or mesh == prim:
                continue
            points = mesh.GetAttribute("points").Get()
            if points is None or not len(points):
                continue
            rel = np.asarray(cache.ComputeRelativeTransform(mesh, prim)[0], dtype=np.float64)  # row-vector
            p = np.asarray(points, dtype=np.float64)
            verts.append(p @ rel[:3, :3] + rel[3, :3])
        if not verts:
            continue
        v = np.unique(np.concatenate(verts).round(5), axis=0)
        chosen = [int(rng.integers(len(v)))]
        dist = np.linalg.norm(v - v[chosen[0]], axis=1)
        for _ in range(min(per_link, len(v)) - 1):
            k = int(np.argmax(dist))
            chosen.append(k)
            dist = np.minimum(dist, np.linalg.norm(v - v[k], axis=1))
        out[body] = v[chosen]
    return out
