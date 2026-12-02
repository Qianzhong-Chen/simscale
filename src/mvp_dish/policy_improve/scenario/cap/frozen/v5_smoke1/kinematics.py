"""NumPy kinematics for the YAM arm of the matched-eval station (pim-scenario CaP expert).

Forward kinematics is the AlphaNIST `collection.py` ArmKinematics recipe (USD revolute chain, each joint about its
local X axis), with the chain constants extracted once from the matched-eval robot USD
(`PROBE_ROBOT_USD` = yam_xdof_crankshaft_serrated_collision_v2.usd) so the expert needs no pxr at run time.
`chain_from_usd()` re-extracts them for a check.

Frames: everything is in the arm BASE frame (the articulation root; world-aligned at the station, so
base = env - arm_base_pos). link_6 pose = fk(q). Gripper geometry in link_6 (from the USD collision prims, closed):
  * jaw (closing) axis  = link_6 +x (pads at x = +-0.0479 open, +-0.0004 closed)
  * approach axis       = link_6 +z (fingertip nubs at z = 0.1445 + 1.5 mm)
  * the pads sit 4.4 cm off the wrist axis, at link_6 y = -0.044 (crankshaft fingers)
  PAD = pad centre (between the nub rows, z 0.1205-0.1445), TIP = fingertip.
"""
from __future__ import annotations

import numpy as np

# joint i: (pos0, rot0_wxyz, pos1, rot1_wxyz); child frame = parent @ T(pos0,rot0) @ RotX(q) @ inv(T(pos1,rot1))
CHAIN = [
    ([0.0, 0.0, 0.06310000270605087], [0.5000000596046448, 0.5000000596046448, -0.5000000596046448, 0.5000000596046448],
     [0.0, 0.0, 0.0], [0.70710688829422, 0.0, -0.70710688829422, 0.0]),
    ([2.500000482541509e-05, -0.020000005140900612, 0.04090002924203873], [0.70710688829422, 0.70710688829422, 0.0, 0.0],
     [0.0, 0.0, 0.0], [0.70710688829422, 0.0, -0.70710688829422, 0.0]),
    ([0.2639999985694885, 0.0, 0.0], [0.0, 0.70710688829422, 0.0, -0.70710688829422],
     [0.0, 0.0, 0.0], [0.70710688829422, 0.0, -0.70710688829422, 0.0]),
    ([-0.24500000476837158, -0.06000000238418579, 7.450580596923828e-09], [0.70710688829422, 0.0, -0.70710688829422, 0.0],
     [0.0, 0.0, 0.0], [0.70710688829422, 0.0, -0.70710688829422, 0.0]),
    ([-0.07400000095367432, -0.03950004279613495, 2.5033950805664062e-05], [0.70710688829422, 0.0, 0.0, 0.70710688829422],
     [0.0, 0.0, 0.0], [0.70710688829422, 0.0, -0.70710688829422, 0.0]),
    ([7.450580596923828e-09, 0.035300008952617645, 0.03949999809265137],
     [0.5000001192092896, -0.5000001192092896, -0.5000001192092896, 0.5000001192092896],
     [0.0, 0.0, 0.0], [0.7071069478988647, 0.0, -0.7071069478988647, 0.0]),
]
ROBOT_USD = "/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/serrated/yam_xdof_crankshaft_serrated_collision_v2.usd"
PAD = np.array([0.0, -0.044, 0.1325])     # pad centre in link_6
TIP = np.array([0.0, -0.044, 0.146])      # fingertip (nub surface) in link_6
TCP = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., .1347], [0., 0., 0., 1.]])  # real-data EEF frame
JAW_OPEN_GAP = 0.0958                     # pad-to-pad gap fully open (m)
# Joint limits of the USD (rad); the runner's per-env limits (info["joint_limits"]) are used when given.
LIMITS = np.radians([[-150.0, 175.0], [0.0, 210.0], [0.0, 210.0], [-90.0, 90.0], [-90.0, 90.0], [-120.0, 120.0]])


def quat_to_mat(q_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64) / np.linalg.norm(q_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif i == 1:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def _pose(p, q_wxyz) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q_wxyz)
    m[:3, 3] = p
    return m


_PARENT = [_pose(p0, r0) for p0, r0, _, _ in CHAIN]
_CHILD = [np.linalg.inv(_pose(p1, r1)) for _, _, p1, r1 in CHAIN]


def fk(q) -> np.ndarray:
    """link_6 pose (..., 4, 4) in the arm base frame for joints q (..., >=6)."""
    q = np.asarray(q, dtype=np.float64)[..., :6]
    pose = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    for parent, child, angle in zip(_PARENT, _CHILD, np.moveaxis(q, -1, 0)):
        rot = np.broadcast_to(np.eye(4), angle.shape + (4, 4)).copy()
        c, s = np.cos(angle), np.sin(angle)
        rot[..., 1, 1] = c
        rot[..., 2, 2] = c
        rot[..., 2, 1] = s
        rot[..., 1, 2] = -s
        pose = pose @ parent @ rot @ child
    return pose


def point(q, local=PAD) -> np.ndarray:
    T = fk(q)
    return T[..., :3, :3] @ np.asarray(local) + T[..., :3, 3]


def rot_to_vec(R) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle)."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if np.pi - ang < 1e-4:  # near pi: axis from the symmetric part
        A = (R + np.eye(3)) / 2
        axis = A[:, int(np.argmax(np.diag(A)))]
        return axis / np.linalg.norm(axis) * ang
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2 * np.sin(ang)) * ang


def vec_to_rot(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ang = np.linalg.norm(v)
    if ang < 1e-12:
        return np.eye(3)
    k = v / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def gripper_frame(approach, jaw) -> np.ndarray:
    """Rotation of link_6 (columns x=jaw, y=z cross x, z=approach) from an approach direction and a jaw direction
    (the jaw is orthogonalised against the approach)."""
    a = np.asarray(approach, float)
    a = a / np.linalg.norm(a)
    j = np.asarray(jaw, float)
    j = j - a * (j @ a)
    j = j / np.linalg.norm(j)
    return np.stack([j, np.cross(a, j), a], 1)


def fk_joints(q):
    """Single q (6,): link_6 pose (4,4) plus each joint's axis (6,3) and origin (6,3) in the base frame."""
    q = np.asarray(q, dtype=np.float64)[:6]
    pose = np.eye(4)
    axes, origins = np.zeros((6, 3)), np.zeros((6, 3))
    for i, (parent, child, angle) in enumerate(zip(_PARENT, _CHILD, q)):
        frame = pose @ parent          # joint frame; rotation about its local X
        axes[i] = frame[:3, 0]
        origins[i] = frame[:3, 3]
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])
        pose = frame @ rot @ child
    return pose, axes, origins


def jacobian(q, local=PAD) -> np.ndarray:
    """6x6 analytic Jacobian: rows 0-2 d(point)/dq, rows 3-5 angular velocity (base frame) per joint."""
    T, axes, origins = fk_joints(q)
    p = T[:3, :3] @ local + T[:3, 3]
    return np.concatenate([np.cross(axes, p - origins).T, axes.T], 0)


def ik(target_p, target_R, q0, *, local=PAD, limits=LIMITS, free_axis=None, rot_weight=0.25, iters=150,
       damping=0.02, tol_p=5e-4, tol_r=5e-3, step_max=0.25):
    """Damped-least-squares IK for the point `local` of link_6 (default: pad centre).

    target_R: desired link_6 rotation (3x3, base frame). free_axis: a base-frame unit vector about which rotation
    is left free (e.g. the approach axis for a round object), else None (full 6-DoF).
    Returns (q, pos_err_m, rot_err_rad).
    """
    q = np.array(q0, dtype=np.float64)[:6].copy()
    lo, hi = np.asarray(limits)[:, 0] + 1e-3, np.asarray(limits)[:, 1] - 1e-3
    q = np.clip(q, lo, hi)
    W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight]).astype(float)
    P = np.eye(3)
    if free_axis is not None:
        f = np.asarray(free_axis, float)
        f = f / np.linalg.norm(f)
        P = np.eye(3) - np.outer(f, f)
    ep, er = np.inf, np.inf
    for _ in range(iters):
        T, axes, origins = fk_joints(q)
        p = T[:3, :3] @ local + T[:3, 3]
        e_p = np.asarray(target_p) - p
        e_r = P @ rot_to_vec(np.asarray(target_R) @ T[:3, :3].T)
        ep, er = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
        if ep < tol_p and er < tol_r:
            break
        J = np.concatenate([np.cross(axes, p - origins).T, axes.T], 0)
        J[3:] = P @ J[3:]
        e = np.concatenate([e_p, e_r])
        Jw = W @ J
        ew = W @ e
        dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping ** 2 * np.eye(6), ew)
        # active set: lock joints sitting on a limit that the step would push further, re-solve with the rest
        blocked = ((q <= lo + 1e-6) & (dq < 0)) | ((q >= hi - 1e-6) & (dq > 0))
        if blocked.any():
            Jw[:, blocked] = 0.0
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping ** 2 * np.eye(6), ew)
            dq[blocked] = 0.0
        n = np.abs(dq).max()
        if n > step_max:
            dq *= step_max / n
        q = np.clip(q + dq, lo, hi)
    return q, ep, er


def chain_from_usd(usd_path: str = ROBOT_USD):
    """Re-extract CHAIN from the robot USD (needs pxr); for checking the constants above."""
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(usd_path))
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    out = []
    for i in range(1, 7):
        j = UsdPhysics.Joint(joints[f"joint{i}"])
        r0, r1 = j.GetLocalRot0Attr().Get(), j.GetLocalRot1Attr().Get()
        out.append((list(j.GetLocalPos0Attr().Get()), [r0.GetReal(), *r0.GetImaginary()],
                    list(j.GetLocalPos1Attr().Get()), [r1.GetReal(), *r1.GetImaginary()]))
    return out


def fk_joints_batch(Q):
    """Batched fk_joints: Q (m,6) -> link_6 poses (m,4,4), joint axes (m,6,3), joint origins (m,6,3)."""
    Q = np.asarray(Q, dtype=np.float64)[:, :6]
    m = len(Q)
    pose = np.broadcast_to(np.eye(4), (m, 4, 4)).copy()
    axes, origins = np.zeros((m, 6, 3)), np.zeros((m, 6, 3))
    for i, (parent, child) in enumerate(zip(_PARENT, _CHILD)):
        frame = pose @ parent
        axes[:, i] = frame[:, :3, 0]
        origins[:, i] = frame[:, :3, 3]
        c, s = np.cos(Q[:, i]), np.sin(Q[:, i])
        rot = np.broadcast_to(np.eye(4), (m, 4, 4)).copy()
        rot[:, 1, 1] = c
        rot[:, 2, 2] = c
        rot[:, 2, 1] = s
        rot[:, 1, 2] = -s
        pose = frame @ rot @ child
    return pose, axes, origins


def _rotvec_batch(R):
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.sin(ang)
    out = np.where((s > 1e-6)[:, None], v / (2 * np.where(s > 1e-6, s, 1.0))[:, None] * ang[:, None], 0.5 * v)
    near_pi = np.pi - ang < 1e-3
    for k in np.flatnonzero(near_pi):
        out[k] = rot_to_vec(R[k])
    return out


def ik_batch(target_p, target_R, seeds, *, local=PAD, limits=LIMITS, free_axis=None, rot_weight=0.25, iters=80,
             damping=0.02, step_max=0.25, tol_p=1e-3, tol_r=1e-2):
    """Vectorised DLS IK from many seeds at once. Returns (Q (m,6), pos_err (m,), rot_err (m,))."""
    Q = np.array(seeds, dtype=np.float64)[:, :6].copy()
    lo, hi = np.asarray(limits)[:, 0] + 1e-3, np.asarray(limits)[:, 1] - 1e-3
    Q = np.clip(Q, lo, hi)
    m = len(Q)
    P = np.eye(3)
    if free_axis is not None:
        f = np.asarray(free_axis, float)
        f = f / np.linalg.norm(f)
        P = np.eye(3) - np.outer(f, f)
    w = np.array([1, 1, 1, rot_weight, rot_weight, rot_weight])
    tp, tR = np.asarray(target_p, float), np.asarray(target_R, float)
    ep = er = None
    for _ in range(iters):
        T, axes, origins = fk_joints_batch(Q)
        p = np.einsum("mij,j->mi", T[:, :3, :3], local) + T[:, :3, 3]
        e_p = tp - p
        e_r = _rotvec_batch(tR[None] @ np.transpose(T[:, :3, :3], (0, 2, 1))) @ P.T
        ep, er = np.linalg.norm(e_p, axis=1), np.linalg.norm(e_r, axis=1)
        active = (ep > tol_p) | (er > tol_r)
        if not active.any():
            break
        Jp = np.cross(axes, (p[:, None, :] - origins)).transpose(0, 2, 1)       # (m,3,6)
        Jr = (P @ axes.transpose(0, 2, 1))                                      # (m,3,6)
        J = np.concatenate([Jp, Jr], 1) * w[None, :, None]
        e = np.concatenate([e_p, e_r], 1) * w[None]
        A = J @ J.transpose(0, 2, 1) + damping ** 2 * np.eye(6)[None]
        dq = np.einsum("mji,mj->mi", J, np.linalg.solve(A, e[..., None])[..., 0])
        blocked = ((Q <= lo + 1e-6) & (dq < 0)) | ((Q >= hi - 1e-6) & (dq > 0))
        if blocked.any():
            Jb = J * (~blocked)[:, None, :]
            A = Jb @ Jb.transpose(0, 2, 1) + damping ** 2 * np.eye(6)[None]
            dq = np.einsum("mji,mj->mi", Jb, np.linalg.solve(A, e[..., None])[..., 0]) * (~blocked)
        n = np.abs(dq).max(1, keepdims=True)
        dq = np.where(n > step_max, dq * step_max / np.maximum(n, 1e-12), dq)
        Q = np.where(active[:, None], np.clip(Q + dq, lo, hi), Q)
    return Q, ep, er


SEED_BANK = np.random.default_rng(2024).uniform(LIMITS[:, 0] * 0.95, LIMITS[:, 1] * 0.95, size=(48, 6))


def ik_global(target_p, target_R, seed=None, *, limits=LIMITS, free_axis=None, local=PAD, tol_p=2e-3, tol_r=2.5e-2,
              n_seeds=48):
    """Many-seed IK. Returns the feasible solution closest to `seed` (or None)."""
    seeds = SEED_BANK[:n_seeds]
    if seed is not None:
        seeds = np.concatenate([np.asarray(seed, float)[None, :6], seeds])
    Q, ep, er = ik_batch(target_p, target_R, seeds, limits=limits, free_axis=free_axis, local=local)
    ok = (ep < tol_p) & (er < tol_r)
    if not ok.any():
        return None
    Q = Q[ok]
    if seed is None:
        return Q[0]
    return Q[np.argmin(np.abs(Q - np.asarray(seed, float)[:6]).max(1))]
