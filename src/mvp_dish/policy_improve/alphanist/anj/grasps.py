"""Demo-style rim-pinch proposals for plates, bowls and cups (DEMO_PATTERN rules 5 and 7), NumPy only.

Every type is pinched at the rim nearest the placing arm, approached at 48-53 deg below horizontal pointing forward
(left-arm picks point 8-25 deg right of straight ahead, right-arm picks -4..+28 deg). link_6 frame
(cap/kinematics.py): x = jaw (closing) axis, z = approach axis, pad centre at (0, -0.044, 0.1325).
The approach a = (cos p cos az, cos p sin az, -sin p) and the jaw j = (sin p cos az, sin p sin az, cos p) span the
vertical plane through the object centre, so the jaw crosses the rim wall: one finger above/inside, one
below/outside.
  * plate: pad centre on the flared rim, 8-14 mm in from the lip; the plate is pinched while it lies flat. The
    gripper is pre-shaped (partly open) so the lower finger clears the table.
  * bowl:  pad centre in the wall, 10-16 mm below the rim top.
  * cup/tumbler: pad centre in the wall 8-14 mm below the rim top, so ONE FINGER IS INSIDE the cup and the wall is
    between the fingers (finger_inside() checks the closed pads); never a body wrap.
Lift (rule 5): plates 18-20 cm, bowls 14-16 cm, cups 13-15 cm. Carry over the bin keeps the lowest point of the
hanging object >= bin rim + clearance. Release (rule 7): lowered into the bin (object bottom ~2 cm above the floor),
then the gripper opens fully, then the arm returns to its start.
"""
from __future__ import annotations

import math

import numpy as np

PAD = np.array([0.0, -0.044, 0.1325])   # pad centre in link_6 (cap/kinematics.py)
JAW_OPEN_GAP = 0.0958                   # pad-to-pad gap fully open (m)
PITCH_DEG = (48.0, 53.0)
AZIMUTH_DEG = {0: (-25.0, -8.0), 1: (-4.0, 28.0)}  # left arm, right arm (+ = toward +y, the robot's left)
LIFT_M = {"plate": (0.18, 0.20), "bowl": (0.14, 0.16), "cup": (0.13, 0.15)}
DEPTH_M = {"plate": (0.0, 0.0), "bowl": (0.010, 0.016), "cup": (0.008, 0.014)}
PLATE_INSET_M = (0.008, 0.014)
# "side" mode: the rim point 90 deg around from the approach heading, jaw horizontal and radial, so both pads lie
# flat against the wall (pads span +-12 mm along the approach, i.e. +-9 mm vertically at 50 deg pitch).
SIDE_DEPTH_M = {"plate": (0.004, 0.007), "bowl": (0.012, 0.018), "cup": (0.012, 0.018)}
MODES = ("radial", "side", "side_up", "side_down")
# side_up: rim point at azimuth - 90 deg, so link_6 +y (along which the wide finger bodies extend from the pads at
# y = -0.035) points up and out of the cup; side_down mirrors it (finger bodies run down into the cup); side: random.
HOLD_STATE_REAL = {"plate": 0.05, "bowl": 0.065, "cup": 0.07}  # DEMO_PATTERN rule 5 (p50)


def approach_frame(pitch: float, azimuth: float) -> np.ndarray:
    """link_6 rotation (columns x = jaw, y = z cross x, z = approach) in the arm base / env frame; "radial" mode:
    the jaw lies in the vertical plane of the approach, +jaw pointing forward-up."""
    a = np.array([math.cos(pitch) * math.cos(azimuth), math.cos(pitch) * math.sin(azimuth), -math.sin(pitch)])
    j = np.array([math.sin(pitch) * math.cos(azimuth), math.sin(pitch) * math.sin(azimuth), math.cos(pitch)])
    return np.stack([j, np.cross(a, j), a], 1)


def side_frame(pitch: float, azimuth: float, theta: float) -> np.ndarray:
    """"side" mode: approach at `pitch` below horizontal along `azimuth`; the grasp point sits at rim angle theta =
    azimuth +- 90 deg, and the jaw is the horizontal inward radial direction (perpendicular to the approach)."""
    a = np.array([math.cos(pitch) * math.cos(azimuth), math.cos(pitch) * math.sin(azimuth), -math.sin(pitch)])
    j = -np.array([math.cos(theta), math.sin(theta), 0.0])
    return np.stack([j, np.cross(a, j), a], 1)


def plate_side_point(outer_profile, rim_radius: float, height: float, wall: float, depth: float) -> tuple[float, float]:
    """Plate flange cut horizontally `depth` below the lip: radius in the middle of the flange at that height."""
    z = height - depth
    if not outer_profile:
        return rim_radius - wall, z
    r_out = outer_radius_at(outer_profile, z, rim_radius)
    (r0, z0), (r1, z1) = outer_profile[-2], outer_profile[-1]
    slope = math.atan2(z1 - z0, max(1e-6, r1 - r0))
    across = wall / max(0.2, math.sin(slope))  # horizontal thickness of the sloped flange
    return r_out - 0.5 * across, z


def profile_z(outer_profile, radius: float) -> float | None:
    """Height of the outer surface at a radius (linear in the [r, z] profile), None without a profile."""
    if not outer_profile:
        return None
    rs = [p[0] for p in outer_profile]
    zs = [p[1] for p in outer_profile]
    if radius >= rs[-1]:
        return float(zs[-1])
    return float(np.interp(radius, rs, zs))


def outer_radius_at(outer_profile, z: float, rim_radius: float) -> float:
    if not outer_profile:
        return rim_radius
    zs = [p[1] for p in outer_profile]
    rs = [p[0] for p in outer_profile]
    order = np.argsort(zs)
    return float(np.interp(z, np.asarray(zs)[order], np.asarray(rs)[order]))


def propose(kind: str, centre, table_z: float, rim_radius: float, height: float, wall: float, arm: int,
            rng: np.random.Generator, outer_profile=None, count: int = 1, mode: str = "radial") -> list[dict]:
    """Rim-pinch proposals for an upright object whose bottom centre is at `centre` (env frame)."""
    if mode not in MODES:
        raise ValueError(f"grasp mode must be one of {MODES}")
    out = []
    centre = np.asarray(centre, dtype=np.float64)
    for _ in range(count):
        pitch = math.radians(rng.uniform(*PITCH_DEG))
        azimuth = math.radians(rng.uniform(*AZIMUTH_DEG[arm]))
        if mode.startswith("side"):
            sign = {"side_up": -1.0, "side_down": 1.0}.get(mode) or rng.choice([-1.0, 1.0])
            theta = azimuth + sign * math.pi / 2
            rotation = side_frame(pitch, azimuth, theta)
            outward = np.array([math.cos(theta), math.sin(theta), 0.0])
            depth = rng.uniform(*SIDE_DEPTH_M[kind])
            if kind == "plate":
                radius, z = plate_side_point(outer_profile, rim_radius, height, wall, depth)
            else:
                z = height - depth
                radius = outer_radius_at(outer_profile, z, rim_radius) - 0.5 * wall
            pad = centre + radius * outward
            pad[2] = table_z + z
            lift = rng.uniform(*LIFT_M[kind])
            out.append({"kind": kind, "arm": arm, "mode": mode, "pad": pad, "rotation": rotation,
                        "pitch_deg": math.degrees(pitch), "azimuth_deg": math.degrees(azimuth),
                        "theta_deg": math.degrees(theta), "approach": rotation[:, 2], "jaw": rotation[:, 0],
                        "pre_grasp": pad - 0.08 * rotation[:, 2], "open_fraction": 1.0, "lift": lift,
                        "lifted_pad": pad + np.array([0, 0, lift]), "grasp_radius": radius, "grasp_height": z})
            continue
        rotation = approach_frame(pitch, azimuth)
        toward_robot = -np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
        if kind == "plate":
            radius = rim_radius - rng.uniform(*PLATE_INSET_M)
            surface = profile_z(outer_profile, radius)
            z = (surface if surface is not None else height - 0.008) + 0.5 * wall
        else:
            depth = rng.uniform(*DEPTH_M[kind])
            z = height - depth
            radius = outer_radius_at(outer_profile, z, rim_radius) - 0.5 * wall
        pad = centre + radius * toward_robot
        pad[2] = table_z + z
        # Pre-shape: lower finger (pad - jaw * gap/2) stays 3 mm above the table while approaching.
        room = (pad[2] - table_z - 0.003) / max(1e-6, math.cos(pitch))
        open_fraction = float(np.clip(2 * room / JAW_OPEN_GAP, 0.25, 1.0)) if kind == "plate" else 1.0
        lift = rng.uniform(*LIFT_M[kind])
        out.append({"kind": kind, "arm": arm, "mode": mode, "pad": pad, "rotation": rotation, "pitch_deg": math.degrees(pitch),
                    "azimuth_deg": math.degrees(azimuth), "approach": rotation[:, 2], "jaw": rotation[:, 0],
                    "pre_grasp": pad - 0.08 * rotation[:, 2], "open_fraction": open_fraction, "lift": lift,
                    "lifted_pad": pad + np.array([0, 0, lift]), "grasp_radius": radius, "grasp_height": z})
    return out


def finger_points(pad, rotation, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Pad centres of the two fingers (+jaw side, -jaw side) for a pad-to-pad gap."""
    jaw = np.asarray(rotation)[:, 0]
    return np.asarray(pad) + jaw * gap / 2, np.asarray(pad) - jaw * gap / 2


def finger_inside(proposal: dict, centre, table_z: float, rim_radius: float, height: float, wall: float,
                  outer_profile=None) -> dict:
    """Cup/bowl rule: at the closing gap (wall cut obliquely by the jaw) the +jaw pad is inside the inner wall and
    below the rim top, the -jaw pad outside the outer wall. Returns the measured radii/heights and `ok`."""
    pitch = math.radians(proposal["pitch_deg"])
    if proposal.get("mode", "radial").startswith("side"):
        gap = wall + 0.004  # pads flat against the wall
    else:
        gap = wall / max(1e-6, math.sin(pitch)) + 0.004  # oblique cut through a vertical wall, plus pad clearance
    inner, outer = finger_points(proposal["pad"], proposal["rotation"], gap)
    centre = np.asarray(centre, dtype=np.float64)
    r_in, r_out = (float(np.linalg.norm(p[:2] - centre[:2])) for p in (inner, outer))
    z_in, z_out = inner[2] - table_z, outer[2] - table_z
    wall_out = outer_radius_at(outer_profile, z_in, rim_radius)
    ok = (r_in < wall_out - wall) and (z_in < height) and (r_out > outer_radius_at(outer_profile, z_out, rim_radius))
    return {"ok": bool(ok), "inner_radius": r_in, "outer_radius": r_out, "inner_z": z_in, "outer_z": z_out,
            "inner_wall_radius": wall_out - wall, "gap": gap}


def carry_pad_height(kind: str, pick_pad_z: float, lift: float, bin_top_z: float, rim_radius: float, height: float,
                     clearance: float = 0.03) -> float:
    """Pad height while carrying over the bin: the demo lift, raised if the hanging object would hit the rim.

    A plate pinched at its rim hangs nearly vertical (lowest point ~2R below the pad); a bowl or cup hangs upright
    (lowest point ~height below the pad)."""
    hang = 2 * rim_radius if kind == "plate" else height
    return max(pick_pad_z + lift, bin_top_z + clearance + hang)


def release_pad_height(kind: str, bin_floor_z: float, rim_radius: float, height: float, above_floor: float = 0.02) -> float:
    hang = 2 * rim_radius if kind == "plate" else height
    return bin_floor_z + above_floor + hang


def ik_solve(target, rotation, arm_base, q0, limits=None) -> tuple[bool, np.ndarray, float, float]:
    """Damped least-squares IK (cap/kinematics.ik) of the link_6 pad point at `target` (env frame) with link_6
    rotation `rotation`; ok within 5 mm / 0.05 rad. cap/kinematics FK equals the simulator to 1e-6 (tests)."""
    import sys
    from pathlib import Path
    cap = Path(__file__).resolve().parents[2] / "scenario" / "cap"
    if str(cap) not in sys.path:
        sys.path.insert(0, str(cap))
    import kinematics as K
    q, ep, er = K.ik(np.asarray(target) - np.asarray(arm_base), rotation, q0, local=PAD,
                     **({} if limits is None else {"limits": limits}))
    return bool(ep < 0.005 and er < 0.05), q, ep, er


def ik_check(proposal: dict, arm_base, q0, limits=None) -> tuple[bool, np.ndarray, float, float]:
    """IK for the grasp pose of a proposal (see ik_solve)."""
    return ik_solve(proposal["pad"], proposal["rotation"], arm_base, q0, limits)


def ik_plan(proposal: dict, arm_base, q0, limits=None) -> bool:
    """Joint solutions for the pre-grasp (from the start pose) and the grasp (from the pre-grasp); stored in the
    proposal as q_pre / q_grasp. The preparation moves in joint space to these, then refines with task-space IK."""
    ok, q_pre, _, _ = ik_solve(proposal["pre_grasp"], proposal["rotation"], arm_base, q0, limits)
    if not ok:
        return False
    ok, q_grasp, _, _ = ik_solve(proposal["pad"], proposal["rotation"], arm_base, q_pre, limits)
    if not ok or np.abs(q_grasp - q_pre).max() > 0.8:  # the 8 cm approach must not flip the wrist
        return False
    proposal["q_pre"], proposal["q_grasp"] = q_pre, q_grasp
    return True


# Finger pad faces (collision_v2 serrated pads, measured in tests): x = +-(0.0469 + (-q_finger - 0.0475)) in link_6,
# face centre y = -0.035, z = 0.128 (the pad spans y -0.051..-0.019, z 0.108..0.147).
PAD_FACE_Y, PAD_FACE_Z, PAD_FACE_X_OPEN = -0.035, 0.128, 0.0469


def pad_faces_link6(left_finger_q: float, right_finger_q: float) -> np.ndarray:
    """(2, 3) pad face centres (left finger +x, right finger -x) in link_6 for the finger joint positions (m)."""
    xl = PAD_FACE_X_OPEN - 0.0475 - left_finger_q
    xr = PAD_FACE_X_OPEN - 0.0475 - right_finger_q
    return np.array([[xl, PAD_FACE_Y, PAD_FACE_Z], [-xr, PAD_FACE_Y, PAD_FACE_Z]])
