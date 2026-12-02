"""The AlphaNIST observation built from instrument state (no simulator): the same tensors as
alphanist/multi_env.MultiAssetDishEnv.get_observations, computed from object/bin poses, cached surface points and
FK body poses. Used by the collection expert; tests compare it with get_observations on a stub env.

point_cloud (N, 864, 3): [object 256 | bin 256 | 11 links x 32] in the link_6 frame.
proprio (N, 30): link_6 pose (env-frame position, world quaternion), link_6 twist (COM linear, angular; world),
the active arm's 8 joints, previous action (tanh'd, 7), progress (1 - t/T, dwell fill).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_POLICY = HERE.parents[2] / "policy"
if str(_POLICY) not in sys.path:
    sys.path.insert(0, str(_POLICY))
from alphanist.outcome import quaternion_apply, quaternion_inverse_apply  # noqa: E402


def build_observation(*, object_pose, object_points, bin_pose, bin_points, body_poses, robot_points, eef_pose, eef_twist,
                      joint_pos, last_action, progress):
    """All torch, batch N. object_pose/bin_pose/eef_pose (N,7) [pos, wxyz]; object_points/bin_points (N,P,3) local;
    body_poses (N,B,7); robot_points (B,S,3) local; eef_twist (N,6); joint_pos (N,8); last_action (N,7); progress (N,2)."""
    dish = quaternion_apply(object_pose[:, None, 3:7], object_points) + object_pose[:, None, :3]
    bins = quaternion_apply(bin_pose[:, None, 3:7], bin_points) + bin_pose[:, None, :3]
    robot = quaternion_apply(body_poses[:, :, None, 3:], robot_points[None]) + body_poses[:, :, None, :3]
    cloud = torch.cat((dish, bins, robot.flatten(1, 2)), 1)
    cloud = quaternion_inverse_apply(eef_pose[:, None, 3:], cloud - eef_pose[:, None, :3])
    proprio = torch.cat((eef_pose, eef_twist, joint_pos, last_action, progress), -1)
    return {"point_cloud": cloud, "proprio": proprio}


def progress_features(ticks, max_episode_length: int, window: int):
    """(1 - t/T, min(t, window)/window): env.episode_length_buf and DishOutcome.count after t steps since reset."""
    t = torch.as_tensor(ticks, dtype=torch.float32)
    return torch.stack((1 - t / max_episode_length, t.clamp(max=window) / window), -1)


def link6_twist(fk, q8, qd8, joint_names, com_b, eps: float = 1e-6) -> np.ndarray:
    """link_6 centre-of-mass linear velocity and angular velocity (base = world orientation) from joint velocities."""
    q8, qd8 = np.asarray(q8, np.float64), np.asarray(qd8, np.float64)
    T0 = fk.body_frames(q8, joint_names)["link_6"]
    T1 = fk.body_frames(q8 + eps * qd8, joint_names)["link_6"]
    R0, R1 = T0[..., :3, :3], T1[..., :3, :3]
    dR = R1 @ np.swapaxes(R0, -1, -2)
    omega = np.stack((dR[..., 2, 1] - dR[..., 1, 2], dR[..., 0, 2] - dR[..., 2, 0], dR[..., 1, 0] - dR[..., 0, 1]), -1) / (2 * eps)
    com0 = T0[..., :3, 3] + (R0 @ np.asarray(com_b, np.float64))
    com1 = T1[..., :3, 3] + (R1 @ np.asarray(com_b, np.float64))
    return np.concatenate(((com1 - com0) / eps, omega), -1)
