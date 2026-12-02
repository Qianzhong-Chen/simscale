"""MuJoCo view of the jam station: i2rt yam_station_crank_4310_d405 kinematics plus a pinhole top camera.

Frames: world = left arm base (the real recordings' `world_frame: left_arm`), right base at y=-0.61.
Cameras use the OpenCV optical convention (+X right, +Y down, +Z forward).

The recorded D405 frames are 640x480 images squeezed from the sensor's 848x480 stream, so the
intrinsics are anisotropic: K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] with fx ~= fy * 640/848.
Rendering therefore happens at a square-pixel width (fx_render = fy) and is resized to 640 wide.

Run with the lab42 venv (mujoco + cv2):  MUJOCO_GL=egl ~/lab42/.venv/bin/python ...
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

STATION_XML = Path.home() / "lab42/submodules/i2rt/i2rt/robot_models/station/yam_station_crank_4310_d405/yam_station_crank_4310_d405.xml"
GRIPPER_STROKE_M = 0.039574  # crank_4310 tip slide range; real gripper_pos 1.0 = open
WIDTH, HEIGHT = 640, 480


@dataclass
class Camera:
    """Pinhole camera in the left-base world frame; R_wc maps optical-frame vectors to world."""
    position: np.ndarray
    R_wc: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def project(self, points_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (n,2) and depth (n,) of world points."""
        p_c = (np.asarray(points_w, float) - self.position) @ self.R_wc
        uv = p_c[:, :2] / p_c[:, 2:3]
        uv = uv * [self.fx, self.fy] + [self.cx, self.cy]
        return uv, p_c[:, 2]

    def ray(self, uv: np.ndarray) -> np.ndarray:
        """World-frame unit ray directions through pixels (n,2)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        d_c = np.column_stack(((uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, np.ones(len(uv))))
        d_w = d_c @ self.R_wc.T
        return d_w / np.linalg.norm(d_w, axis=1, keepdims=True)

    def pixel_to_plane(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Intersect pixel rays with the horizontal plane at height z (world)."""
        d = self.ray(uv)
        s = (z - self.position[2]) / d[:, 2]
        return self.position + d * s[:, None]

    def as_dict(self) -> dict:
        x, y, z, w = Rotation.from_matrix(self.R_wc).as_quat()
        return {"position": self.position.tolist(), "quaternion_wxyz": [w, x, y, z],
                "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "width": WIDTH, "height": HEIGHT, "frame": "left_arm base; optical +Z forward, +Y down"}

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        w, x, y, z = d["quaternion_wxyz"]
        return cls(np.asarray(d["position"], float), Rotation.from_quat([x, y, z, w]).as_matrix(),
                   d["fx"], d["fy"], d["cx"], d["cy"])


def nominal_top_camera() -> Camera:
    """i2rt / lab42 D405-desk top camera, with D405 848->640 squeezed intrinsics."""
    w, x, y, z = 0.18301274, -0.68301276, 0.68301262, -0.18301272
    fy = 434.0
    return Camera(np.array([-0.166, -0.305, 0.954]), Rotation.from_quat([x, y, z, w]).as_matrix(),
                  fx=fy * 640 / 848, fy=fy, cx=320.0, cy=240.0)


class Station:
    def __init__(self) -> None:
        import mujoco
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(STATION_XML))
        self.model.vis.global_.offwidth = 1280
        self.model.vis.global_.offheight = 960
        self.data = mujoco.MjData(self.model)
        self.renderer = None

    def set_state(self, left_joints, right_joints, left_grip: float = 1.0, right_grip: float = 1.0) -> None:
        for side, joints, grip in (("left", left_joints, left_grip), ("right", right_joints, right_grip)):
            for i, q in enumerate(joints[:6]):
                self.data.joint(f"{side}_joint{i + 1}").qpos[0] = q
            for j in (7, 8):
                self.data.joint(f"{side}_joint{j}").qpos[0] = float(np.clip(grip, 0, 1)) * GRIPPER_STROKE_M
        self.mujoco.mj_forward(self.model, self.data)

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.data.body(name)
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def site_pos(self, name: str) -> np.ndarray:
        return self.data.site(name).xpos.copy()

    def render(self, cam: Camera, segmentation: bool = False) -> np.ndarray:
        """Render at square pixels (fx_r = fy) and resize to the squeezed 640x480 recording."""
        width_r = int(round(WIDTH * cam.fy / cam.fx))
        if self.renderer is None or self.renderer.width != width_r:
            self.renderer = self.mujoco.Renderer(self.model, height=HEIGHT, width=width_r)
        mj_cam = self.mujoco.MjvCamera()
        mj_cam.type = self.mujoco.mjtCamera.mjCAMERA_FREE
        # Build a free camera from position + orientation through a temporary fixed-camera trick:
        # mujoco free cameras use lookat/azimuth/elevation/distance; compute them from the optical axis.
        fwd = cam.R_wc[:, 2]
        dist = 1.0
        mj_cam.lookat[:] = cam.position + fwd * dist
        mj_cam.distance = dist
        mj_cam.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0]))
        mj_cam.elevation = np.degrees(np.arcsin(np.clip(fwd[2], -1, 1)))
        self.model.vis.global_.fovy = float(np.degrees(2 * np.arctan(HEIGHT / 2 / cam.fy)))
        self.renderer.update_scene(self.data, camera=mj_cam)
        if segmentation:
            self.renderer.enable_segmentation_rendering()
            img = self.renderer.render()[..., 0]
            self.renderer.disable_segmentation_rendering()
            img = cv2.resize(img.astype(np.int32), (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
            return img
        img = self.renderer.render()
        return cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
