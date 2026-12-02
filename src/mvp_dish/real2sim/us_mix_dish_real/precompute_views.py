"""Per-episode first-frame camera models and robot occlusion masks for the three jam cameras.

Top camera: the fitted calibration (metadata/top_camera.json). Wrist cameras: i2rt crank_4310
mount (`{side}_camera` optical frame) at the recorded first-frame joint state, D405 native
640x480 intrinsics (f = 381 px, the value fitted for the identical top D405). Robot occlusion
masks are the projected, closed silhouette of every robot mesh in each view, so silhouette fits
can ignore pixels the robot hides.

    MUJOCO_GL=egl ~/lab42/.venv/bin/python precompute_views.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mujoco  # noqa: E402
from station_model import Camera, Station  # noqa: E402

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
VIEWS = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/views")
WRIST_F = 381.0
ROBOT_BODIES = ("base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right",
                "left_camera", "right_camera")


def robot_mask(station: Station, cam: Camera, own_camera: str | None = None) -> np.ndarray:
    """Rasterised robot mesh triangles; a wrist view leaves out its own camera assembly."""
    m, d = station.model, station.data
    bodies = tuple(b for b in ROBOT_BODIES if b != own_camera)
    mask = np.zeros((480, 640), np.uint8)
    for g in range(m.ngeom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not any(body.endswith(b) for b in bodies):
            continue
        mid = m.geom_dataid[g]
        va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        verts = m.mesh_vert[va:va + vn] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        uv, z = cam.project(verts)
        faces = m.mesh_face[fa:fa + fn]
        ok = (z[faces] > 0.01).all(1)
        tri = uv[faces[ok]]
        inview = ((tri[..., 0] > -2000) & (tri[..., 0] < 2640) & (tri[..., 1] > -2000) & (tri[..., 1] < 2480)).all(1)
        polys = np.round(tri[inview]).astype(np.int32)
        cv2.fillPoly(mask, list(polys), 1)
    return cv2.dilate(mask, np.ones((5, 5), np.uint8))


def main() -> None:
    manifest = json.loads((ASSETS / "metadata/source_manifest.json").read_text())
    top = Camera.from_dict(json.loads((ASSETS / "metadata/top_camera.json").read_text()))
    station = Station()
    VIEWS.mkdir(parents=True, exist_ok=True)
    out = {}
    for ep in manifest["episodes"]:
        sid = ep["episode_id"].removeprefix("episode_20261116_")
        st = ep["first_frame_state"]
        station.set_state(st["left"]["joint_pos"], st["right"]["joint_pos"], st["left"]["gripper_pos"], st["right"]["gripper_pos"])
        cams = {"top": top}
        for side in ("left", "right"):
            p, R = station.body_pose(f"{side}_camera")
            cams[side] = Camera(p, R, WRIST_F, WRIST_F, 320.0, 240.0)
        out[sid] = {k: c.as_dict() for k, c in cams.items()}
        for k, c in cams.items():
            m = robot_mask(station, c, None if k == "top" else f"{k}_camera")
            cv2.imwrite(str(VIEWS / f"{sid}_{k}_robot.png"), m * 255)
    (VIEWS / "cameras.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {len(out)} episodes to {VIEWS}")


if __name__ == "__main__":
    main()
