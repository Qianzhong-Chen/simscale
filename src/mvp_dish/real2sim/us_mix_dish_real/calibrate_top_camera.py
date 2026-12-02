"""Fit the jam-station top camera (pose + focal) to the robot seen in real top-camera frames.

The station recorded no calibration (`calibration_valid: false`). The arm kinematics are known
(i2rt yam_station_crank_4310_d405) and the joint states are recorded, so each frame's black gripper
and claw meshes give a silhouette to align. Starting from the nominal i2rt D405 pose, a
9-parameter fit (rotation vector, position, focal, principal point) minimises a
two-way truncated chamfer distance between the projected gripper/claw points and the frame's dark
pixel mask. Results and overlays go to OUTPUT; the accepted camera is written to ASSETS.

The jam recordings have square pixels (plates appear ~0.85 as tall as wide, the cos of the view
tilt), so fx = fy is fitted together with the principal point; the squeezed 848->640 model of the
older desk does not hold here. Only frames whose arm joints move < MAX_SPEED rad/s are used, so
camera/joint timestamp skew cannot bias the fit.

    MUJOCO_GL=egl ~/lab42/.venv/bin/python calibrate_top_camera.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_inventory import read_arm  # noqa: E402
from station_model import Camera, Station, nominal_top_camera  # noqa: E402

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUTPUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/calibration")
MANIFEST = ASSETS / "metadata/source_manifest.json"
FIT_BODIES = ("gripper", "tip_left", "tip_right")
TRUNC_PX = 25.0
MAX_SPEED = 0.08  # rad/s, max |joint velocity| of either arm at a fitting frame


def read_frame(video: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {video}")
    return frame


def dark_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 2] < 80) & (hsv[..., 1] < 110)
    mask[365:] = False  # front rail and electronics below the table edge
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def body_points(station: Station, bodies: tuple[str, ...], stride: int = 3) -> np.ndarray:
    m, d = station.model, station.data
    pts = []
    for g in range(m.ngeom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not any(body.endswith(b) for b in bodies):
            continue
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        pts.append(m.mesh_vert[a:a + n][::stride] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(pts)


def build_samples(manifest: dict, frames: list[tuple[str, int]], station: Station) -> list[dict]:
    by_id = {e["episode_id"]: e for e in manifest["episodes"]}
    arms_cache: dict[str, dict] = {}
    kept_poses: dict[str, list] = {}
    samples = []
    for episode_id, index in frames:
        ep = by_id[episode_id]
        folder = Path(ep["path"])
        stamps = np.load(folder / "top_camera-timestamp.npy")
        t = float(stamps[index])
        if episode_id not in arms_cache:
            arms_cache[episode_id] = {s: read_arm(folder / f"{s}.mcap", s) for s in ("left", "right")}
        arms = arms_cache[episode_id]
        state = {}
        speed = 0.0
        for side in ("left", "right"):
            a = arms[side]
            j = int(np.argmin(np.abs(a["joint_t"] - t)))
            lo, hi = max(j - 5, 0), min(j + 5, len(a["joint_t"]) - 1)
            speed = max(speed, float(np.abs((a["joint"][hi] - a["joint"][lo]) / (a["joint_t"][hi] - a["joint_t"][lo])).max()))
            g = int(np.argmin(np.abs(a["grip_t"] - t)))
            state[side] = (a["joint"][j], float(a["grip"][g]))
        if speed > MAX_SPEED:
            continue
        pose = np.concatenate([state["left"][0], state["right"][0]])
        if index > 0 and any(np.abs(pose - q).max() < 0.03 for q in kept_poses.get(episode_id, [])):
            continue  # an already-kept, near-identical static pose (e.g. the start pose) adds no constraint
        kept_poses.setdefault(episode_id, []).append(pose)
        station.set_state(state["left"][0], state["right"][0], state["left"][1], state["right"][1])
        bgr = read_frame(ep["cameras"]["top"]["video"], index)
        mask = dark_mask(bgr)
        samples.append({
            "episode_id": episode_id, "frame": index, "bgr": bgr, "mask": mask,
            "dt": cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 5),
            "points": body_points(station, FIT_BODIES),
            "state": {s: [list(map(float, state[s][0])), state[s][1]] for s in state}, "speed": speed,
        })
    return samples


def camera_from_params(p: np.ndarray, base: Camera) -> Camera:
    R = Rotation.from_rotvec(p[:3]).as_matrix() @ base.R_wc
    f = base.fy * np.exp(p[6])
    return Camera(base.position + p[3:6], R, fx=f, fy=f, cx=base.cx + 40 * np.tanh(p[7]), cy=base.cy + 40 * np.tanh(p[8]))


def sample_loss(cam: Camera, s: dict) -> float:
    uv, z = cam.project(s["points"])
    inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 639) & (uv[:, 1] >= 0) & (uv[:, 1] < 479)
    if inside.mean() < 0.5:
        return 2 * TRUNC_PX
    px = uv[inside].astype(int)
    forward = np.minimum(s["dt"][px[:, 1], px[:, 0]], TRUNC_PX).mean()
    model = np.zeros(s["mask"].shape, np.uint8)
    model[px[:, 1], px[:, 0]] = 1
    model = cv2.morphologyEx(cv2.dilate(model, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    roi = cv2.dilate(model, np.ones((31, 31), np.uint8)).astype(bool) & s["mask"].astype(bool)
    if roi.sum() == 0:
        return forward + TRUNC_PX
    dt_model = cv2.distanceTransform((1 - model).astype(np.uint8), cv2.DIST_L2, 5)
    backward = np.minimum(dt_model[roi], TRUNC_PX).mean()
    return float(forward + backward)


def total_loss(p: np.ndarray, base: Camera, samples: list[dict]) -> float:
    cam = camera_from_params(p, base)
    return float(np.mean([sample_loss(cam, s) for s in samples]))


def overlay(cam: Camera, s: dict, station: Station) -> np.ndarray:
    (lj, lg), (rj, rg) = s["state"]["left"], s["state"]["right"]
    station.set_state(lj, rj, lg, rg)
    out = s["bgr"].copy()
    out[s["mask"].astype(bool)] = (out[s["mask"].astype(bool)] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
    uv, z = cam.project(body_points(station, ("link4", "link5", "gripper", "tip_left", "tip_right", "camera"), 4))
    for u, v in uv[z > 0].astype(int):
        if 0 <= u < 640 and 0 <= v < 480:
            out[v, u] = (0, 0, 255)
    for x in np.arange(0.0, 0.81, 0.1):
        for y in np.arange(-0.9, 0.31, 0.1):
            (u, v), = cam.project(np.array([[x, y, 0.0]]))[0].astype(int)
            cv2.circle(out, (int(u), int(v)), 2, (0, 255, 0), -1)
    return out


def default_frames(manifest: dict) -> list[tuple[str, int]]:
    frames = []
    for ep in manifest["episodes"]:
        if ep["group"] != "solo":
            continue
        n = ep["cameras"]["top"]["frames"]
        frames += [(ep["episode_id"], i) for i in range(0, n - 5, 10)]
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--write", action="store_true", help="Write the fitted camera to the asset metadata")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    station = Station()
    samples = build_samples(manifest, default_frames(manifest), station)
    print(f"{len(samples)} low-speed frames kept")
    base = nominal_top_camera()
    base = Camera(base.position, base.R_wc, fx=base.fy * 0.9, fy=base.fy * 0.9, cx=320.0, cy=240.0)  # square-pixel start
    p0 = np.zeros(9)
    loss0 = total_loss(p0, base, samples)
    print(f"{len(samples)} frames; nominal loss {loss0:.2f}px")
    best = None
    for scale in (1.0, 0.5):
        start = p0 if best is None else best.x
        res = minimize(total_loss, start, args=(base, samples), method="Powell",
                       options={"maxiter": args.max_iter, "xtol": 1e-4 * scale, "ftol": 1e-4})
        best = res if best is None or res.fun < best.fun else best
        print(f"pass scale={scale}: loss {res.fun:.2f}px")
    cam = camera_from_params(best.x, base)
    per_frame = [{"episode_id": s["episode_id"], "frame": s["frame"], "nominal": sample_loss(base, s), "fitted": sample_loss(cam, s)}
                 for s in samples]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {"nominal": base.as_dict(), "fitted": cam.as_dict(), "params": best.x.tolist(),
              "loss_nominal_px": loss0, "loss_fitted_px": float(best.fun), "per_frame": per_frame,
              "method": __doc__.strip().splitlines()[0]}
    (OUTPUT / "top_camera_fit.json").write_text(json.dumps(result, indent=1))
    for i, s in enumerate(samples[::max(1, len(samples) // 8)][:8]):
        cv2.imwrite(str(OUTPUT / f"overlay_{i:02d}.jpg"), np.concatenate([overlay(base, s, station), overlay(cam, s, station)], 1))
    print(json.dumps(cam.as_dict(), indent=1))
    if args.write:
        (ASSETS / "metadata/top_camera.json").write_text(json.dumps({**cam.as_dict(), "fit": str(OUTPUT / "top_camera_fit.json")}, indent=1))
        print("wrote", ASSETS / "metadata/top_camera.json")


if __name__ == "__main__":
    main()
