"""Metric shape + first-frame pose of every labelled instance from three calibrated jam views.

Evidence: first frames of all 27 episodes from the calibrated top camera and the two wrist D405s
(views/cameras.json), SAM2.1 masks from box prompts (top: labelled boxes; wrist: boxes projected
from the top-view estimate), and robot occlusion masks (pixels the arm hides are ignored).

Model: round objects are frusta (base radius r_b on the table, rim radius R at height h); bins are
rectangular frusta (top L x W, bottom inset by `taper`, height H, yaw). Shape parameters are shared by
every instance of an identity across episodes; each instance has its own table pose. All are fitted
jointly by maximising the mean masked IoU of the projected convex silhouettes (alternating local
Nelder-Mead: per-instance poses, then the shared shape). Views whose
IoU stays below DROP_IOU after the first pass (wrong SAM object, heavy occlusion) are dropped and the
fit is repeated. A frustum is the convex hull of the vessel, which is what a silhouette constrains;
inner depth / wall thickness are not observable here and are set as explicit priors at build time.

    HF_HUB_OFFLINE=1 ~/miniforge3/envs/yam_lab/bin/python measure_assets.py [--ids green_bowl ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from detect_first_frame import Sam2  # noqa: E402
from station_model import Camera  # noqa: E402

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real")
FRAMES = OUT / "s0_frames"
VIEWS = OUT / "views"
MEAS = OUT / "measure"
TABLE_Z = 0.7517 - 0.76  # sim table top relative to the arm-base plane (left_arm frame)
DROP_IOU = 0.55
GROUP_PREFIX = {"solo": "solo", "success": "success", "fail": "fail"}
CLASS_PRIOR = {  # (rim radius m, base/rim ratio, height m)
    "dishes": (0.11, 0.7, 0.025), "bowls": (0.075, 0.5, 0.065), "cups": (0.04, 0.75, 0.10),
    "tumblers": (0.04, 0.8, 0.12), "bins": None,
}


def circle(r: float, z: float, n: int = 48) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack((r * np.cos(a), r * np.sin(a), np.full(n, z)))


def round_points(shape: np.ndarray, pose: np.ndarray) -> np.ndarray:
    R, ratio, h = shape
    pts = np.vstack((circle(R, h), circle(R * ratio, 0.0)))
    pts[:, :2] += pose[:2]
    pts[:, 2] += TABLE_Z
    return pts


def bin_points(shape: np.ndarray, pose: np.ndarray) -> np.ndarray:
    L, W, H, taper = shape
    x, y, yaw = pose
    corners = []
    for z, inset in ((H, 0.0), (0.0, taper)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                corners.append((sx * (L / 2 - inset), sy * (W / 2 - inset), z))
    c = np.asarray(corners)
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    c[:, :2] = c[:, :2] @ rot.T + [x, y]
    c[:, 2] += TABLE_Z
    return c


def silhouette(cam: Camera, pts: np.ndarray) -> np.ndarray | None:
    uv, z = cam.project(pts)
    if (z < 0.02).any():
        return None
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    return hull


class View:
    """One (instance, camera) observation: SAM mask, valid-pixel mask and a fixed ROI."""

    def __init__(self, cam: Camera, mask: np.ndarray, valid: np.ndarray, name: str) -> None:
        ys, xs = np.nonzero(mask)
        pad = 80
        self.roi = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, 639), min(ys.max() + pad, 479))
        x0, y0, x1, y1 = self.roi
        self.cam, self.name = cam, name
        self.mask = mask[y0:y1 + 1, x0:x1 + 1]
        self.valid = valid[y0:y1 + 1, x0:x1 + 1]
        self.active = True

    def iou(self, pts: np.ndarray) -> float:
        hull = silhouette(self.cam, pts)
        if hull is None:
            return 0.0
        x0, y0, x1, y1 = self.roi
        pred = np.zeros(self.mask.shape, np.uint8)
        cv2.fillConvexPoly(pred, hull - [x0, y0], 1)
        pred = pred.astype(bool)
        inter = np.count_nonzero(pred & self.mask & self.valid)
        union = np.count_nonzero((pred | self.mask) & self.valid)
        return inter / union if union else 0.0


def load_frame(group: str, sid: str, cam: str) -> np.ndarray:
    return cv2.imread(str(FRAMES / f"{GROUP_PREFIX[group]}_{sid}_{cam}_first.png"))


def expand(box, frac=0.12):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * frac, (y1 - y0) * frac
    return [max(x0 - dx, 0), max(y0 - dy, 0), min(x1 + dx, 639), min(y1 + dy, 479)]


def initial_round(top: Camera, box, cls: str) -> tuple[np.ndarray, np.ndarray]:
    R0, ratio0, h0 = CLASS_PRIOR[cls]
    u = (box[0] + box[2]) / 2
    v = box[3] - (box[3] - box[1]) * 0.45
    xy = top.pixel_to_plane(np.array([[u, v]]), TABLE_Z + h0 / 2)[0, :2]
    left = top.pixel_to_plane(np.array([[box[0], v]]), TABLE_Z + h0)[0, :2]
    right = top.pixel_to_plane(np.array([[box[2], v]]), TABLE_Z + h0)[0, :2]
    R = float(np.clip(np.linalg.norm(right - left) / 2, 0.025, 0.16))
    return np.array([R, ratio0, h0]), np.array([xy[0], xy[1]])


def initial_bin(top: Camera, box) -> tuple[np.ndarray, np.ndarray]:
    H = 0.12
    a = top.pixel_to_plane(np.array([[box[0], box[1]]]), TABLE_Z + H)[0]
    b = top.pixel_to_plane(np.array([[box[2], box[1]]]), TABLE_Z + H)[0]
    c = top.pixel_to_plane(np.array([[(box[0] + box[2]) / 2, box[3]]]), TABLE_Z)[0]
    W = abs(a[1] - b[1])
    x_back = a[0]
    x_front = c[0]
    L = max(x_back - x_front, 0.2)
    return np.array([L, W, H, 0.02]), np.array([(x_back + x_front) / 2, (a[1] + b[1]) / 2, 0.0])


def _instance_loss(inst: dict, shape: np.ndarray, pose: np.ndarray, points) -> tuple[float, float]:
    total = count = 0.0
    pts = points(shape, pose)
    for v in inst["views"]:
        if v.active:
            w = 2.0 if v.name == "top" else 1.0
            total += w * (1 - v.iou(pts))
            count += w
    return total, count


def _nm(fun, x0: np.ndarray, step: np.ndarray, lo: np.ndarray, hi: np.ndarray, iters: int) -> np.ndarray:
    """Local Nelder-Mead from a small simplex, with the parameters clipped into [lo, hi]."""
    simplex = [x0] + [np.clip(x0 + np.eye(len(x0))[k] * step[k], lo, hi) for k in range(len(x0))]
    res = minimize(lambda x: fun(np.clip(x, lo, hi)), x0, method="Nelder-Mead",
                   options={"initial_simplex": np.array(simplex), "maxiter": iters, "xatol": 1e-4, "fatol": 1e-4})
    return np.clip(res.x, lo, hi)


def fit_identity(ident: str, cls: str, instances: list[dict], rounds: int = 3) -> dict:
    """Alternate per-instance pose fits (shape fixed) and a shared-shape fit (poses fixed).

    Local Nelder-Mead from small simplexes: the masked-IoU objective is flat once a silhouette
    leaves its mask, so global/bounded line searches (Powell) can jump poses to the bounds.
    """
    is_bin = cls == "bins"
    points = bin_points if is_bin else round_points
    shape = np.median(np.stack([i["shape0"] for i in instances]), 0)
    poses = [np.array(i["pose0"], float) for i in instances]
    if is_bin:
        s_lo, s_hi, s_step = np.array([0.25, 0.18, 0.06, 0.0]), np.array([0.80, 0.80, 0.30, 0.10]), np.array([0.02, 0.02, 0.01, 0.008])
        p_step = np.array([0.01, 0.01, 0.03])
    else:
        s_lo, s_hi = np.array([0.02, 0.25, 0.008]), np.array([0.17, 1.0, 0.20])
        s_step = np.array([0.006, 0.08, 0.008])
        p_step = np.array([0.008, 0.008])

    def shape_loss(sh):
        tot = cnt = 0.0
        for inst, pose in zip(instances, poses):
            t, c = _instance_loss(inst, sh, pose, points)
            tot, cnt = tot + t, cnt + c
        return tot / max(cnt, 1)

    def fit_poses(sh):
        for k, inst in enumerate(instances):
            p0 = poses[k]
            lo, hi = p0 - 0.08, p0 + 0.08
            if is_bin:
                lo[2], hi[2] = -0.4, 0.4
            fun = lambda p, inst=inst: _instance_loss(inst, sh, p, points)[0]  # noqa: E731
            poses[k] = _nm(fun, p0, p_step, lo, hi, 400)

    dropped = []
    for r in range(rounds):
        fit_poses(shape)
        shape = _nm(shape_loss, shape, s_step, s_lo, s_hi, 600)
        if r == 0:
            for inst, pose in zip(instances, poses):
                for v in inst["views"]:
                    if v.name != "top" and v.active and v.iou(points(shape, pose)) < DROP_IOU:
                        v.active = False
                        dropped.append(f'{inst["episode"]}:{v.name}')
    fit_poses(shape)
    loss = shape_loss(shape)
    per = []
    for inst, pose in zip(instances, poses):
        ious = {v.name: round(v.iou(points(shape, pose)), 3) for v in inst["views"]}
        per.append({"episode": inst["episode"], "index": inst["index"], "pose": [float(v) for v in pose],
                    "iou": ious, "active_views": [v.name for v in inst["views"] if v.active],
                    "flags": inst["flags"]})
    names = ["length_m", "width_m", "height_m", "taper_m"] if is_bin else ["rim_radius_m", "base_ratio", "height_m"]
    return {"identity": ident, "class": cls, "shape": dict(zip(names, map(float, shape))), "loss": float(loss),
            "instances": per, "dropped_views": dropped}


def overlay(result: dict, instances: list[dict], frames: dict) -> list[np.ndarray]:
    is_bin = result["class"] == "bins"
    shape = np.array(list(result["shape"].values()))
    points = bin_points if is_bin else round_points
    tiles = []
    for inst, rec in zip(instances, result["instances"]):
        pts = points(shape, np.array(rec["pose"]))
        row = []
        for v in inst["views_all"]:
            img = frames[(inst["episode"], v["name"])].copy()
            m = v["mask"]
            img[m] = (img[m] * 0.6 + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
            hull = silhouette(v["cam"], pts)
            if hull is not None:
                cv2.polylines(img, [hull], True, (0, 0, 255), 2)
            cv2.putText(img, f'{inst["episode"][:6]} {v["name"]} iou={rec["iou"].get(v["name"], 0):.2f}', (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            row.append(cv2.resize(img, (320, 240)))
        while len(row) < 3:
            row.append(np.zeros((240, 320, 3), np.uint8))
        tiles.append(np.concatenate(row, 1))
    return tiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args()
    labels = json.loads((ASSETS / "metadata/first_frame_labels.json").read_text())
    manifest = {e["episode_id"].removeprefix("episode_20261116_"): e for e in
                json.loads((ASSETS / "metadata/source_manifest.json").read_text())["episodes"]}
    cams_all = json.loads((VIEWS / "cameras.json").read_text())
    sam = Sam2()
    MEAS.mkdir(parents=True, exist_ok=True)
    (MEAS / "masks").mkdir(exist_ok=True)
    by_ident: dict[str, list[dict]] = {}
    frames = {}
    for sid, items in labels["episodes"].items():
        group = manifest[sid]["group"]
        cams = {k: Camera.from_dict(v) for k, v in cams_all[sid].items()}
        imgs = {k: load_frame(group, sid, k) for k in cams}
        valid = {k: cv2.imread(str(VIEWS / f"{sid}_{k}_robot.png"), 0) == 0 for k in cams}
        for k in imgs:
            frames[(sid, k)] = imgs[k]
        top_masks = sam.masks(imgs["top"], [expand(it[1], 0.04) for it in items])
        initial = []
        for idx, (it, tm) in enumerate(zip(items, top_masks)):
            ident = it[0]
            cls = labels["identities"][ident]["class"]
            shape0, pose0 = initial_bin(cams["top"], it[1]) if cls == "bins" else initial_round(cams["top"], it[1], cls)
            initial.append((ident, cls, shape0, pose0, tm))
        wrist_masks = {}
        for side in ("left", "right"):
            boxes, keys = [], []
            for idx, (ident, cls, shape0, pose0, _) in enumerate(initial):
                pts = bin_points(shape0, pose0) if cls == "bins" else round_points(shape0, pose0)
                uv, z = cams[side].project(pts)
                if (z < 0.05).any():
                    continue
                x0, y0 = uv.min(0)
                x1, y1 = uv.max(0)
                area = (x1 - x0) * (y1 - y0)
                cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, 639), min(y1, 479)
                if cx1 <= cx0 or cy1 <= cy0 or (cx1 - cx0) * (cy1 - cy0) < 0.5 * area:
                    continue
                vis = valid[side][int(cy0):int(cy1), int(cx0):int(cx1)].mean()
                if vis < 0.5:
                    continue
                boxes.append(expand([cx0, cy0, cx1, cy1], 0.15))
                keys.append(idx)
            for idx, m in zip(keys, sam.masks(imgs[side], boxes)):
                wrist_masks[(side, idx)] = m
        for idx, (ident, cls, shape0, pose0, tm) in enumerate(initial):
            views, views_all = [], []
            for name, m in [("top", tm)] + [(s, wrist_masks[(s, idx)]) for s in ("left", "right") if (s, idx) in wrist_masks]:
                if m.sum() < 80:
                    continue
                np.save(MEAS / "masks" / f"{sid}_{idx}_{name}.npy", np.packbits(m))
                views.append(View(cams[name], m, valid[name], name))
                views_all.append({"name": name, "mask": m, "cam": cams[name]})
            flags = items[idx][2:] if len(items[idx]) > 2 else []
            by_ident.setdefault(ident, []).append({"episode": sid, "index": idx, "shape0": shape0, "pose0": pose0,
                                                   "views": views, "views_all": views_all, "flags": flags})
        print("masked", sid, [(i[0], len(by_ident[i[0]][-1]["views"])) for i in items])
    results = json.loads((MEAS / "measurements.json").read_text()) if (MEAS / "measurements.json").exists() else {}
    for ident, insts in by_ident.items():
        if args.ids and ident not in args.ids:
            continue
        cls = labels["identities"][ident]["class"]
        res = fit_identity(ident, cls, insts)
        results[ident] = res
        tiles = overlay(res, insts, frames)
        cv2.imwrite(str(MEAS / f"fit_{ident}.jpg"), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(ident, {k: round(v, 4) for k, v in res["shape"].items()}, "loss", round(res["loss"], 3),
              "dropped", res["dropped_views"])
        (MEAS / "measurements.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
