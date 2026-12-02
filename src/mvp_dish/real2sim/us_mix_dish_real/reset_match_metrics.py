"""Quantify how closely the simulated first frame reproduces the real one, per instance.

For every matched scene (one rollout per episode), SAM2 segments each labelled instance in the
simulated first top-camera observation with the same box prompt used on the real frame; the metric
is the IoU between the real and simulated masks and the centroid offset (pixels, and metres on the
table plane through the calibrated camera).

    HF_HUB_OFFLINE=1 ~/miniforge3/envs/yam_lab/bin/python reset_match_metrics.py <run dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from detect_first_frame import Sam2  # noqa: E402
from measure_assets import expand  # noqa: E402
from station_model import Camera  # noqa: E402

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
MEAS = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/measure")
TABLE_Z = 0.7517 - 0.76


def real_mask(sid: str, idx: int) -> np.ndarray:
    return np.unpackbits(np.load(MEAS / "masks" / f"{sid}_{idx}_top.npy"))[:480 * 640].reshape(480, 640).astype(bool)


def main() -> None:
    run = Path(sys.argv[1])
    labels = json.loads((ASSETS / "metadata/first_frame_labels.json").read_text())["episodes"]
    top = Camera.from_dict(json.loads((ASSETS / "metadata/top_camera.json").read_text()))
    sam = Sam2()
    done, rows = set(), []
    for ep in sorted(run.glob("*/episode_*")):
        if not (ep / "first_top_camera.png").exists():
            continue
        scene = json.loads((ep / "asset.json").read_text())
        sid = scene["source"]["episode_id"].removeprefix("episode_20261116_")
        if sid in done:
            continue
        done.add(sid)
        sim = cv2.imread(str(ep / "first_top_camera.png"))
        items = labels[sid]
        masks = sam.masks(sim, [expand(it[1], 0.04) for it in items])
        for idx, (it, sm) in enumerate(zip(items, masks)):
            rm = real_mask(sid, idx)
            inter, union = np.count_nonzero(rm & sm), np.count_nonzero(rm | sm)
            rc = np.argwhere(rm).mean(0)[::-1]
            sc = np.argwhere(sm).mean(0)[::-1] if sm.any() else rc * np.nan
            rp, sp = top.pixel_to_plane(np.array([rc, sc]), TABLE_Z)[:, :2]
            rows.append({"episode": sid, "index": idx, "identity": it[0], "occluded": "occluded" in it[2:],
                         "iou": inter / union if union else 0.0, "centroid_px": float(np.linalg.norm(rc - sc)),
                         "centroid_table_m": float(np.linalg.norm(rp - sp))})
    ious = np.array([r["iou"] for r in rows])
    clear = np.array([r["iou"] for r in rows if not r["occluded"]])
    summary = {"instances": len(rows), "iou_mean": float(ious.mean()), "iou_median": float(np.median(ious)),
               "iou_mean_unoccluded": float(clear.mean()) if len(clear) else None,
               "centroid_m_median": float(np.median([r["centroid_table_m"] for r in rows])),
               "centroid_m_p90": float(np.percentile([r["centroid_table_m"] for r in rows], 90)),
               "worst": sorted(rows, key=lambda r: r["iou"])[:8], "rows": rows}
    (run / "reset_match_metrics.json").write_text(json.dumps(summary, indent=1))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items() if k not in ("rows", "worst")})
    for r in summary["worst"]:
        print("worst", r["episode"][:6], r["identity"], round(r["iou"], 3), f'{r["centroid_table_m"] * 100:.1f} cm', "occluded" if r["occluded"] else "")


if __name__ == "__main__":
    main()
