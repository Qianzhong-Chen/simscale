"""Propose object / bin regions in each episode's first top-camera frame, then refine with SAM2.

Heuristic stage: difference from the median of all 27 first frames (the arms share one start pose,
so the median is the empty table plus a blurred bin), then connected components. Bins are found
by colour (blue crate: saturated blue; gray tub: low-saturation gray inside the table region).
Every proposal box is refined by SAM2.1 (transformers, box prompt). A review sheet with numbered
masks is written so identities can be assigned / corrected (LLM-in-the-loop) in
`metadata/first_frame_labels.json`.

    ~/miniforge3/envs/yam_lab/bin/python detect_first_frame.py [--episodes ID ...] [--boxes boxes.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUTPUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real")
FRAMES = OUTPUT / "s0_frames"
MANIFEST = ASSETS / "metadata/source_manifest.json"
DET = OUTPUT / "detections"
TABLE_POLY = np.array([[150, 148], [500, 148], [560, 370], [80, 370]], np.int32)  # table region in the top view
ARM_MASK_BOXES = [(60, 195, 215, 480), (430, 225, 600, 480)]  # start-pose grippers/arms, top view


def short(episode: dict) -> str:
    return episode["episode_id"].removeprefix("episode_20261116_")


def first_frame(episode: dict, camera: str = "top") -> np.ndarray:
    prefix = {"solo": "solo", "success": "success", "fail": "fail"}[episode["group"]]
    return cv2.imread(str(FRAMES / f"{prefix}_{short(episode)}_{camera}_first.png"))


class Sam2:
    def __init__(self, device: str = "cuda") -> None:
        from transformers import Sam2Model, Sam2Processor
        name = "facebook/sam2.1-hiera-large"
        self.processor = Sam2Processor.from_pretrained(name)
        self.model = Sam2Model.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def masks(self, bgr: np.ndarray, boxes: list[list[float]], points: list | None = None) -> list[np.ndarray]:
        if not boxes:
            return []
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        kwargs = {"input_boxes": [boxes]}
        inputs = self.processor(images=rgb, return_tensors="pt", **kwargs).to(self.device)
        out = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        return [m[0].numpy().astype(bool) for m in masks]


def proposals(bgr: np.ndarray, median: np.ndarray) -> list[dict]:
    table = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillPoly(table, [TABLE_POLY], 1)
    for x0, y0, x1, y1 in ARM_MASK_BOXES:
        table[y0:y1, x0:x1] = 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int32)
    diff = np.abs(bgr.astype(np.int32) - median.astype(np.int32)).max(-1)
    sat = hsv[..., 1]
    fg = ((diff > 40) | (sat > 70)) & table.astype(bool)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    props = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < 120:
            continue
        props.append({"box": [int(x), int(y), int(x + w), int(y + h)], "area": int(area)})
    return props


def color_stats(bgr: np.ndarray, mask: np.ndarray) -> dict:
    pix = bgr[mask]
    hsv = cv2.cvtColor(pix[None], cv2.COLOR_BGR2HSV)[0]
    return {"median_bgr": np.median(pix, 0).astype(int).tolist(), "median_hsv": np.median(hsv, 0).astype(int).tolist(),
            "area_px": int(mask.sum())}


def review_sheet(bgr: np.ndarray, items: list[dict], title: str) -> np.ndarray:
    out = bgr.copy()
    rng = np.random.default_rng(0)
    for i, it in enumerate(items):
        color = rng.integers(60, 255, 3).tolist()
        m = it["mask"]
        out[m] = (out[m] * 0.45 + np.array(color) * 0.55).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 1)
        x0, y0, x1, y1 = it["box"]
        cv2.putText(out, str(i), (x0, max(y0 - 2, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(out, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="*")
    parser.add_argument("--boxes", type=Path, help="JSON {short_episode_id: [[x0,y0,x1,y1], ...]} overriding proposals")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    median = cv2.imread(str(OUTPUT / "median_first_top.png"))
    overrides = json.loads(args.boxes.read_text()) if args.boxes else {}
    sam = Sam2()
    DET.mkdir(parents=True, exist_ok=True)
    (DET / "masks").mkdir(exist_ok=True)
    index = {}
    for ep in manifest["episodes"]:
        sid = short(ep)
        if args.episodes and sid not in args.episodes:
            continue
        bgr = first_frame(ep)
        boxes = overrides.get(sid) or [p["box"] for p in proposals(bgr, median)]
        masks = sam.masks(bgr, boxes)
        items = []
        for i, (box, mask) in enumerate(zip(boxes, masks)):
            np.save(DET / "masks" / f"{sid}_top_{i}.npy", np.packbits(mask))
            items.append({"box": box, "mask": mask, **color_stats(bgr, mask)})
        cv2.imwrite(str(DET / f"{ep['group']}_{sid}.jpg"), review_sheet(bgr, items, f"{ep['group']} {sid}"))
        index[sid] = {"group": ep["group"], "items": [{k: v for k, v in it.items() if k != "mask"} for it in items]}
        print(sid, ep["group"], [(it["box"], it["area_px"]) for it in items])
    old = json.loads((DET / "index.json").read_text()) if (DET / "index.json").exists() else {}
    old.update(index)
    (DET / "index.json").write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
