"""Contact sheets of non-passing simulated rollouts for failure-mode review.

For every rollout whose verifier status is not 'pass', samples N frames evenly from its video
(policy top view + both wrists) and writes one sheet per scene: rows = rollouts, columns = time.
Also writes a per-rollout text summary of the final per-object verifier checks.

    ~/miniforge3/envs/yam_lab/bin/python failure_sheets.py <run dir> [frames]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def frames(video: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = cap.read()
        out.append(f if ok else np.zeros((720, 640, 3), np.uint8))
    cap.release()
    return out


def main() -> None:
    run = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    sheets = run / "failure_sheets"
    sheets.mkdir(exist_ok=True)
    by_scene = defaultdict(list)
    lines = []
    for ep in sorted(run.glob("*/episode_*")):
        if not (ep / "result.json").exists():
            continue
        result = json.loads((ep / "result.json").read_text())
        scene = json.loads((ep / "asset.json").read_text())
        sid = scene["source"]["episode_id"].removeprefix("episode_20261116_")
        if result["verifier"]["status"] == "pass":
            continue
        checks = {o["instance_id"] + ":" + o["asset"]: {k: v["status"] for k, v in o["checks"].items()}
                  for o in result["verifier"]["objects"]}
        lines.append(f'{sid} {ep.parent.name}/{ep.name} rep={scene["source"].get("repeat")} '
                     f'{result["verifier"]["status"]} {result["finish_reason"]} {result["elapsed_sim_s"]:.1f}s {json.dumps(checks)}')
        by_scene[sid].append((ep, scene["source"].get("repeat"), result))
    for sid, eps in by_scene.items():
        rows = []
        for ep, rep, result in eps:
            tiles = []
            for f in frames(ep / "video.mp4", n):
                t = cv2.resize(f, (240, 270))
                tiles.append(t)
            row = np.concatenate(tiles, 1)
            cv2.putText(row, f"rep {rep} {result['verifier']['status']}", (4, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            rows.append(row)
        cv2.imwrite(str(sheets / f"{sid}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])
    (sheets / "failures.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} non-pass rollouts in {len(by_scene)} scenes -> {sheets}")


if __name__ == "__main__":
    main()
