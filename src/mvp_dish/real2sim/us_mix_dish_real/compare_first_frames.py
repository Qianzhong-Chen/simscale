"""Side-by-side real vs simulated first policy observations (top, left wrist, right wrist) for a run.

    ~/miniforge3/envs/yam_lab/bin/python compare_first_frames.py <batch output dir> [out.jpg]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

FRAMES = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/s0_frames")


def main() -> None:
    batch = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else batch / "first_frame_compare.jpg"
    rows = []
    seen = set()
    for ep in sorted(batch.glob("episode_*")):
        scene = json.loads((ep / "asset.json").read_text())
        src = scene["source"]
        sid = src["episode_id"].removeprefix("episode_20261116_")
        if sid in seen:
            continue
        seen.add(sid)
        tiles = []
        for real_key, sim_key in (("top", "top_camera"), ("left", "left_camera"), ("right", "right_camera")):
            real = cv2.imread(str(FRAMES / f"{src['group']}_{sid}_{real_key}_first.png"))
            sim = cv2.imread(str(ep / f"first_{sim_key}.png"))
            for img, tag in ((real, "real"), (sim, "sim")):
                t = cv2.resize(img, (320, 240))
                cv2.putText(t, f"{tag} {real_key} {sid[:6]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                tiles.append(t)
        rows.append(np.concatenate(tiles, 1))
    cv2.imwrite(str(out), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)


if __name__ == "__main__":
    main()
