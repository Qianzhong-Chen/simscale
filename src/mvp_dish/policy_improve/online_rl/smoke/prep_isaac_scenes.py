"""Write a 30-env scenes file (the 13 solo matched scenes, cycled) plus the jam camera config and start joints.

Reuses eval_matched.camera_config() / initial_joints() by import, so the station matches the matched eval.

    ~/miniforge3/envs/yam_lab/bin/python prep_isaac_scenes.py <out_dir> [--num-envs 30]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src/mvp_dish/real2sim/us_mix_dish_real"))
import eval_matched  # noqa: E402  (also puts src/ on sys.path)
from mvp_dish import paths  # noqa: E402

SCENES = paths.assets("mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--num-envs", type=int, default=30)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((SCENES / "index.json").read_text())
    solo = sorted(sid for sid, info in index.items() if info["group"] == "solo")
    scenes = []
    for k in range(args.num_envs):
        scene = json.loads((SCENES / f"{solo[k % len(solo)]}.json").read_text())
        scene["source"]["repeat"] = k // len(solo)
        scenes.append(scene)
    (args.out_dir / "scenes.json").write_text(json.dumps({"scenes": scenes}, indent=1))
    (args.out_dir / "camera_config.json").write_text(json.dumps(eval_matched.camera_config(), indent=1))
    (args.out_dir / "initial_joints.json").write_text(json.dumps(eval_matched.initial_joints(), indent=1))
    print(f"{len(scenes)} envs from {len(solo)} solo scenes -> {args.out_dir}")


if __name__ == "__main__":
    main()
