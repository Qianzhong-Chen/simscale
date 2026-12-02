"""Tag exported F7 episodes with the open asset defects of their scene (pim-scenario; manager: plate-scene episodes
carry the defect tags). Idempotent; writes metadata.json["sim"]["asset_defects"] and prints a per-scene count.
    ~/miniforge3/envs/yam_lab/bin/python tag_asset_defects.py <record_dir> [<record_dir> ...]
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

# Open defects (lead's asset-fidelity list, 2026-11-16) that touch each real-fail scene's objects / bin.
DEFECTS = {
    "083755_665_2062feba": [],                                                    # tumbler, gray tub
    "085155_456_66c122ed": ["crate_width", "rim_pinch_twist"],                    # 2 plates, blue crate
    "085952_579_512f016d": ["crate_width", "rim_pinch_twist"],                    # jade plate, blue crate
    "090215_558_4658e785": ["crate_width", "rim_pinch_twist", "white_ring_plate_physics_render"],
    "091218_850_64f29a65": ["rim_pinch_twist", "white_ring_plate_physics_render", "movable_bins"],
    "091502_838_b7bdf76d": ["rim_pinch_twist"],                                   # mustard plate (pre-placed in fs)
    "092040_719_7324bcab": ["rim_pinch_twist", "movable_bins"],                   # 4 plates, gray tub
}


def main() -> None:
    count = collections.Counter()
    for root in map(Path, sys.argv[1:]):
        for meta_path in sorted((root / "place_the_mixed_dishes_into_the_plastic_bin").glob("episode_*/metadata.json")):
            meta = json.loads(meta_path.read_text())
            base = meta.get("sim", {}).get("base_scene")
            if base not in DEFECTS:
                continue
            if meta["sim"].get("asset_defects") != DEFECTS[base]:
                meta["sim"]["asset_defects"] = DEFECTS[base]
                meta_path.write_text(json.dumps(meta, indent=2) + "\n")
            count[base] += 1
    for base, n in sorted(count.items()):
        print(base, n, DEFECTS[base])


if __name__ == "__main__":
    main()
