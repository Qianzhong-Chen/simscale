"""Make a v2-bin copy of a scene set (pim-object, 2026-11-17): the same layouts, seeds and files, with only each scene's
`bin.usd` switched from the v1 SAM 3D bins to the black-bin-fixed `*_sam3d_v2.usd` (ColorReader fallback = mean vertex
colour). The runner loads `scene["bin"]["usd"]`, so recollecting from the copy uses v2 bins and nothing changes for
users of the original set or the v1 USDs.

    python3 src/mvp_dish/policy_improve/common/bin_v2_scenes.py <src_scene_dir> <new_scene_dir>

Refuses an existing destination and any scene whose bin is not a v1 SAM 3D bin. Non-scene files (index.json, README.md,
...) are copied, with v1 bin paths in them rewritten; a note is appended to README.md (created if missing).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

BINS = "/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/bins"
V1_TO_V2 = {f"{BINS}/{n}_sam3d.usd": f"{BINS}/{n}_sam3d_v2.usd" for n in ("blue_crate", "gray_bin")}


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = (os.path.abspath(p.rstrip("/")) for p in sys.argv[1:3])
    if os.path.exists(dst):
        sys.exit(f"{dst} exists; pick a new folder")
    for v2 in V1_TO_V2.values():
        if not os.path.isfile(v2):
            sys.exit(f"missing v2 bin {v2}")
    files = sorted(glob.glob(os.path.join(src, "*")))
    scenes = []
    for f in files:
        if f.endswith(".json") and os.path.basename(f) != "index.json":
            s = json.load(open(f))
            if isinstance(s, dict) and isinstance(s.get("bin"), dict) and "usd" in s["bin"]:
                if s["bin"]["usd"] not in V1_TO_V2:
                    sys.exit(f"{f}: bin.usd {s['bin']['usd']} is not a v1 SAM 3D bin")
                scenes.append((f, s))
    if not scenes:
        sys.exit(f"no scene JSONs with bin.usd under {src}")
    os.makedirs(dst)
    done = {f for f, _ in scenes}
    for f, s in scenes:
        s["bin"]["usd"] = V1_TO_V2[s["bin"]["usd"]]
        json.dump(s, open(os.path.join(dst, os.path.basename(f)), "w"), indent=1)
    for f in files:
        if f in done or not os.path.isfile(f):
            continue
        out = os.path.join(dst, os.path.basename(f))
        if f.endswith((".json", ".md", ".txt")):
            t = open(f).read()
            for a, b in V1_TO_V2.items():
                t = t.replace(a, b)
            open(out, "w").write(t)
        else:
            shutil.copy2(f, out)
    with open(os.path.join(dst, "README.md"), "a") as fh:
        fh.write(f"\n\n## v2 bins (black-bin fix, 2026-11-17)\nCopy of `{src}`: same layouts and seeds; only `bin.usd` -> "
                 "`*_sam3d_v2.usd` (ColorReader fallback = mean vertex colour). Made by common/bin_v2_scenes.py.\n")
    print(f"{len(scenes)} scenes -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
