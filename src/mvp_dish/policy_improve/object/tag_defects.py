"""Add open asset-defect tags (defects.py) to every exported episode of a recorder dir.

    python3 tag_defects.py <record_dir>

For each <record_dir>/place_the_mixed_dishes_into_the_plastic_bin/episode_*/metadata.json: sets sim.defect_tags
(idempotent, recomputed from sim.scene), sim.target (the scene's target object) and sim.asset_defects, the same key
and vocabulary as scenario/tag_asset_defects.py (lead's asset-fidelity list): crate_width, rim_pinch_twist,
white_ring_plate_physics_render. tumbler_rim and kinematic_bin stay in sim.defect_tags only (not on the lead's list;
movable_bins there is per real episode, so it is not set for generated scenes). Rewrites
<record_dir>/defect_tags.jsonl (one line per exported episode: episode, scene_id, target, bin, verdict, tags).
Training filters on these tags; objects are never excluded at collection time (user direction 2026-11-16).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defects import defect_tags  # noqa: E402

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
LEAD_NAME = {"crate_width": "crate_width", "rim_pinch": "rim_pinch_twist",
             "white_plate_render": "white_ring_plate_physics_render"}


def main() -> None:
    rec = Path(sys.argv[1])
    rows = []
    for meta_p in sorted((rec / TASK).glob("episode_*/metadata.json")):
        meta = json.loads(meta_p.read_text())
        sim = meta["sim"]
        scene = sim["scene"]
        tags = defect_tags(scene)
        target = (scene.get("source") or {}).get("target") or scene["objects"][0]["asset_id"]
        lead = sorted(LEAD_NAME[t] for t in tags if t in LEAD_NAME)
        if sim.get("defect_tags") != tags or sim.get("target") != target or sim.get("asset_defects") != lead:
            sim["defect_tags"], sim["target"], sim["asset_defects"] = tags, target, lead
            tmp = meta_p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, indent=1))
            tmp.replace(meta_p)
        rows.append({"episode": meta_p.parent.name, "scene_id": sim.get("scene_id"), "target": target,
                     "bin": scene["bin"]["asset_id"], "verifier_status": sim.get("verifier_status"), "tags": tags,
                     "asset_defects": lead, "fidelity_tags": sim.get("fidelity_tags", [])})
    (rec / "defect_tags.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"tagged {len(rows)} exported episodes in {rec}")


if __name__ == "__main__":
    main()
