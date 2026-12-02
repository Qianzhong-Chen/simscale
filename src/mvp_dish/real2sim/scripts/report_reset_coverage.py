"""Summarize source, gallery, and strictly accepted IK-demo coverage."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim") / "reset_2026_10_13"


def main():
    selection = json.loads((ROOT / "configs/selection.json").read_text())
    source = {item["id"]: item for item in selection["assets"]}
    gallery = {}
    for path in sorted((RUN / "asset_showcase").glob("*.json")):
        info = json.loads(path.read_text())
        for name in info["objects"]:
            gallery.setdefault(name, []).append(str(path.with_suffix(".mp4")))
    demos = {}
    accepted = []
    for path in sorted((RUN / "ik_demos").rglob("*.json")):
        info = json.loads(path.read_text())
        if not info.get("strict_validation_passed"):
            continue
        if not path.with_suffix(".mp4").is_file():
            continue
        accepted.append(str(path))
        for entry in info["objects"]:
            demos.setdefault(entry["asset"], []).append(str(path.with_suffix(".mp4")))
    rows = []
    for name, item in source.items():
        rows.append({"asset": name, "source_episode": item["episode_id"],
                     "class_id": item["class_id"], "material": item["material"],
                     "gallery_videos": gallery.get(name, []),
                     "accepted_demo_videos": demos.get(name, [])})
    report = {"source_episodes": len(selection["episodes"]),
              "assets": len(rows), "gallery_covered": sum(bool(x["gallery_videos"]) for x in rows),
              "accepted_demo_covered": sum(bool(x["accepted_demo_videos"]) for x in rows),
              "accepted_demo_reports": accepted, "rows": rows}
    dest = ROOT / "reports/reset_2026_10_13/coverage.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("source_episodes", "assets", "gallery_covered", "accepted_demo_covered")}))


if __name__ == "__main__":
    main()
