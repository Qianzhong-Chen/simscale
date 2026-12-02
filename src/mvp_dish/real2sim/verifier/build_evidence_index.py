"""Index successful, fixed-camera demonstrations without decoding full videos.

The index is an evidence selector, not an object tracker or success verifier.
It records a compact set of synchronized timestamps for later visual review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


VIDEO_NAMES = (
    "top_camera-images-rgb.mp4",
    "left_camera-images-rgb.mp4",
    "right_camera-images-rgb.mp4",
)


def change_events(values: np.ndarray, timestamps: np.ndarray, separation_s: float = 1.5) -> list[float]:
    """Select large gripper changes while suppressing adjacent samples."""
    values = np.asarray(values, dtype=float).reshape(-1)
    times = np.asarray(timestamps, dtype=float).reshape(-1)
    n = min(len(values), len(times))
    if n < 2:
        return []
    delta = np.abs(np.diff(values[:n]))
    # Relative to each trace: gripper command conventions vary between rigs.
    threshold = max(0.025, float(np.quantile(delta, 0.995)))
    indices = np.flatnonzero(delta >= threshold) + 1
    ranked = sorted(indices, key=lambda i: float(delta[i - 1]), reverse=True)
    selected: list[int] = []
    for i in ranked:
        if all(abs(times[i] - times[j]) >= separation_s for j in selected):
            selected.append(int(i))
        if len(selected) == 8:
            break
    return sorted(round(float(times[i] - times[0]), 3) for i in selected)


def episode_record(path: Path) -> dict:
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    timestamps = np.load(path / "timestamp.npy", allow_pickle=False)
    if timestamps.ndim != 1 or len(timestamps) < 2 or not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"invalid timestamps: {path}")
    videos = {name.split("_")[0]: str(path / name) for name in VIDEO_NAMES}
    missing = [name for name in VIDEO_NAMES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path}: missing {missing}")
    events = {
        side: change_events(np.load(path / f"{side}-gripper_pos.npy", allow_pickle=False), timestamps)
        for side in ("left", "right")
    }
    duration = float(timestamps[-1] - timestamps[0])
    # Start/end states and event neighborhoods. These are proposals for visual
    # inspection, not asserted pick/release labels.
    times = [0.0, min(1.0, duration), max(0.0, duration - 2.0), duration]
    for candidates in events.values():
        for t in candidates:
            times.extend((max(0.0, t - 0.4), t, min(duration, t + 0.4)))
    times = sorted({round(t, 3) for t in times})
    return {
        "episode_id": path.name,
        "metadata": str(metadata_path),
        "task_name": metadata.get("task_name"),
        "operator_id": metadata.get("operator_id"),
        "duration_s": round(duration, 3),
        "station_attributes": metadata.get("attributes", {}),
        "camera_names": sorted(metadata.get("camera_info", {})),
        "videos": videos,
        "gripper_change_candidates_s": events,
        "evidence_times_s": times,
        "event_count": sum(map(len, events.values())),
        "object_inventory_status": "unresolved_requires_visual_tracking",
        "outcome_label_source": "dataset_assumption_all_human_demos_successful",
    }


def build_index(root: Path, expected_count: int = 90, heldout_fraction: float = 0.2) -> dict:
    paths = sorted(root.glob("episode_*"))
    if len(paths) != expected_count:
        raise ValueError(f"expected {expected_count} episodes, found {len(paths)}")
    records = [episode_record(path) for path in paths]
    task_names = {record["task_name"] for record in records}
    cameras = {tuple(record["camera_names"]) for record in records}
    required_cameras = {"top_camera", "left_camera", "right_camera"}
    if len(task_names) != 1 or any(not required_cameras.issubset(record["camera_names"]) for record in records):
        raise ValueError("delivery does not satisfy the same-task/primary-camera assumption")
    # Stable split before proposing predicates. Indexing all episodes does not
    # authorize using held-out visual evidence to tune the contract.
    ranked = sorted(records, key=lambda row: hashlib.sha256(row["episode_id"].encode()).hexdigest())
    heldout_ids = {row["episode_id"] for row in ranked[:round(len(records) * heldout_fraction)]}
    for record in records:
        record["split"] = "heldout" if record["episode_id"] in heldout_ids else "development"
    development = [row for row in records if row["split"] == "development"]
    # Cover each surface, both duration tails, and high interaction counts.
    selected: list[dict] = []
    seen: set[str] = set()
    def add(row: dict) -> None:
        if row["episode_id"] not in seen:
            selected.append(row)
            seen.add(row["episode_id"])
    by_surface: dict[str, list[dict]] = {}
    for row in development:
        by_surface.setdefault(str(row["station_attributes"].get("manipulation_surface", "unknown")), []).append(row)
    for rows in by_surface.values():
        add(sorted(rows, key=lambda row: (row["event_count"], row["duration_s"]))[len(rows) // 2])
    for key in ("duration_s", "event_count"):
        ordered = sorted(development, key=lambda row: row[key])
        add(ordered[0]); add(ordered[-1])
    return {
        "schema_version": 1,
        "source_root": str(root),
        "task_name": next(iter(task_names)),
        "assumptions": ["one task", "all human demonstrations successful", "fixed camera settings"],
        "episodes": records,
        "summary": {
            "count": len(records),
            "splits": dict(Counter(row["split"] for row in records)),
            "surface_counts": dict(Counter(str(row["station_attributes"].get("manipulation_surface", "unknown")) for row in records)),
            "camera_configurations": {",".join(names): sum(tuple(row["camera_names"]) == names for row in records) for names in sorted(cameras)},
            "duration_range_s": [min(row["duration_s"] for row in records), max(row["duration_s"] for row in records)],
            "representative_episode_ids": [row["episode_id"] for row in selected],
            "note": "Event times are gripper-change proposals; object identities and task predicates require visual evidence.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=90)
    args = parser.parse_args()
    result = build_index(args.source_root, args.expected_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
