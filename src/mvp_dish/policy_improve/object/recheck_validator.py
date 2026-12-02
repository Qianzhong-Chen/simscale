"""Re-check exported recorder episodes with the CURRENT export validator (read-only on raw data), quarantine failures.

    ~/miniforge3/envs/yam_lab/bin/python recheck_validator.py <record_dir> [--apply]

For every <record_dir>/place_the_mixed_dishes_into_the_plastic_bin/episode_*/ re-runs export_raw_to_yam.validate()
on its raw episode (<record_dir>/raw/<episode>). Without --apply it only prints. With --apply, every episode that now
fails is MOVED (not deleted) to <record_dir>/quarantine/<validator_version>/<episode>/ and logged to
<record_dir>/quarantine_log.jsonl (episode, scene_id, errors, validator version, previous validator, time).
Raw episodes are never touched. Safe while a driver is running: only already-exported folders are moved.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REC = Path(__file__).resolve().parents[1] / "common/recorder"
sys.path.insert(0, str(REC))
import export_raw_to_yam as ex  # noqa: E402

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
VERSION = "v3.1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rec = a.record_dir
    qdir = rec / "quarantine" / VERSION
    n = bad = 0
    for ep in sorted((rec / TASK).glob("episode_*")):
        if not (ep / "metadata.json").exists():
            continue
        meta = json.loads((ep / "metadata.json").read_text())
        raw_dir = rec / "raw" / ep.name
        raw = json.loads((raw_dir / "raw_metadata.json").read_text())
        import numpy as np
        with np.load(raw_dir / "sim_state.npz") as z:
            sim = {k: z[k] for k in z.files}
        T = len(sim["t_sim"])
        arrays = ex.real_arrays(sim, float(raw["start_time_unix"]))
        videos = {cam: ex.video_packets(raw_dir / ex.VIDEO_NAME.format(camera=cam)) for cam in ex.CAMERAS}
        errors = ex.validate(arrays, T, videos, ex.GRIP_ALLOW_TICKS)
        n += 1
        if not errors:
            continue
        bad += 1
        row = {"episode": ep.name, "scene_id": meta["sim"].get("scene_id"), "errors": errors, "validator": VERSION,
               "previous_validator": meta["sim"].get("validator", "v2/v3 (not recorded)"),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        print("FAIL", json.dumps(row))
        if a.apply:
            qdir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(ep), str(qdir / ep.name))
            with open(rec / "quarantine_log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
    print(f"re-checked {n} exported episodes with {VERSION}: {bad} fail"
          f"{' (moved to ' + str(qdir) + ')' if a.apply and bad else ''}")


if __name__ == "__main__":
    main()
