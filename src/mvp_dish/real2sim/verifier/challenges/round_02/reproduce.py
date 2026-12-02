"""Constructed evidence-conflict and distractor-telemetry challenges."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REAL2SIM = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REAL2SIM))
from verifier.outcome import verify_report  # noqa: E402


def main() -> None:
    key = "team_a/output/interactions/success/single_marble_white_deep_dish_seed_0.mp4"
    report = json.loads((REAL2SIM / "ab_test" / key).with_suffix(".json").read_text())
    visual = json.loads((REAL2SIM / "verifier/legacy_visual_review.json").read_text())[key]
    report["requested_assets"] = ["marble_white_deep_dish"]
    report["final_object_quaternions_wxyz"] = {"marble_white_deep_dish": [1, 0, 0, 0]}
    report["objects"][0]["functional_up_axis_local"] = [0, 0, 1]
    print("R02-1 evidence conflict:", verify_report(report, visual)["status"])

    cup = {
        "requested_assets": ["cup"],
        "objects": [{"asset": "cup", "functional_up_axis_local": [0, 0, 1],
                     "gripper_clear_after_release": True}],
        "final_checks": {"cup": {"projected_bounds_containment": "pass",
                                 "dwell_2s_stable": True},
                         "distractor": {"inside_bin": False}},
        "final_object_quaternions_wxyz": {"cup": [1, 0, 0, 0]},
    }
    print("R02-2 extra telemetry:", verify_report(cup, {"cup": {"support": "yes"}})["status"])


if __name__ == "__main__":
    main()
