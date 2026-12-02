"""Minimal constructed challenge cases for the task-outcome verifier.

Run from the repository root. These are report-level cases, not action-reachable
Isaac demonstrations. The frozen baseline returned pass for C01 and fail for
C02; later versions should not make those unsupported decisions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

VERIFIER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VERIFIER.parent))
from verifier.outcome import verify_report  # noqa: E402


def main() -> None:
    contract = json.loads((VERIFIER / "task_contract.json").read_text())
    inverted = {
        "requested_assets": ["bowl"],
        "objects": [{"asset": "bowl", "functional_up_axis_local": [0, 0, 1],
                     "gripper_clear_after_release": True}],
        "final_checks": {"bowl": {"projected_bounds_containment": "pass",
                                  "dwell_2s_stable": True}},
        "initial_object_quaternions_wxyz": {"bowl": [0, 1, 0, 0]},
        "final_object_quaternions_wxyz": {"bowl": [0, 1, 0, 0]},
    }
    visual = {"bowl": {"support": "yes"}}
    duplicate = {**inverted,
                 "requested_assets": ["bowl", "bowl"],
                 "objects": inverted["objects"] * 2,
                 "initial_object_quaternions_wxyz": {"bowl": [1, 0, 0, 0]},
                 "final_object_quaternions_wxyz": {"bowl": [1, 0, 0, 0]}}
    for case_id, report in (("C01_inverted", inverted), ("C02_duplicate", duplicate)):
        outcome = verify_report(report, visual, contract)
        print(json.dumps({"case": case_id, "status": outcome["status"],
                          "objects": outcome["objects"]}, indent=2))


if __name__ == "__main__":
    main()
