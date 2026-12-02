"""record_drive.py with a selectable start pose (pim-alphanist; the recorder code is not modified).

    ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/alphanist/anj/collect_drive.py --start rest \
        -- <record_drive.py arguments>

--start jam   the recorder's normal start: eval_matched.initial_joints(), the median first frame of the 27 real jam
              episodes (both arms; record_drive writes it to runs/<run>/initial_joints.json for --initial-joints);
--start rest  the AlphaNIST-J v2 training start (config/anj_v2.yaml start_mode rest): every arm joint 0, both grippers
              fully open (1.0), i.e. the YAM default pose the v2 policy was trained from.
The pose reaches the runner the normal way (record_drive -> runs/<run>/initial_joints.json -> record_runner
--initial-joints), so it is recorded in every episode's sim.initial_joints. Everything else is record_drive.py.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
RECORD_DRIVE = HERE.parents[1] / "common/recorder/record_drive.py"
MATCHED_CODE = REPO / "src/mvp_dish/real2sim/us_mix_dish_real"


def rest_joints() -> dict:
    out = {}
    for side in ("left", "right"):
        out[side] = [0.0] * 6
        out[f"{side}_gripper"] = 1.0
    out["source"] = ("AlphaNIST-J v2 training start (anj_v2.yaml start_mode rest): all arm joints 0, grippers open; "
                     "set by alphanist/anj/collect_drive.py --start rest")
    return out


def main() -> None:
    argv = sys.argv[1:]
    if len(argv) < 2 or argv[0] != "--start" or argv[1] not in ("jam", "rest"):
        sys.exit(__doc__)
    start, rest = argv[1], argv[2:]
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if start == "rest":
        sys.path.insert(0, str(MATCHED_CODE))
        import eval_matched  # the module record_drive imports by the same name (sys.modules)
        eval_matched.initial_joints = rest_joints
    sys.argv = [str(RECORD_DRIVE), *rest]
    runpy.run_path(str(RECORD_DRIVE), run_name="__main__")


if __name__ == "__main__":
    main()
