"""CPU tests for AlphaNIST-J (no Isaac). Run from the repo root:

    ~/miniforge3/envs/yam_lab/bin/python -m pytest -q src/mvp_dish/policy_improve/alphanist/anj/tests

Tests that read NFS inputs (catalogs, an_j_v1 files, recorded sim episodes, the warm-start checkpoint) skip when
those are absent on the host.
"""
import sys
from pathlib import Path

import pytest

ANJ = Path(__file__).resolve().parents[1]
for p in (ANJ.parent, ANJ.parents[2] / "policy", ANJ.parents[3]):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from anj import roots  # noqa: E402

AN_J = roots.an_j_dir()
CONFIG = ANJ / "config" / "anj_v1.yaml"
RECORDED = Path(roots.root("OUTPUT")) / "mvp_dish/policy_improve/scenario/rs_vla_v1_recollect/raw"
WARM = Path(roots.root("CKPT")) / ("delivery_single_dish/alphanist_all_plates_bins_reach_arm_starts/20261023/023930/"
                                    "checkpoint_000040000.pt")


def need(path):
    if not Path(path).exists():
        pytest.skip(f"missing {path}")
    return Path(path)


@pytest.fixture(scope="session")
def config():
    need(AN_J / "assets_assignment_anj_v1.json")
    from anj.assignment import load_config
    return load_config(CONFIG)


@pytest.fixture(scope="session")
def fk():
    from anj.fk import RobotFK
    return RobotFK.from_json(need(AN_J / "robot_fk_collision_v2.json"))
