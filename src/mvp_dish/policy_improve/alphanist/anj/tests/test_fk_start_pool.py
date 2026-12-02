"""Whole-arm FK vs recorded instrument poses, and the real start-pose pool."""
import json

import numpy as np
import pytest

from conftest import AN_J, RECORDED, need


def recorded_episodes(count=20):
    files = sorted(need(RECORDED).glob("*/sim_state.npz"))
    if not files:
        pytest.skip("no recorded sim_state.npz")
    return files[:count]


def test_fk_matches_recorded_link6_pose_including_quaternion_sign(fk):
    worst = 0.0
    for path in recorded_episodes():
        d = np.load(path)
        pose = fk.body_poses(d["joint_pos"], list(d["joint_names"]), ["link_6"], base_pos=d["arm_base_pos"][None])[..., 0, :]
        worst = max(worst, float(np.abs(pose - d["link6_pose"]).max()))
    assert worst < 1e-5  # position (m) and raw wxyz components, both arms, every tick


def test_fk_matches_recorded_finger_bodies(fk):
    path = recorded_episodes(1)[0]
    meta = json.loads((path.parent / "raw_metadata.json").read_text())
    probe = need(meta["sim"]["batch"]["probe_contacts"])
    p = np.load(probe)
    fingers = p[[k for k in p.files if k.endswith("__finger_pos")][0]]  # (settle 15 + ticks, 4, 3) after each tick
    d = np.load(path)
    pos = fk.body_poses(d["joint_pos"], list(d["joint_names"]), ["left_finger", "right_finger"],
                        base_pos=d["arm_base_pos"][None])[..., :3].reshape(len(d["joint_pos"]), 4, 3)
    settle = 15  # 60 * PROBE_SUBSTEPS settle steps / 8 per logged tick
    n = min(len(pos) - 1, len(fingers) - settle)
    assert np.abs(pos[1:1 + n] - fingers[settle:settle + n]).max() < 1e-5


def test_fk_agrees_with_cap_kinematics_and_round_trips_json(fk, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scenario" / "cap"))
    import kinematics as K
    from anj.fk import RobotFK
    rng = np.random.default_rng(0)
    q = rng.uniform(-1, 1, (50, 8))
    q[:, 6:] = -0.02
    names = [f"joint{i}" for i in range(1, 7)] + ["left_finger", "right_finger"]
    ours = fk.body_frames(q, names)["link_6"]
    assert np.abs(ours - K.fk(q[:, :6])).max() < 1e-9
    fk.save(tmp_path / "fk.json")
    again = RobotFK.from_json(tmp_path / "fk.json")
    assert np.allclose(again.body_poses(q, names, fk.bodies), fk.body_poses(q, names, fk.bodies))
    assert fk.bodies[0] == fk.root == "arm" and len(fk.bodies) == 12


def test_start_pool_has_teleop_frames_and_the_jam_eval_start():
    from anj.start_pool import StartPool
    path = need(AN_J / "start_pool_v1.npz")
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert manifest["counts"] == {"teleop": 90, "jam": 1, "valid": 91}
    pool = StartPool(path, jam_fraction=1 / 3)
    assert pool.joint_pos.shape == (91, 2, 6) and pool.points.shape[:2] == (91, 2)
    eval_start = {"left": [-0.197795, 0.47055, 0.967231, -0.71355, -0.291638, -0.316052],
                  "right": [0.196269, 0.370985, 1.075952, -0.850118, 0.122644, 0.414473]}  # eval_matched initial_joints
    jam = pool.joint_pos[pool.jam][0]
    assert np.allclose(jam[0], eval_start["left"], atol=1e-5) and np.allclose(jam[1], eval_start["right"], atol=1e-5)
    teleop0 = np.load(need(manifest["entries"][0] and _teleop_dir(manifest["entries"][0]["episode"])) / "left-joint_pos.npy")[0]
    assert np.allclose(pool.joint_pos[0, 0], teleop0, atol=1e-5)  # row 0 of the demo, left arm
    draws = pool.draw(30000, np.random.default_rng(1))
    assert abs(np.mean(pool.jam[draws]) - 1 / 3) < 0.02
    assert len(set(draws[~pool.jam[draws]].tolist())) == 90


def _teleop_dir(name):
    from anj import roots
    from anj.start_pool import TELEOP
    return roots.root("DATA") / TELEOP / name


def test_start_pool_points_follow_fk_and_touches_detects_overlap(fk):
    from anj.start_pool import ARM_BASES, StartPool
    pool = StartPool(need(AN_J / "start_pool_v1.npz"))
    i = int(pool.jam_choices[0])
    names = [f"joint{k}" for k in range(1, 7)] + ["left_finger", "right_finger"]
    q8 = np.concatenate([pool.joint_pos[i, 1], [-0.0475, -0.0475]])
    link6 = fk.body_poses(q8, names, ["link_6"], base_pos=ARM_BASES[1])[0, :3]
    pts = pool.points[i, 1]
    assert np.linalg.norm(pts - link6, axis=-1).min() < 0.08  # link_6 surface samples sit around the FK frame
    low = (link6 - 0.03)[None, None]
    high = (link6 + 0.03)[None, None]
    assert pool.touches(np.array([i]), low, high)[0]
    far = np.array([[[2.0, 2.0, 2.0]]])
    assert not pool.touches(np.array([i]), far, far + 0.1)[0]
    assert (pool.points[..., 2] > 0.7517 - 0.005).all()  # no start below the table
