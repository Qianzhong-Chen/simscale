"""Observation builder == MultiAssetDishEnv.get_observations; the collection expert end to end on fake priv."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import AN_J, WARM, need

NAMES = [f"joint{i}" for i in range(1, 7)] + ["left_finger", "right_finger"]
BASES = np.array([[0.2525, 0.305, 0.76], [0.2525, -0.305, 0.76]])


def stub_env(fk, n=4, seed=0):
    """A MultiAssetDishEnv stand-in carrying exactly the attributes get_observations reads (world frame, offset origins)."""
    g = torch.Generator().manual_seed(seed)
    origins = torch.randn(n, 3, generator=g) * torch.tensor([3., 3., 0.])
    q = np.random.default_rng(seed).uniform(-1, 1, (n, 8))
    q[:, 6:] = -0.03
    bodies = fk.bodies[:11]
    body = fk.body_poses(q, NAMES, fk.bodies, base_pos=BASES[1])  # (n, 12, 7) env frame
    body_w = torch.tensor(body, dtype=torch.float32)
    body_w[..., :3] += origins[:, None]
    state = torch.zeros(n, 13)
    state[:, :3] = torch.tensor([0.6, -0.3, 0.78]) + origins
    state[:, 3:7] = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    twist = torch.randn(n, 12, 6, generator=g)
    body_state = torch.cat((body_w, twist), -1)
    env = SimpleNamespace(
        dish_points=torch.randn(3, 256, 3, generator=g) * .05, bin_points=torch.randn(2, 256, 3, generator=g) * .1,
        asset_index=torch.tensor([0, 1, 2, 0])[:n], bin_index=torch.tensor([0, 1, 1, 0])[:n],
        bin=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([0.75, 0.0, 0.7527]) + origins,
                                                 root_quat_w=torch.tensor([[np.cos(.03), 0, 0, np.sin(.03)]]).float().expand(n, -1))),
        arm=SimpleNamespace(data=SimpleNamespace(body_pose_w=body_w, body_state_w=body_state,
                                                 joint_pos=torch.tensor(q, dtype=torch.float32))),
        robot_body_ids=list(range(11)), robot_points=torch.randn(11, 32, 3, generator=g) * .03, eef_id=6, num_envs=n,
        origins=origins, episode_length_buf=torch.tensor([0, 5, 61, 300])[:n], max_episode_length=900,
        outcome=SimpleNamespace(count=torch.tensor([0, 5, 61, 61])[:n], window=61),
        last_action=torch.randn(n, 7, generator=g).tanh())
    env.object_state = lambda: state
    return env, q, bodies


def test_builder_matches_get_observations(fk):
    from alphanist.multi_env import MultiAssetDishEnv
    from anj.obs import build_observation, progress_features
    env, q, bodies = stub_env(fk)
    ref = MultiAssetDishEnv.get_observations(env)
    n = len(q)
    o = env.origins
    state = env.object_state()
    pose = env.arm.data.body_pose_w
    ours = build_observation(
        object_pose=torch.cat((state[:, :3] - o, state[:, 3:7]), -1), object_points=env.dish_points[env.asset_index],
        bin_pose=torch.cat((env.bin.data.root_pos_w - o, env.bin.data.root_quat_w), -1),
        bin_points=env.bin_points[env.bin_index],
        body_poses=torch.tensor(fk.body_poses(q, NAMES, bodies, base_pos=BASES[1]), dtype=torch.float32),
        robot_points=env.robot_points, eef_pose=torch.cat((pose[:, 6, :3] - o, pose[:, 6, 3:]), -1),
        eef_twist=env.arm.data.body_state_w[:, 6, 7:13], joint_pos=env.arm.data.joint_pos, last_action=env.last_action,
        progress=progress_features(env.episode_length_buf, 900, 61))
    assert ref["point_cloud"].shape == (n, 864, 3) and ref["proprio"].shape == (n, 30)
    torch.testing.assert_close(ours["point_cloud"], ref["point_cloud"], atol=2e-5, rtol=0)
    torch.testing.assert_close(ours["proprio"], ref["proprio"], atol=2e-5, rtol=0)


def test_link6_twist_from_joint_velocity(fk):
    from anj.obs import link6_twist
    rng = np.random.default_rng(3)
    q = rng.uniform(-1, 1, 8)
    q[6:] = -0.02
    qd = rng.uniform(-1, 1, 8)
    dt = 1e-5
    p0 = fk.body_poses(q, NAMES, ["link_6"])[0]
    p1 = fk.body_poses(q + qd * dt, NAMES, ["link_6"])[0]
    tw = link6_twist(fk, q, qd, NAMES, np.zeros(3))
    assert np.allclose(tw[:3], (p1[:3] - p0[:3]) / dt, atol=1e-4)
    from anj.fk import quat_mul
    dq = quat_mul(p1[3:], p0[3:] * np.array([1, -1, -1, -1]))
    assert np.allclose(tw[3:], 2 * dq[1:] / dt * np.sign(dq[0]), atol=1e-3)


@pytest.fixture()
def expert(tmp_path, fk, config, monkeypatch):
    need(WARM)
    import copy
    import sys
    from pathlib import Path
    import hashlib
    from anj.anj_expert import AnJExpert
    from anj.env import robot_cloud_cache_path
    data = torch.load(WARM, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(config)
    cfg["env"].pop("_assets")
    torch.save({"format": "alphanist_dish_ppo_v1", "config": cfg, "actor_state_dict": data["actor_state_dict"]},
               tmp_path / "anj.pt")
    cache = tmp_path / "cache"
    cache.mkdir()
    torch.save({"robot_points": torch.randn(11, 32, 3, generator=torch.Generator().manual_seed(0)) * .03,
                "robot_body_ids": torch.arange(11), "body_names": fk.bodies, "joint_names": NAMES,
                "robot_sha256": "test", "link6_com_b": torch.tensor([0.0, -0.02, 0.05])},
               robot_cloud_cache_path(cache, hashlib.sha256(Path(config["env"]["robot_usd"]).read_bytes()).hexdigest(), 32))
    monkeypatch.setattr(AnJExpert, "surface_points",
                        lambda self, row, count: torch.ones(count, 3) * (0.01 * (hash(row["id"]) % 7)))
    return AnJExpert(checkpoint=str(tmp_path / "anj.pt"), geometry_cache=str(cache))


def fake_priv(scenes, q, running=None):
    n = len(scenes)
    objs = [{"ids": [o["instance_id"] for o in s["objects"]], "assets": [o["asset_id"] for o in s["objects"]],
             "pos": np.array([o["position_m"] for o in s["objects"]], np.float32),
             "quat": np.tile(np.array([1, 0, 0, 0], np.float32), (len(s["objects"]), 1)),
             "lin_vel": np.zeros((len(s["objects"]), 3), np.float32), "ang_vel": np.zeros((len(s["objects"]), 3), np.float32)}
            for s in scenes]
    bins = [{"asset_id": s["bin"]["asset_id"], "pos": np.array(s["bin"]["position_m"]),
             "quat": np.array([np.cos(s["bin"]["yaw_rad"] / 2), 0, 0, np.sin(s["bin"]["yaw_rad"] / 2)]),
             "yaw": s["bin"]["yaw_rad"], "local_bounds_m": s["bin"]["local_bounds_m"], "opening": s["bin"].get("opening")}
            for s in scenes]
    return {"tick": 0, "t": 0.0, "running": np.ones(n, bool) if running is None else running, "joint_pos": q,
            "joint_vel": np.zeros_like(q), "link6_pose": None, "objects": objs, "bins": bins, "verdict": [None] * n}


def jam_scenes(*ids):
    from conftest import AN_J as A
    d = need(A.parents[2] / "us_mix_dish_real/reset_scenes_sam3d_bins")
    return [json.loads((d / f"{i}.json").read_text()) for i in ids]


def test_expert_sequences_bin_side_arm_and_outputs_clamp_free_targets(expert):
    from anj.start_pool import StartPool
    scenes = jam_scenes("090612_356_370bcf92", "085728_938_f795b035")  # gray tub centre; blue crate left-back
    n = len(scenes)
    pool = StartPool(need(AN_J / "start_pool_v1.npz"))
    jam = pool.joint_pos[pool.jam][0]
    q = np.zeros((n, 2, 8))
    q[:, :, :6] = jam
    q[:, :, 6:] = -0.0475 * 0.99
    info = {"num_envs": n, "dt": 1 / 30, "joint_names": NAMES, "arm_base_pos": np.tile(BASES, (n, 1, 1)),
            "joint_limits": np.tile(np.array([[-2.6, 3.05], [0, 3.66], [0, 3.66], [-1.57, 1.57], [-1.57, 1.57],
                                              [-2.09, 2.09], [-0.0475, 0], [-0.0475, 0]]), (n, 2, 1, 1)),
            "initial_state": None, "time_limits_s": np.full(n, 90.0)}
    expert.reset(scenes, info)
    assert expert.arm.tolist() == [1, 0]  # centre bin -> right arm; left-back bin (y=0.31) -> left arm
    kinds = [[expert.types[scenes[i]["objects"][j]["asset_id"]] for j in expert.queue[i]] for i in range(n)]
    for k in kinds:
        assert k == sorted(k, key=lambda t: {"plate": 0, "bowl": 1, "cup": 2}[t])  # plates -> bowls -> cups
    # 090612: red_bowl (left half) and green_cup (midline) are not the right arm's direct picks -> skipped
    assert [scenes[0]["objects"][j]["asset_id"] for j in expert.queue[0]] == ["orange_plate_large"]
    priv = fake_priv(scenes, q)
    out1 = expert.act(0, None, priv)
    assert out1.shape == (n, 14) and np.isfinite(out1).all()
    for i in range(n):
        arm, idle = expert.arm[i], 1 - expert.arm[i]
        if not expert.queue[i]:
            continue
        assert np.abs(out1[i, arm * 7:arm * 7 + 6] - q[i, arm, :6]).max() <= 0.08 + 1e-6  # inside the apply() clamp
        assert np.allclose(out1[i, idle * 7:idle * 7 + 6], q[i, idle, :6])  # idle arm holds its start
        assert 0 <= out1[i, arm * 7 + 6] <= 1
        assert abs(out1[i, arm * 7 + 6] - out1[i, arm * 7 + 6]) == 0
    # deterministic: same state and history -> same targets
    expert.reset(scenes, info)
    out2 = expert.act(0, None, priv)
    np.testing.assert_allclose(out1, out2)


def test_expert_advances_when_the_verdict_passes_and_the_arm_is_back(expert):
    scenes = jam_scenes("090612_356_370bcf92")
    q = np.zeros((1, 2, 8))
    q[:, :, 6:] = -0.0475
    info = {"num_envs": 1, "joint_names": NAMES, "arm_base_pos": BASES[None],
            "joint_limits": np.tile(np.array([[-3.0, 3.0]] * 6 + [[-0.0475, 0]] * 2), (1, 2, 1, 1))}
    expert.reset(scenes, info)
    priv = fake_priv(scenes, q)
    expert.act(0, None, priv)
    plate = scenes[0]["objects"][expert.queue[0][0]]["instance_id"]
    priv["verdict"] = [{"objects": [{"instance_id": plate, "status": "pass"}]}]
    out = expert.act(1, None, priv)  # arm at start, gripper open, verdict pass -> done; nothing left -> hold
    assert expert.current[0] == 1 and expert.log[-1]["result"] == "done"
    assert np.allclose(out[0, 7:13], q[0, 1, :6]) and np.allclose(out[0, :6], q[0, 0, :6])
