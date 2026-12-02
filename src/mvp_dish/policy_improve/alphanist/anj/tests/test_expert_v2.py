"""AnJExpert with an anj_v2 checkpoint (the 013704 setting): nearest arm, 25 Hz -> 30 Hz rate scaling, progress in
training ticks, verdict-only done rule."""
import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import ANJ, WARM, need
from test_obs_expert import BASES, NAMES, fake_priv, jam_scenes

LIMITS = np.array([[-2.6, 3.05], [0, 3.66], [0, 3.66], [-1.57, 1.57], [-1.57, 1.57], [-2.09, 2.09],
                   [-0.0475, 0], [-0.0475, 0]])


@pytest.fixture()
def expert_v2(tmp_path, fk, monkeypatch):
    need(WARM)
    from anj.anj_expert import AnJExpert
    from anj.assignment import load_config
    from anj.env import robot_cloud_cache_path
    cfg = copy.deepcopy(load_config(ANJ / "config" / "anj_v2.yaml"))
    cfg["env"].pop("_assets")
    data = torch.load(WARM, map_location="cpu", weights_only=False)  # same actor architecture as v2
    torch.save({"format": "alphanist_dish_ppo_v1", "config": cfg, "actor_state_dict": data["actor_state_dict"]},
               tmp_path / "v2.pt")
    cache = tmp_path / "cache"
    cache.mkdir()
    torch.save({"robot_points": torch.randn(11, 32, 3, generator=torch.Generator().manual_seed(0)) * .03,
                "robot_body_ids": torch.arange(11), "body_names": fk.bodies, "joint_names": NAMES,
                "robot_sha256": "test", "link6_com_b": torch.tensor([0.0, -0.02, 0.05])},
               robot_cloud_cache_path(cache, hashlib.sha256(Path(cfg["env"]["robot_usd"]).read_bytes()).hexdigest(), 32))
    monkeypatch.setattr(AnJExpert, "surface_points",
                        lambda self, row, count: torch.ones(count, 3) * (0.01 * (hash(row["id"]) % 7)))
    return AnJExpert(checkpoint=str(tmp_path / "v2.pt"), geometry_cache=str(cache))


def info_for(n):
    return {"num_envs": n, "joint_names": NAMES, "arm_base_pos": np.tile(BASES, (n, 1, 1)),
            "joint_limits": np.tile(LIMITS, (n, 2, 1, 1))}


def test_v2_expert_nearest_arm_and_25hz_rates(expert_v2):
    from anj.anj_expert import train_ticks
    e = expert_v2
    assert e.arm_mode == "nearest" and e.rate == pytest.approx(25 / 30)
    assert e.joint_delta == pytest.approx(0.06 * 25 / 30) and e.gripper_delta == pytest.approx(8e-3 * 25 / 30)
    assert (e.max_len, e.window) == (750, 51) and not e.require_open and not e.require_return
    # 084139: dark_tumbler right of the midline -> right arm; 083229: green_bowl -> by its own position
    scenes = jam_scenes("084139_204_7aea37c0", "083229_133_85abe155")
    n = len(scenes)
    e.reset(scenes, info_for(n))
    for i, s in enumerate(scenes):
        xy = np.array(s["objects"][e.queue[i][0]]["position_m"][:2])
        assert e.arm[i] == int(np.argmin(np.linalg.norm(BASES[:, :2] - xy, axis=1)))
    q = np.zeros((n, 2, 8))
    q[:, :, 6:] = -0.0475 * 0.5
    out = e.act(0, None, fake_priv(scenes, q))
    for i in range(n):
        arm, idle = e.arm[i], 1 - e.arm[i]
        assert np.abs(out[i, arm * 7:arm * 7 + 6] - q[i, arm, :6]).max() <= 0.05 + 1e-6  # 0.06 rad * 25/30
        assert abs(out[i, arm * 7 + 6] * -0.0475 - q[i, arm, 6]) <= 8e-3 * 25 / 30 + 1e-6
        assert np.allclose(out[i, idle * 7:idle * 7 + 6], q[i, idle, :6]) and out[i, idle * 7 + 6] == pytest.approx(.5)
    # progress in training ticks: 30 recorder ticks = 25 training ticks; capped at the 750-tick horizon
    np.testing.assert_allclose(train_ticks([0, 30, 1200], e.rate, e.max_len), [0, 25, 750])


def test_v2_expert_done_on_verdict_alone(expert_v2):
    e = expert_v2
    scenes = jam_scenes("084139_204_7aea37c0")
    e.reset(scenes, info_for(1))
    q = np.zeros((1, 2, 8))
    q[:, :, 6:] = -0.0475 * 0.2  # gripper nearly closed, arm away from its start: v2 needs neither
    priv = fake_priv(scenes, q)
    e.act(0, None, priv)
    q2 = q.copy()
    q2[0, e.arm[0], :6] += 0.5
    priv = fake_priv(scenes, q2)
    priv["verdict"] = [{"objects": [{"instance_id": scenes[0]["objects"][0]["instance_id"], "status": "pass"}]}]
    e.act(1, None, priv)
    assert e.current[0] == 1 and e.log[-1]["result"] == "done"
