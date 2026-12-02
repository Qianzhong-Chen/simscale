"""AnJDishEnv on CPU with stand-in articulations (FK-driven, instant tracking): resets, starts, layout, the
instrument per-tick limits, observation sizes, outcome wiring, snapshot/restore and a bank built from snapshots.
Isaac-only parts (scene build, materials, surface sampling) are covered by the GPU smoke."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import need, AN_J

NAMES = [f"joint{i}" for i in range(1, 7)] + ["left_finger", "right_finger"]
OPEN = -0.0475
BASES = torch.tensor([[0.2525, 0.305, 0.76], [0.2525, -0.305, 0.76]])


class FakeArticulation:
    def __init__(self, n, fk, base, origins):
        self.fk, self.base, self.origins = fk, base, origins
        self.joint_names, self.body_names, self.is_fixed_base = list(NAMES), list(fk.bodies), True
        q = torch.zeros(n, 8)
        q[:, 6:] = OPEN
        limits = torch.tensor([[-2.6, 3.05], [0, 3.66], [0, 3.66], [-1.57, 1.57], [-1.57, 1.57], [-2.09, 2.09],
                               [OPEN, 0], [OPEN, 0]])
        self.data = SimpleNamespace(joint_pos=q, joint_vel=torch.zeros(n, 8), default_joint_pos=q.clone(),
                                    joint_pos_limits=limits.expand(n, -1, -1).clone(), applied_torque=torch.zeros(n, 8))
        self.target = q.clone()
        self._update()

    def _update(self):
        pose = torch.tensor(self.fk.body_poses(self.data.joint_pos.double().numpy(), NAMES, self.body_names,
                                               base_pos=self.base.numpy()), dtype=torch.float32)
        pose[..., :3] += self.origins[:, None]
        self.data.body_pose_w = pose
        self.data.body_state_w = torch.cat((pose, torch.zeros(*pose.shape[:-1], 6)), -1)

    def write_joint_state_to_sim(self, q, qd, env_ids=None):
        self.data.joint_pos[env_ids] = q
        self.data.joint_vel[env_ids] = qd
        self._update()

    def set_joint_position_target(self, target, env_ids=None):
        self.target[slice(None) if env_ids is None else env_ids] = target

    def reset(self, ids=None):
        pass

    def step(self):
        self.data.joint_pos = self.target.clone()
        self._update()


class FakeRigid:
    def __init__(self, n):
        self.state = torch.zeros(n, 13)
        self.state[:, 3] = 1

    @property
    def data(self):
        s = self.state
        return SimpleNamespace(root_state_w=s, root_pos_w=s[:, :3], root_quat_w=s[:, 3:7])

    def write_root_state_to_sim(self, state, env_ids=None):
        self.state[env_ids] = state

    def reset(self, ids=None):
        pass


class FakeSensor:
    def __init__(self, n):
        self.data = SimpleNamespace(force_matrix_w=torch.zeros(n, 1, 1, 3))

    def reset(self, ids=None):
        pass


@pytest.fixture()
def env(config, fk, monkeypatch):
    import anj.env as E

    def fake_geometry(asset, count, device, cache=None):
        lo, hi = asset["bounds_m"]
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float32)
        return corners, torch.randn(count, 3) * 0.05
    monkeypatch.setattr(E, "usd_geometry", fake_geometry)
    cfg = copy.deepcopy(config["env"])
    n = 12
    cfg.update(device="cpu", num_envs=n, slot_pair_indices=None)
    assignment = cfg["_assets"]
    e = E.AnJDishEnv.__new__(E.AnJDishEnv)
    e.config, e.device, e.num_envs = cfg, "cpu", n
    e.dt = cfg["physics_dt"] * cfg["decimation"]
    e.max_episode_length = round(cfg["episode_seconds"] / e.dt)
    e.assets, e.bin_assets = assignment["plates"], assignment["bins"]
    e.pairs = torch.tensor(assignment["pairs"])
    from anj.assignment import slot_pair_indices
    e.pair_index = torch.tensor(slot_pair_indices(n, assignment["pairs"], assignment["jam_objects"], 2 / 3))
    e.asset_index, e.bin_index = e.pairs[e.pair_index].unbind(-1)
    e.origins = torch.tensor([[2.5 * i, 0.0, 0.0] for i in range(n)])
    e.left, e.right = FakeArticulation(n, fk, BASES[0], e.origins), FakeArticulation(n, fk, BASES[1], e.origins)
    e.plate, e.bin = FakeRigid(n), FakeRigid(n)
    e.support_sensor, e.grip_sensor = FakeSensor(n), FakeSensor(n)
    e.scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: (e.left.step(), e.right.step()))
    e.sim = SimpleNamespace(step=lambda render=False: None)
    e._post_scene_setup(cfg, config["curriculum"], arm_positions=BASES.tolist(), load_bank=False,
                        allow_unprepared=True, sample_observations=True)
    e.robot_body_ids, e.robot_points = list(range(11)), torch.randn(11, 32, 3) * 0.03
    e.num_points = 256 + 256 + 11 * 32
    e.reset()
    return e


def test_ordinary_reset_uses_real_starts_bin_side_arm_and_yawed_bins(env):
    from anj.start_pool import StartPool
    pool = StartPool(need(AN_J / "start_pool_v1.npz"))
    for side, arm in enumerate((env.left, env.right)):
        q6 = arm.data.joint_pos[:, :6].numpy()
        match = np.abs(q6[:, None] - pool.joint_pos[None, :, side]).max(-1).min(-1)
        assert (match < 1e-5).all()  # both arms at a real first frame (the idle arm too, not zero)
    assert torch.allclose(env.left.data.joint_pos[:, 6:], torch.full((env.num_envs, 2), OPEN))
    names = list(env.config["layout"]["bin_modes"])
    expected = torch.tensor([env.config["layout"]["bin_modes"][names[m]]["arm"] for m in env.bin_mode.tolist()])
    assert torch.equal(env.arm_index, expected)
    obj = env.plate.state[:, :3] - env.origins
    sign = torch.where(env.arm_index == 0, 1., -1.)
    assert (sign * obj[:, 1] > 0.09).all()
    yaw = 2 * torch.atan2(env.bin.state[:, 6], env.bin.state[:, 3])
    assert (yaw.abs() <= 0.075 + 1e-6).all() and (yaw.abs() > 0).any()
    torch.testing.assert_close(env.start_joint_pos(), env.arm.data.joint_pos[:, :6])


def test_step_applies_the_instrument_per_tick_limits(env):
    obs = env.get_observations()
    assert obs["point_cloud"].shape == (env.num_envs, 864, 3) and obs["proprio"].shape == (env.num_envs, 30)
    before = env.arm.data.joint_pos.clone()
    idle_before = env.other_arm.data.joint_pos.clone()
    action = torch.zeros(env.num_envs, 7)
    action[:, 0], action[:, 1], action[:, 6] = 20.0, -20.0, 20.0  # +gripper command closes (finger toward 0)
    obs, reward, done, info = env.step(action)
    moved = env.arm.data.joint_pos - before
    torch.testing.assert_close(moved[:, 0], torch.full((env.num_envs,), 0.08), atol=1e-6, rtol=0)  # +0.08 rad/tick
    assert (moved[:, 1] >= -0.08 - 1e-6).all()
    torch.testing.assert_close(moved[:, 6], torch.full((env.num_envs,), 0.005), atol=1e-6, rtol=0)  # 5 mm/tick
    torch.testing.assert_close(env.other_arm.data.joint_pos, idle_before)  # idle arm holds its start
    assert torch.isfinite(reward).all() and not done.any()
    assert set(info["checks"]) >= {"inside", "hold_ok", "opened", "returned", "orientation"}
    assert env.dt == pytest.approx(1 / 30) and env.max_episode_length == 900


def test_snapshot_restore_and_a_bank_from_snapshots(env):
    from alphanist.curriculum import REACH_FAMILIES, ResetBank
    from alphanist.paired_sampler import PairedSuccessGuidedSampler
    env.families = REACH_FAMILIES
    snaps = [env.snapshot(i) for i in range(5)]
    start = env.start_q.clone()
    env.step(torch.full((env.num_envs, 7), 5.0))
    env.restore(snaps[0])
    torch.testing.assert_close(env.arm.data.joint_pos, snaps[0]["joint_pos"])
    torch.testing.assert_close(env.start_q, start)
    idle = start[torch.arange(env.num_envs), 1 - env.arm_index]
    torch.testing.assert_close(env.other_arm.data.joint_pos, idle)
    tensors = {k: torch.cat([s[k] for s in snaps]) for k in snaps[0]}
    metadata = dict(anj_format="anj_bank_v1", dish_ids=env.config["dish_ids"], bin_ids=env.config["bin_ids"],
                    pairs=env.config["_assets"]["pairs"], families=list(REACH_FAMILIES), procedural_families=["ordinary"],
                    nearest_pickup_arm=False)
    bank = ResetBank(dict(format="alphanist_dish_reset_v2", metadata=metadata, tensors=tensors), require_all=False)
    env.bank = bank
    env.sampler = PairedSuccessGuidedSampler(bank, env.pair_index, history=10, floor=1e-4, uniform_mix=.2,
                                             success_offset=.05, success_estimator="hierarchical")
    env.force_ordinary = False
    env.reset()  # SGS draws cached starts or procedural ordinary layouts per slot
    assert (env.bank_entries >= 0).all()
    obs, reward, done, info = env.step(torch.zeros(env.num_envs, 7))
    assert torch.isfinite(obs["proprio"]).all()


def test_outcome_wiring_reports_gripper_state_like_the_instrument(env):
    for arm in (env.left, env.right):
        arm.data.joint_pos[:, 6] = OPEN * 0.1  # instrument state = clip(q[left_finger] / OPEN, 0, 1)
    torch.testing.assert_close(env.gripper_state(), torch.full((env.num_envs,), 0.1))
    success, checks = env.check_outcome()
    assert not success.any() and not checks["inside"].any()  # objects start on the table, outside the bin


def test_bank_preparation_plans_demo_grasps_for_the_reset_layouts(env):
    """prepare.plan_grasps on fresh layouts: an IK-feasible rim pinch (cups: one finger inside) for most slots."""
    from anj import grasps
    from anj.prepare import plan_grasps, preparation_signature
    rng = np.random.default_rng(0)
    plans = plan_grasps(env, rng, candidates=6, cfg={"grasp_modes": {"plate": ["radial"], "bowl": ["side"],
                                                                          "cup": ["side"]}})
    assert sum(not p.get("failed") for p in plans) >= 0.75 * env.num_envs
    for slot, plan in enumerate(plans):
        if plan.get("failed"):
            continue
        assert plan["mode"] == ("radial" if plan["kind"] == "plate" else "side")
        asset = env.assets[int(env.asset_index[slot])]
        assert plan["kind"] == asset["type"] and plan["arm"] == int(env.arm_index[slot])
        assert 48 <= plan["pitch_deg"] <= 53
        lo, hi = grasps.LIFT_M[plan["kind"]]
        assert lo <= plan["lift"] <= hi
    cfg = {"env": dict(env.config), "curriculum": {"bank": "x"}}
    assert preparation_signature(cfg) == preparation_signature(cfg)


def test_plan_joints_solves_fk_targets_from_the_current_pose(env, fk):
    """prepare.plan_joints: numpy IK per slot, env-frame bookkeeping (origins, arm bases) and the ok mask."""
    from anj import grasps
    from anj.prepare import plan_joints, quat_to_matrix
    rng = np.random.default_rng(1)
    q_now = env.arm.data.joint_pos[:, :6].clone()
    goal = q_now + torch.tensor(rng.uniform(-0.15, 0.15, q_now.shape), dtype=torch.float32)
    q8 = torch.cat((goal, torch.full((len(goal), 2), OPEN)), -1).double().numpy()
    frames = fk.body_frames(q8, NAMES)["link_6"]
    base = BASES[env.arm_index].double().numpy()
    targets = torch.tensor(frames[:, :3, :3] @ grasps.PAD + frames[:, :3, 3] + base, dtype=torch.float32) + env.origins
    rotations = torch.tensor(frames[:, :3, :3], dtype=torch.float32)
    q, ok = plan_joints(env, targets, rotations)
    assert ok.all()
    q8 = torch.cat((q, torch.full((len(q), 2), OPEN)), -1).double().numpy()
    got = fk.body_frames(q8, NAMES)["link_6"]
    reached = got[:, :3, :3] @ grasps.PAD + got[:, :3, 3] + base
    assert np.abs(reached - (targets - env.origins).double().numpy()).max() < 0.015
    far = targets + torch.tensor([0, 0, 2.0])
    _, ok_far = plan_joints(env, far, rotations)
    assert not ok_far.any()
