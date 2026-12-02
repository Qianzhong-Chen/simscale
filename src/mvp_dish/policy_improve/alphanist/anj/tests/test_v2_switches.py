"""anj_v2 (the 013704 training setting on our assets): config values, the old nearest-arm layout, rest starts, and
success = dish in bin with the hold / open / return / upright rules switched off. anj_v1 behaviour is unchanged."""
import copy
from pathlib import Path
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import ANJ, need, AN_J
from test_env_cpu import BASES, OPEN, FakeArticulation, FakeRigid, FakeSensor
from test_outcome import make_outcome, run

CONFIG_V2 = ANJ / "config" / "anj_v2.yaml"


@pytest.fixture(scope="session")
def config_v2():
    need(AN_J / "assets_assignment_anj_v1.json")
    from anj.assignment import load_config
    return load_config(CONFIG_V2)


def test_v2_config_matches_013704_where_the_assets_allow(config_v2, config):
    env, out, tr = config_v2["env"], config_v2["env"]["outcome"], config_v2["training"]
    assert (env["physics_dt"], env["decimation"], env["joint_delta"], env["gripper_delta"]) == (5e-3, 8, 0.06, 8e-3)
    assert (env["arm_velocity_limit"], env["gripper_velocity_limit"], env["override_actuator_velocity_limits"]) == (
        2.0, 0.2, True)
    assert env["settle_steps"] == 40 and env["arm"] == "nearest" and env["start_mode"] == "rest"
    assert "layout" not in env and "start_pool" not in env
    assert env["randomization"]["plate_xy"] == [[0.44, -0.41], [0.54, 0.41]]
    assert out["orientation_cosine"] == -0.5 and out["dwell_seconds"] == 2.0 and out["containment_geometry"] == "opening"
    assert not any(out[k] for k in ("upright_rule", "require_hold", "early_stop_wide_hold", "require_open",
                                    "require_return"))
    for k in ("release_hold", "arm_speed_limit", "arm_joint_speed_limit", "release_force"):
        assert not out.get(k)  # the base outcome's later rules stay unset
    assert not env.get("placement_action_cost") and not env.get("post_release_speed_cost")
    assert tr["init_checkpoint"] is None and tr["total_updates"] == 100_000
    assert tr["learning_rate_schedule"]["restart_on_curriculum_progress"] is True
    assert config_v2["curriculum"]["bank"].endswith("an_j_v2/reset_bank_anj_v2.pt")
    assert config_v2["env"]["robot_usd"] == config["env"]["robot_usd"]
    assert config_v2["env"]["assets_assignment"] == config["env"]["assets_assignment"]
    assert config_v2["env"]["object_physics"] == config["env"]["object_physics"] == "instrument"
    # anj_v1 keeps its rules
    v1 = config["env"]["outcome"]
    assert v1.get("require_open", True) and v1.get("require_hold", True) and v1.get("upright_rule", True)
    assert config["env"]["arm"] == "bin_side" and config["env"].get("start_mode", "pool") == "pool"


def _layout_inputs(config_v2, obj_id, bin_id, n):
    assets = config_v2["env"]["_assets"]
    o = next(a for a in assets["plates"] if a["id"] == obj_id)
    b = next(a for a in assets["bins"] if a["id"] == bin_id)
    return torch.tensor([o["bounds_m"]] * n), torch.tensor([b["bounds_m"]] * n)


@pytest.mark.parametrize("obj_id,bin_id", [("jade_plate", "gray_bin_sam3d_v2"), ("orange_cup", "blue_crate_sam3d_v2")])
def test_batched_nearest_sampler_follows_the_old_rule_and_distribution(config_v2, obj_id, bin_id):
    from alphanist.layout import sample_layouts
    from anj.layout import sample_layouts_nearest
    cfg = dict(config_v2["env"]["randomization"], table_z=config_v2["env"]["table_z"])
    n = 4000
    ob, bb = _layout_inputs(config_v2, obj_id, bin_id, n)
    new = sample_layouts_nearest(ob, bb, cfg, BASES, generator=torch.Generator().manual_seed(0))
    old = sample_layouts(ob, bb, dict(cfg, max_attempts=100_000), BASES, generator=torch.Generator().manual_seed(1))
    obj, bins, arm = new
    box, bin_box = torch.tensor(cfg["plate_xy"]), torch.tensor(cfg["bin_xy"])
    assert ((obj[:, :2] >= box[0]) & (obj[:, :2] <= box[1])).all()
    assert ((bins[:, :2] >= bin_box[0]) & (bins[:, :2] <= bin_box[1])).all()
    nearest = (obj[:, None, :2] - BASES[None, :, :2]).square().sum(-1).argmin(-1)
    assert torch.equal(arm, nearest)
    half = (ob[:, 1, :2] - ob[:, 0, :2]) / 2 + (bb[:, 1, :2] - bb[:, 0, :2]) / 2
    assert ((obj[:, :2] - bins[:, :2]).abs() > half + cfg["clearance"]).any(-1).all()
    centre = BASES[arm, :2]
    assert ((bins[:, :2] - centre).norm(dim=-1) <= cfg["max_arm_reach_xy"] + 1e-6).all()
    assert torch.allclose(obj[:, 2], cfg["table_z"] - ob[:, 0, 2] + cfg["spawn_clearance"])
    assert torch.allclose(bins[:, 2], cfg["table_z"] - bb[:, 0, 2])
    # same distribution as the old one-candidate loop (independent seeds; ~4 standard errors)
    for a, b in ((new[0][:, :2], old[0][:, :2]), (new[1][:, :2], old[1][:, :2])):
        assert (a.mean(0) - b.mean(0)).abs().max() < 4 * (a.std(0).max() * math.sqrt(2 / n)) + 1e-3
        assert (a.std(0) - b.std(0)).abs().max() < 0.01
    assert abs(new[2].float().mean() - old[2].float().mean()) < 0.05
    forced = sample_layouts_nearest(ob[:200], bb[:200], cfg, BASES, arm_indices=torch.zeros(200, dtype=torch.long))
    assert (forced[2] == 0).all()
    with pytest.raises(RuntimeError):
        sample_layouts_nearest(ob[:4], bb[:4], dict(cfg, bin_xy=[[0.44, -0.01], [0.45, 0.01]],
                                                     plate_xy=[[0.44, -0.01], [0.45, 0.01]]), BASES)


@pytest.fixture()
def env_v2(config_v2, fk, monkeypatch):
    import anj.env as E

    def fake_geometry(asset, count, device, cache=None):
        lo, hi = asset["bounds_m"]
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float32)
        return corners, torch.randn(count, 3) * 0.05
    monkeypatch.setattr(E, "usd_geometry", fake_geometry)
    cfg = copy.deepcopy(config_v2["env"])
    n = 12
    cfg.update(device="cpu", num_envs=n, slot_pair_indices=None)
    assignment = cfg["_assets"]
    e = E.AnJDishEnv.__new__(E.AnJDishEnv)
    e.config, e.device, e.num_envs = cfg, "cpu", n
    e.dt = cfg["physics_dt"] * cfg["decimation"]
    e.max_episode_length = round(cfg["episode_seconds"] / e.dt)
    e.assets, e.bin_assets = assignment["plates"], assignment["bins"]
    e.pairs = torch.tensor(assignment["pairs"])
    e.pair_index = torch.arange(n) % len(assignment["pairs"])
    e.asset_index, e.bin_index = e.pairs[e.pair_index].unbind(-1)
    e.origins = torch.tensor([[2.5 * i, 0.0, 0.0] for i in range(n)])
    e.left, e.right = FakeArticulation(n, fk, BASES[0], e.origins), FakeArticulation(n, fk, BASES[1], e.origins)
    e.plate, e.bin = FakeRigid(n), FakeRigid(n)
    e.support_sensor, e.grip_sensor = FakeSensor(n), FakeSensor(n)
    e.scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: (e.left.step(), e.right.step()))
    e.sim = SimpleNamespace(step=lambda render=False: None)
    e._post_scene_setup(cfg, config_v2["curriculum"], arm_positions=BASES.tolist(), load_bank=False,
                        allow_unprepared=True, sample_observations=True)
    e.robot_body_ids, e.robot_points = list(range(11)), torch.randn(11, 32, 3) * 0.03
    e.num_points = 256 + 256 + 11 * 32
    e.reset()
    return e


def test_v2_ordinary_reset_rest_start_nearest_arm_old_layout(env_v2):
    env = env_v2
    assert env.start_pool is None
    rest = torch.zeros(env.num_envs, 8)
    rest[:, 6:] = OPEN
    for arm in (env.left, env.right):  # both arms (the idle arm too) at the robot default pose
        torch.testing.assert_close(arm.data.joint_pos, rest)
    torch.testing.assert_close(env.start_joint_pos(), torch.zeros(env.num_envs, 6))
    obj = env.plate.state[:, :3] - env.origins
    nearest = (obj[:, None, :2] - BASES[None, :, :2]).square().sum(-1).argmin(-1)
    assert torch.equal(env.arm_index, nearest)
    rnd = env.config["randomization"]
    bins = env.bin.state[:, :3] - env.origins
    assert ((obj[:, :2] >= torch.tensor(rnd["plate_xy"][0])) & (obj[:, :2] <= torch.tensor(rnd["plate_xy"][1]))).all()
    assert ((bins[:, :2] >= torch.tensor(rnd["bin_xy"][0])) & (bins[:, :2] <= torch.tensor(rnd["bin_xy"][1]))).all()
    torch.testing.assert_close(env.bin.state[:, 3:7], torch.tensor([[1.0, 0, 0, 0]]).expand(env.num_envs, -1))
    assert (env.bin_mode == 0).all()
    env.reset(ordinary=True, arm_indices=torch.zeros(env.num_envs, dtype=torch.long))  # SGS asks for an arm
    assert (env.arm_index == 0).all()


def test_v2_step_uses_the_013704_rates(env_v2):
    env = env_v2
    assert env.dt == pytest.approx(0.04) and env.max_episode_length == 750
    before = env.arm.data.joint_pos.clone()
    action = torch.zeros(env.num_envs, 7)
    action[:, 0], action[:, 6] = 20.0, 20.0
    env.step(action)
    moved = env.arm.data.joint_pos - before
    torch.testing.assert_close(moved[:, 0], torch.full((env.num_envs,), 0.06), atol=1e-6, rtol=0)
    torch.testing.assert_close(moved[:, 6], torch.full((env.num_envs,), 0.008), atol=1e-6, rtol=0)


V2_RULES = dict(require_hold=False, early_stop_wide_hold=False, require_open=False, require_return=False,
                upright_rule=False)


def test_v2_success_is_dish_in_bin_without_hold_open_return_or_upright():
    flat = [1.0, 0, 0, 0]
    # wide hold before release, half-open gripper, arm far from its start: all fail anj_v1, all pass v2
    outcome = make_outcome(1, **V2_RULES)
    ok, c = run(outcome, 62, quat=flat, gripper=0.6, arm_offset=0.3, holding_ticks=15, hold_state=0.3)
    assert ok.item() and not c["hold_ok"].item() and not c["opened"].item() and not c["returned"].item()
    assert not outcome.arm_moved.item()  # no early stop on a wide hold
    v1, _ = run(make_outcome(1), 62, quat=flat, gripper=0.6, arm_offset=0.3, holding_ticks=15, hold_state=0.3)
    assert not v1.item()
    # a bowl/cup tilted 50 deg in the bin: v1 needs it upright (cos >= 0.8), v2 only orientation_cosine >= -0.5
    tilted = [math.cos(math.radians(25)), math.sin(math.radians(25)), 0, 0]
    ok, c = run(make_outcome(1, **V2_RULES), 62, quat=tilted, gripper=0.95, arm_offset=0.0, upright=True,
                pos=(0.74, 0.03, 0.85))
    assert ok.item() and c["orientation"].item() and c["inside"].item()
    no_upright_off = {k: v for k, v in V2_RULES.items() if k != "upright_rule"}
    v1_rule, c = run(make_outcome(1, **no_upright_off), 62, quat=tilted, gripper=0.95, arm_offset=0.0, upright=True,
                     pos=(0.74, 0.03, 0.85))
    assert not v1_rule.item() and not c["orientation"].item()
    upside = [0.0, 1.0, 0, 0]
    bad, c = run(make_outcome(1, **V2_RULES), 62, quat=upside, gripper=0.95, arm_offset=0.0)
    assert not bad.item() and not c["orientation"].item()
    # still needs the dish in the bin, released and stable
    out, c = run(make_outcome(1, **V2_RULES), 62, quat=flat, gripper=0.95, arm_offset=0.0, pos=(0.40, 0.03, 0.7517))
    assert not out.item() and not c["inside"].item()
    short, _ = run(make_outcome(1, **V2_RULES), 40, quat=flat, gripper=0.95, arm_offset=0.0)
    assert not short.item()  # under the 2 s dwell at 30 Hz


def test_v2_periodic_eval_runs_train_anj_and_drives_lr_restarts(config_v2, tmp_path, monkeypatch):
    """evaluation.every_updates in anj_v2 uses alphanist/periodic.py with its worker redirected to train_anj.py
    --mode eval (our env); the balanced-bank success rates it returns reach CurriculumCosineLR.observe_evaluation."""
    import copy as _copy
    import json as _json
    import yaml
    import alphanist.periodic as periodic
    from alphanist.learning_rate import make_learning_rate_schedule
    from anj.train_anj import install_anj_eval_workers
    ev = config_v2["evaluation"]
    assert ev["every_updates"] == 5000 and ev["at_end"] is True
    assert ev["periodic"]["distributions"] == ["balanced_bank", "ordinary"]
    assert (ev["periodic"]["num_envs"], ev["periodic"]["trajectories"], ev["periodic"]["action_mode"]) == (
        48, 48, "stochastic")
    assert config_v2["training"]["learning_rate_schedule"]["restart_on_curriculum_progress"] is True
    calls = []

    def fake_worker(command, log_path, **kwargs):  # stands in for console.run_worker (no Isaac)
        calls.append(list(command))
        request = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
        out = Path(request["evaluation"]["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        metrics = {"eval/balanced/episodes/near_grasp": 16, "eval/balanced/success_rate/near_grasp": 0.25,
                   "eval/balanced/episodes/transport_vertical": 16, "eval/balanced/success_rate/transport_vertical": .5}
        (out / "results.json").write_text(_json.dumps(dict(metrics=metrics)))
        return dict(output=str(out))
    monkeypatch.setattr(periodic, "run_worker", fake_worker)
    install_anj_eval_workers()
    install_anj_eval_workers()  # idempotent
    config = _copy.deepcopy(config_v2)
    config["evaluation"]["output_root"] = str(tmp_path / "eval")
    run_dir = tmp_path / "run" / "20261118" / "120000"
    run_dir.mkdir(parents=True)
    schedule = make_learning_rate_schedule(config)
    restart = None
    for updates in (5000, 10000):
        result = periodic.evaluate_training_checkpoint(config, run_dir / f"checkpoint_{updates:09d}.pt", run_dir, updates)
        restart = schedule.observe_evaluation(result["metrics"], updates)
    # Two evaluations; each has a metrics phase plus (videos on by default, the user 2026-11-18) a video phase.
    phases = [Path(c[c.index("--config") + 1]).name for c in calls]
    assert phases.count("metrics_config.yaml") == 2 and phases.count("videos_config.yaml") == 2
    assert all(Path(c[1]) == ANJ / "train_anj.py" for c in calls)
    assert all(c[c.index("--mode") + 1] == "eval" and "--worker" in c for c in calls)
    assert restart is not None and restart["family"] == "near_grasp" and schedule.cycle_start_updates == 10000
