"""Assignment, fit checks, 2/3 jam slot allocation, config loading and warm-start shape compatibility."""
import json
from collections import Counter

import pytest

from conftest import AN_J, CONFIG, WARM, need


def test_catalog_has_30_objects_two_v2_bins_and_instrument_physics():
    from anj.catalog import GENERIC_IDS, JAM_IDS, tuned_physics
    rows = json.loads(need(AN_J / "catalog_anj_v1.json").read_text())["assets"]
    objects = [r for r in rows if r["kind"] == "object"]
    bins = [r for r in rows if r["kind"] == "bin"]
    assert [r["id"] for r in objects] == list(JAM_IDS) + list(GENERIC_IDS)
    assert {r["id"] for r in bins} == {"gray_bin_sam3d_v2", "blue_crate_sam3d_v2"}
    assert Counter(r["type"] for r in objects) == {"plate": 14, "bowl": 7, "cup": 9}
    assert sum(r["set"] == "jam" for r in objects) == 13
    for row in rows:
        assert not row["usd"].startswith("/"), "catalog paths are relative to the asset root"
    for b in bins:
        op = b["opening"]
        assert op["rim_z_m"] > op["floor_z_m"] > 0 and set(op["inner_half_m"]) == {"+x", "-x", "+y", "-y"}
    # jam scene 083126 navy_plate physics (reset_scenes_sam3d_bins): mass 0.17685, mu 0.88 / 0.58
    navy = next(r for r in objects if r["id"] == "navy_plate")
    assert navy["physics"]["mass_kg"] == pytest.approx(0.17684785132166558)
    assert (navy["physics"]["static_friction"], navy["physics"]["dynamic_friction"]) == pytest.approx((0.88, 0.58))
    assert tuned_physics(1.0, 0.9, 0.9)["static_friction"] == 1.2  # cap
    assert tuned_physics(1.0, 0.9, 0.9)["dynamic_friction"] == pytest.approx(1.0)


def test_assignment_60_pairs_with_1cm_margin_and_type_aware_fits():
    from anj.assignment import read_assignment_anj
    a = read_assignment_anj(need(AN_J / "assets_assignment_anj_v1.json"), 0.01)
    assert len(a["plates"]) == 30 and len(a["bins"]) == 2 and len(a["pairs"]) == 60 and not a["excluded_flat_pairs"]
    checks = a["pair_checks"]
    assert all(v["flat_fit_outer"] for v in checks.values())  # the old rule passes everything
    lean_only = sorted(k for k, v in checks.items() if not v["fit_opening"])
    assert lean_only == ["charcoal_plate|blue_crate_sam3d_v2", "jade_plate|blue_crate_sam3d_v2"]
    for key in lean_only:
        assert checks[key]["lean_fit_opening"] and checks[key]["compatible"]
    for key, v in checks.items():  # bowls and cups need the upright footprint inside the opening
        if not key.split("|")[0].endswith("plate") and "platter" not in key and "saucer" not in key:
            assert v["fit_opening"], key
    assert a["object_types"].count("cup") == 9 and sum(a["jam_objects"]) == 13


def test_pair_checks_reject_an_oversized_bowl():
    from anj.assignment import pair_checks
    opening = {"rim_z_m": .1, "floor_z_m": .005, "outer_half_xy_m": [.15, .2],
               "inner_half_m": {s: [.13, .135] for s in ("+x", "-x", "+y", "-y")}}
    bin_row = {"bounds_m": [[-.15, -.2, 0], [.15, .2, .1]], "opening": opening}
    bowl = {"type": "bowl", "class": "bowls", "bounds_m": [[-.13, -.13, 0], [.13, .13, .06]]}
    result = pair_checks(bowl, bin_row, .01)
    assert result["flat_fit_outer"] and not result["fit_opening"] and not result["compatible"]
    plate = dict(bowl, type="plate", class_="dishes", bounds_m=[[-.13, -.13, 0], [.13, .13, .02]])
    assert pair_checks(plate, bin_row, .01)["lean_fit_opening"] is False  # 0.26 > inner y 0.25 after margins


@pytest.mark.parametrize("num_envs", [6, 64, 4096])
def test_slot_allocation_gives_two_thirds_jam(num_envs):
    from anj.assignment import read_assignment_anj, slot_pair_indices
    a = read_assignment_anj(need(AN_J / "assets_assignment_anj_v1.json"), 0.01)
    slots = slot_pair_indices(num_envs, a["pairs"], a["jam_objects"], 2 / 3)
    jam = sum(a["jam_objects"][a["pairs"][p][0]] for p in slots)
    assert len(slots) == num_envs and abs(jam - round(2 / 3 * num_envs)) <= 1
    if num_envs >= 120:
        assert set(slots) == set(range(60))  # every pair has slots
    head = slots[:6]
    assert 0 < sum(a["jam_objects"][a["pairs"][p][0]] for p in head) < 6  # interleaved


def test_config_loads_with_instrument_values(config):
    env = config["env"]
    assert env["physics_dt"] == pytest.approx(1 / 240) and env["decimation"] == 8
    assert env["physics_dt"] * env["decimation"] == pytest.approx(1 / 30)
    assert env["joint_delta"] == 0.08 and env["gripper_delta"] == 0.005
    assert env["robot_usd"].endswith("yam_xdof_crankshaft_serrated_collision_v2.usd")
    assert (env["pad_static_friction"], env["pad_dynamic_friction"]) == (1.6, 1.3)
    assert env["table_z"] == 0.7517 and env["arm"] == "bin_side"
    assert "${" not in json.dumps({k: v for k, v in env.items() if k != "_assets"}, default=str)
    assert not any(str(v).startswith("/home/") for v in (env["robot_usd"], env["start_pool"], env["geometry_cache"]))


def test_robot_usd_has_11_mesh_links_so_obs_is_864_points(config):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(need(config["env"]["robot_usd"]).as_posix())
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    with_mesh = [b.GetName() for b in bodies if any(q.GetTypeName() == "Mesh" for q in Usd.PrimRange(b))]
    assert len(with_mesh) == config["env"]["robot_links_with_mesh"] == 11
    pts = config["env"]["points"]
    assert pts["dish"] + pts["bin"] + 11 * pts["robot_per_link"] == 864


def test_warm_start_checkpoint_loads_strictly(config):
    need(WARM)
    from anj.train_anj import warm_start_report
    report = warm_start_report(config)
    assert report["actor_loaded"] and report["critic_loaded"]
    assert report["num_points"] == 864 and report["proprio_dim"] == 30


def test_wandb_mode_override_defaults_to_the_config(config):
    import copy
    from anj.train_anj import apply_wandb_mode, build_parser
    assert config["wandb"]["mode"] == "offline"
    args = build_parser().parse_args([])
    assert args.wandb_mode is None and apply_wandb_mode(copy.deepcopy(config), None)["wandb"]["mode"] == "offline"
    args = build_parser().parse_args(["--wandb-mode", "online"])
    assert apply_wandb_mode(copy.deepcopy(config), args.wandb_mode)["wandb"]["mode"] == "online"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--wandb-mode", "cloud"])
