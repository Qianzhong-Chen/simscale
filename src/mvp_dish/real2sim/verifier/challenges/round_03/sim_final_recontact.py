"""Isaac final-state challenge for a stale per-object gripper-clear flag.

The bowl starts supported by the bin with two gripper-finger proxies clear of
it. After the old release check is sampled, the fingers return to the rim.
There is no arm trajectory because the challenged predicate concerns the final
state, not how the fingers got there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sensors.contact_sensor import ContactSensor, ContactSensorCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

REAL2SIM = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REAL2SIM))
from verifier.outcome import verify_report  # noqa: E402
from scripts.ik_policy_validation import projected_bounds_containment  # noqa: E402

TABLE_Z = 0.7517
BIN_XY = (0.65, 0.12)
ASSET = "wood_small_floral_bowl"
DT = 1 / 120


def main() -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ab = REAL2SIM / "ab_test/team_b"
    assets = {row["name"]: row for row in json.loads((ab / "assets/registry.json").read_text())["assets"]}
    bins = {row["id"]: row for row in json.loads((ab / "bins/registry.json").read_text())["assets"]}
    asset = assets[ASSET]
    bin_asset = bins["source_bin_02_white_deep_tub"]
    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
    sim_utils.DomeLightCfg(intensity=1800, color=(1, .98, .95)).func("/World/Light", sim_utils.DomeLightCfg(intensity=1800, color=(1, .98, .95)))
    tabletop = sim_utils.CuboidCfg(
        size=(1.5, 1.0, .04),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.46, .44, .41), roughness=.8),
    )
    tabletop.func("/World/Tabletop", tabletop, translation=(.65, .12, TABLE_Z - .02))
    bin_cfg = sim_utils.UsdFileCfg(usd_path=bin_asset["usd"])
    bin_cfg.func("/World/Bin", bin_cfg, translation=(*BIN_XY, TABLE_Z))
    bowl = RigidObject(RigidObjectCfg(
        prim_path="/World/Bowl",
        spawn=sim_utils.UsdFileCfg(usd_path=asset["usd"], activate_contact_sensors=True),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BIN_XY, TABLE_Z + .015)),
    ))
    # Two opposing YAM-scale finger proxies close around the bowl exterior.
    # The fingers are static contact geometry: no robot arm is needed to test
    # whether final finger/object contact invalidates a stale release flag.
    finger_cfg = sim_utils.CuboidCfg(
        size=(.009, .020, .028),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.025, .025, .025), roughness=.65),
    )
    finger_z = TABLE_Z + .046
    far_x = (BIN_XY[0] - .14, BIN_XY[0] + .14)
    final_x = (BIN_XY[0] - .04585, BIN_XY[0] + .04585)
    finger_paths = ("/World/InnerFinger", "/World/OuterFinger")
    fingers = [RigidObject(RigidObjectCfg(
        prim_path=path,
        spawn=finger_cfg,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, BIN_XY[1], finger_z)),
    )) for path, x in zip(finger_paths, far_x)]
    bowl_contacts = ContactSensor(ContactSensorCfg(
        prim_path="/World/Bowl", update_period=0.0,
        filter_prim_paths_expr=list(finger_paths),
    ))
    camera = Camera(CameraCfg(
        prim_path="/World/ChallengeCamera", update_period=0,
        height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=22, horizontal_aperture=20.955),
    ))
    sim.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[1.05, -.43, 1.30]], device=sim.device),
        torch.tensor([[.65, .12, .79]], device=sim.device),
    )

    def step(n: int) -> None:
        for _ in range(n):
            bowl.write_data_to_sim()
            for finger in fingers:
                finger.write_data_to_sim()
            sim.step()
            bowl.update(DT)
            for finger in fingers:
                finger.update(DT)
            bowl_contacts.update(DT)

    step(180)
    camera.update(DT)
    before_rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
    cv2.imwrite(str(output / "before_recontact.png"), cv2.cvtColor(before_rgb, cv2.COLOR_RGB2BGR))
    initial_bowl = bowl.data.root_pos_w[0].cpu().numpy().copy()
    prior_finger_clearance_m = min(abs(x - initial_bowl[0]) for x in far_x) - .0045 - .0414
    if prior_finger_clearance_m <= .02:
        raise RuntimeError("initial fingers are not demonstrably clear")
    # Later re-contact: move the two kinematic finger colliders and run the
    # simulator again. The sampled earlier clearance stays true in the report.
    for progress in range(1, 121):
        alpha = progress / 120
        for finger, start_x, target_x in zip(fingers, far_x, final_x):
            x = start_x + alpha * (target_x - start_x)
            finger.write_root_pose_to_sim(torch.tensor(
                [[x, BIN_XY[1], finger_z, 1, 0, 0, 0]], device=sim.device))
        step(1)
    dwell_samples = []
    contact_samples = []
    video = output / "final_recontact.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {video}")
    for tick in range(360):
        step(1)
        if tick >= 119 and (tick - 119) % 12 == 0:
            dwell_samples.append((bowl.data.root_pos_w[0].cpu().numpy().copy(),
                                  float(torch.linalg.norm(bowl.data.root_lin_vel_w[0]).item())))
            contact_samples.append(torch.linalg.norm(
                bowl_contacts.data.force_matrix_w[0, 0], dim=-1).cpu().tolist())
        if tick >= 120 and tick % 10 == 0:
            camera.update(DT)
            frame_rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
            writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    writer.release()
    camera.update(DT)
    rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
    cv2.imwrite(str(output / "final_recontact.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    pos = bowl.data.root_pos_w[0].cpu().numpy().copy()
    quat = bowl.data.root_quat_w[0].cpu().numpy().copy()
    speed = float(torch.linalg.norm(bowl.data.root_lin_vel_w[0]).item())
    dwell_motion = max(float(np.linalg.norm(sample[0] - dwell_samples[0][0]))
                       for sample in dwell_samples)
    dwell_speed = max(sample[1] for sample in dwell_samples)
    dwell_observed_s = (len(dwell_samples) - 1) * 12 * DT
    dwell_stable = dwell_motion < .02 and dwell_speed < .1
    # These are measured scene facts; they are intentionally kept separate from
    # the old verifier input, whose schema has no episode-final contact field.
    rim_radius = float(asset["bounds_m"][1][0])
    finger_radial_positions = [abs(x - pos[0]) for x in final_x]
    final_gripper_at_rim = (all(abs(distance - rim_radius) < .009
                                for distance in finger_radial_positions) and
                            abs(pos[1] - BIN_XY[1]) < .01)
    finger_contact_forces = (torch.linalg.norm(
        bowl_contacts.data.force_matrix_w[0, 0], dim=-1).cpu().tolist()
        if bowl_contacts.data.force_matrix_w is not None else None)
    minimum_dwell_contact_forces = [min(sample[index] for sample in contact_samples)
                                    for index in range(2)]
    containment = projected_bounds_containment(pos, quat, asset["bounds_m"],
                                                BIN_XY, bin_asset["outer_dimensions_m"])
    bottom_height = float(pos[2] - TABLE_Z)
    report = {
        "video": str(video),
        "requested_assets": [ASSET],
        "objects": [{"asset": ASSET, "instance_id": ASSET,
                     "functional_up_axis_local": [0, 0, 1],
                     "gripper_clear_after_release": bool(prior_finger_clearance_m > .02)}],
        "final_checks": {ASSET: {"projected_bounds_containment": containment,
                                   "dwell_2s_stable": bool(dwell_stable)}},
        "final_object_quaternions_wxyz": {ASSET: quat.tolist()},
    }
    scene = {
        "simulator": "Isaac Sim / Isaac Lab",
        "asset_usd": asset["usd"], "bin_usd": bin_asset["usd"],
        "prior_finger_clearance_m": float(prior_finger_clearance_m),
        "final_bowl_position_m": pos.tolist(),
        "final_bowl_quaternion_wxyz": quat.tolist(),
        "final_bowl_speed_m_s": speed,
        "dwell_observed_s": dwell_observed_s,
        "dwell_2s_max_displacement_m": dwell_motion,
        "dwell_2s_max_speed_m_s": dwell_speed,
        "final_bowl_bottom_above_nominal_bin_base_m": bottom_height,
        "final_finger_radial_positions_m": finger_radial_positions,
        "sim_final_finger_positions_m": [finger.data.root_pos_w[0].cpu().tolist()
                                          for finger in fingers],
        "final_fingers_bracket_rim": bool(final_gripper_at_rim),
        "final_bowl_finger_contact_forces_n": finger_contact_forces,
        "minimum_2s_bowl_finger_contact_forces_n": minimum_dwell_contact_forces,
        "projected_bounds_containment": containment,
    }
    # The bowl rests in the bin. Finger contact alone does not prove that the
    # gripper holds it, so this scene is exploratory rather than a false pass.
    review = {ASSET: {"support": "yes", "evidence": "Isaac final-state scene: bowl rests in bin"}}
    outcome = verify_report(report, review)
    (output / "scene_measurements.json").write_text(json.dumps(scene, indent=2) + "\n")
    (output / "verifier_input.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "visual_review.json").write_text(json.dumps(review, indent=2) + "\n")
    (output / "verifier_output.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(json.dumps({"scene": scene, "verifier_status": outcome["status"]}, indent=2), flush=True)
    if args.batch_exit:
        os._exit(0)
    app.close()


if __name__ == "__main__":
    main()
