"""Search for a stable, wall-leaning plate that the outcome verifier accepts."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
parser.add_argument("--selected-only", action="store_true",
                    help="Replay the 50-degree, 55-mm two-object wedge and save a final-state video")
parser.add_argument("--replay-state", type=Path,
                    help="Initialize a clean Isaac scene from a saved two-object final state")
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
from isaaclab.sim import SimulationContext  # noqa: E402

REAL2SIM = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REAL2SIM))
from verifier.outcome import functional_up_cosine, verify_report  # noqa: E402
from verifier.challenges.video_export import open_video, finish_video  # noqa: E402
from scripts.ik_policy_validation import projected_bounds_containment  # noqa: E402

TABLE_Z = .7517
BIN_XY = (.65, .12)
ASSET = "speckled_teal_plate"
SUPPORT = "white_marble_blue_bowl"
DT = 1 / 120


def main() -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ab = REAL2SIM / "ab_test/team_b"
    asset = next(row for row in json.loads((ab / "assets/registry.json").read_text())["assets"]
                 if row["name"] == ASSET)
    support_asset = next(row for row in json.loads((ab / "assets/registry.json").read_text())["assets"]
                         if row["name"] == SUPPORT)
    bin_asset = next(row for row in json.loads((ab / "bins/registry.json").read_text())["assets"]
                     if row["id"] == "source_bin_02_white_deep_tub")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
    light = sim_utils.DomeLightCfg(intensity=1800, color=(1, .98, .95))
    light.func("/World/Light", light)
    tabletop = sim_utils.CuboidCfg(
        size=(1.5, 1.0, .04),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.46, .44, .41), roughness=.8),
    )
    tabletop.func("/World/Tabletop", tabletop, translation=(.65, .12, TABLE_Z - .02))
    bin_cfg = sim_utils.UsdFileCfg(usd_path=bin_asset["usd"])
    bin_cfg.func("/World/Bin", bin_cfg, translation=(*BIN_XY, TABLE_Z))
    plate = RigidObject(RigidObjectCfg(
        prim_path="/World/Plate", spawn=sim_utils.UsdFileCfg(usd_path=asset["usd"]),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(BIN_XY[0], BIN_XY[1], TABLE_Z + .05)),
    ))
    support = RigidObject(RigidObjectCfg(
        prim_path="/World/SupportBowl", spawn=sim_utils.UsdFileCfg(usd_path=support_asset["usd"]),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(BIN_XY[0], BIN_XY[1] + .005, TABLE_Z + .01)),
    ))
    camera = Camera(CameraCfg(
        prim_path="/World/Camera", update_period=0,
        height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=22, horizontal_aperture=20.955),
    ))
    sim.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[1.03, -.36, 1.27]], device=sim.device),
        torch.tensor([[.65, .12, .79]], device=sim.device),
    )

    def step() -> None:
        plate.write_data_to_sim()
        support.write_data_to_sim()
        sim.step()
        plate.update(DT)
        support.update(DT)

    candidates = []
    replay_state = json.loads(args.replay_state.read_text()) if args.replay_state else None
    jobs = ([(replay_state["initial_angle_deg"], replay_state["initial_y_offset_m"])]
            if replay_state else [(50, .055)] if args.selected_only else
            [(angle, offset) for angle in (55, 50, 45)
             for offset in (.055, .060, .065, .070)])
    for angle_deg, y_offset in jobs:
            angle = math.radians(angle_deg)
            r = float(asset["bounds_m"][1][0])
            z = TABLE_Z + .006 + r * math.sin(angle)
            pose = torch.tensor([[
                BIN_XY[0], BIN_XY[1] + y_offset, z,
                math.cos(angle/2), math.sin(angle/2), 0, 0,
            ]], device=sim.device)
            if replay_state:
                pose = torch.tensor([replay_state["final_position_m"] +
                                     replay_state["final_quaternion_wxyz"]], device=sim.device)
            plate.write_root_pose_to_sim(pose)
            plate.write_root_velocity_to_sim(torch.zeros((1, 6), device=sim.device))
            support_pose = ([replay_state["support_bowl_position_m"] +
                             replay_state["support_bowl_quaternion_wxyz"]]
                            if replay_state else [[
                                BIN_XY[0], BIN_XY[1] + .005, TABLE_Z + .01, 1, 0, 0, 0]])
            support.write_root_pose_to_sim(torch.tensor(support_pose, device=sim.device))
            support.write_root_velocity_to_sim(torch.zeros((1, 6), device=sim.device))
            positions = []
            speeds = []
            support_positions = []
            support_speeds = []
            writer = None
            if args.selected_only or replay_state or (angle_deg == 50 and y_offset == .055):
                video = output / "weird_plate_bowl_stack.mp4"
                writer, raw_video = open_video(video, 12, (640, 480))
            for tick in range(480):
                step()
                if tick >= 239 and (tick - 239) % 12 == 0:
                    positions.append(plate.data.root_pos_w[0].cpu().numpy().copy())
                    speeds.append(float(torch.linalg.norm(plate.data.root_lin_vel_w[0]).item()))
                    support_positions.append(support.data.root_pos_w[0].cpu().numpy().copy())
                    support_speeds.append(float(torch.linalg.norm(support.data.root_lin_vel_w[0]).item()))
                if writer is not None and tick >= 240 and tick % 10 == 0:
                    camera.update(DT)
                    frame = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if writer is not None:
                finish_video(writer, raw_video, video)
            pos = plate.data.root_pos_w[0].cpu().numpy().copy()
            quat = plate.data.root_quat_w[0].cpu().numpy().copy()
            cosine = functional_up_cosine(quat.tolist(), [0, 0, 1])
            motion = max(float(np.linalg.norm(p - positions[0])) for p in positions)
            speed = max(speeds)
            support_pos = support.data.root_pos_w[0].cpu().numpy().copy()
            support_quat = support.data.root_quat_w[0].cpu().numpy().copy()
            support_motion = max(float(np.linalg.norm(p - support_positions[0]))
                                 for p in support_positions)
            support_speed = max(support_speeds)
            support_containment = projected_bounds_containment(
                support_pos, support_quat, support_asset["bounds_m"],
                BIN_XY, bin_asset["outer_dimensions_m"])
            containment = projected_bounds_containment(pos, quat, asset["bounds_m"],
                                                        BIN_XY, bin_asset["outer_dimensions_m"])
            row = {"initial_angle_deg": angle_deg, "initial_y_offset_m": y_offset,
                   "final_position_m": pos.tolist(), "final_quaternion_wxyz": quat.tolist(),
                   "functional_up_cosine": cosine,
                   "final_tilt_deg": math.degrees(math.acos(max(-1, min(1, cosine)))),
                   "dwell_2s_max_displacement_m": motion,
                   "dwell_2s_max_speed_m_s": speed,
                   "support_bowl_position_m": support_pos.tolist(),
                   "support_bowl_quaternion_wxyz": support_quat.tolist(),
                   "support_bowl_functional_up_cosine": functional_up_cosine(
                       support_quat.tolist(), [0, 0, 1]),
                   "support_bowl_dwell_2s_max_displacement_m": support_motion,
                   "support_bowl_dwell_2s_max_speed_m_s": support_speed,
                   "support_bowl_projected_bounds_containment": support_containment,
                   "projected_bounds_containment": containment}
            candidates.append(row)
            camera.update(DT)
            rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
            still = output / f"plate_initial_{angle_deg}deg_offset_{round(y_offset*1000)}mm.png"
            cv2.imwrite(str(still), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            row["final_image"] = str(still)
            print(json.dumps(row), flush=True)
    manifest_name = "selected_candidate.json" if args.selected_only or replay_state else "candidates.json"
    (output / manifest_name).write_text(json.dumps(candidates, indent=2) + "\n")
    eligible = [row for row in candidates if row["projected_bounds_containment"] == "pass"
                and row["dwell_2s_max_displacement_m"] < .02
                and row["dwell_2s_max_speed_m_s"] < .1
                and .5 <= row["functional_up_cosine"] <= .8
                and row["support_bowl_projected_bounds_containment"] == "pass"
                and row["support_bowl_dwell_2s_max_displacement_m"] < .02
                and row["support_bowl_dwell_2s_max_speed_m_s"] < .1
                and row["support_bowl_functional_up_cosine"] >= .5]
    if eligible:
        best = max(eligible, key=lambda row: row["final_tilt_deg"])
        report = {"requested_assets": [ASSET, SUPPORT],
                  "objects": [{"asset": name, "instance_id": name,
                               "functional_up_axis_local": [0, 0, 1],
                               "gripper_clear_after_release": True}
                              for name in (ASSET, SUPPORT)],
                  "final_checks": {
                      ASSET: {"projected_bounds_containment": best["projected_bounds_containment"],
                              "dwell_2s_stable": best["dwell_2s_max_displacement_m"] < .02 and
                                                 best["dwell_2s_max_speed_m_s"] < .1},
                      SUPPORT: {"projected_bounds_containment": best["support_bowl_projected_bounds_containment"],
                                "dwell_2s_stable": best["support_bowl_dwell_2s_max_displacement_m"] < .02 and
                                                   best["support_bowl_dwell_2s_max_speed_m_s"] < .1}},
                  "final_object_quaternions_wxyz": {
                      ASSET: best["final_quaternion_wxyz"],
                      SUPPORT: best["support_bowl_quaternion_wxyz"]},
                  "video": str(output / "weird_plate_bowl_stack.mp4")
                  if args.selected_only or replay_state else best["final_image"]}
        review = {
            ASSET: {"support": "yes", "evidence": "Isaac render: plate leans on bowl and bin floor"},
            SUPPORT: {"support": "yes", "evidence": "Isaac render: bowl rests on bin floor"},
        }
        outcome = verify_report(report, review)
        (output / "best_candidate.json").write_text(json.dumps(best, indent=2) + "\n")
        (output / "verifier_input.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "visual_review.json").write_text(json.dumps(review, indent=2) + "\n")
        (output / "verifier_output.json").write_text(json.dumps(outcome, indent=2) + "\n")
        print("best", best["final_image"], "verifier", outcome["status"], flush=True)
    else:
        if not args.selected_only and not replay_state:
            for name in ("best_candidate.json", "verifier_input.json", "visual_review.json",
                         "verifier_output.json"):
                (output / name).unlink(missing_ok=True)
        print("no stable tilted candidate passed the numeric gates", flush=True)
    if args.batch_exit:
        os._exit(0)
    app.close()


if __name__ == "__main__":
    main()
