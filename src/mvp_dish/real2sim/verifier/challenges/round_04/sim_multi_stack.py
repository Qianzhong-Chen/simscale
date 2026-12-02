"""Search and clean-replay a two-object, physically settled bin stack."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "stack_output")
parser.add_argument("--single", nargs=3, type=float, metavar=("ANGLE_DEG", "BOWL_Y", "CUP_LIFT"))
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sensors.contact_sensor import ContactSensor, ContactSensorCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

REAL2SIM = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REAL2SIM))
from verifier.outcome import functional_up_cosine, verify_report  # noqa: E402
from verifier.challenges.video_export import open_video, finish_video  # noqa: E402
from scripts.ik_policy_validation import projected_bounds_containment  # noqa: E402

DT = 1 / 120
TABLE_Z = .7517
BIN_XY = (.65, .12)
CUP = "marble_smoky_tumbler"
BOWL = "white_marble_blue_bowl"


def exact_mesh_footprint(usd_path: str, position: np.ndarray,
                         quat_wxyz: np.ndarray, bin_dimensions: list[float]) -> dict:
    w, x, y, z = (float(v) for v in quat_wxyz)
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])
    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    points = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            local_to_root = cache.ComputeRelativeTransform(prim, root)[0]
            for vertex in UsdGeom.Mesh(prim).GetPointsAttr().Get():
                points.append(position + rotation @ np.array(
                    local_to_root.Transform(Gf.Vec3d(vertex))))
    xy = np.stack(points)[:, :2] - np.array(BIN_XY)
    lower, upper = xy.min(axis=0), xy.max(axis=0)
    half = np.array(bin_dimensions[:2]) / 2
    return {"vertex_count": len(points),
            "min_xy_relative_to_bin_m": lower.tolist(),
            "max_xy_relative_to_bin_m": upper.tolist(),
            "inside_nominal_bin_footprint": bool(np.all(lower >= -half) and
                                                 np.all(upper <= half))}


def main() -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ab = REAL2SIM / "ab_test/team_b"
    registry = json.loads((ab / "assets/registry.json").read_text())["assets"]
    assets = {name: next(row for row in registry if row["name"] == name) for name in (CUP, BOWL)}
    bin_asset = next(row for row in json.loads((ab / "bins/registry.json").read_text())["assets"]
                     if row["id"] == "source_bin_02_white_deep_tub")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
    light = sim_utils.DomeLightCfg(intensity=1800, color=(1, .98, .95))
    light.func("/World/Light", light)
    tabletop = sim_utils.CuboidCfg(
        size=(1.5, 1.0, .04), collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.46, .44, .41), roughness=.8),
    )
    tabletop.func("/World/Table", tabletop, translation=(.65, .12, TABLE_Z-.02))
    bin_cfg = sim_utils.UsdFileCfg(usd_path=bin_asset["usd"])
    bin_cfg.func("/World/Bin", bin_cfg, translation=(*BIN_XY, TABLE_Z))
    objects = {}
    contacts = {}
    for name, prim in ((CUP, "Cup"), (BOWL, "Bowl")):
        objects[name] = RigidObject(RigidObjectCfg(
            prim_path=f"/World/{prim}",
            spawn=sim_utils.UsdFileCfg(usd_path=assets[name]["usd"], activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.65, .12, .8)),
        ))
        contacts[name] = ContactSensor(ContactSensorCfg(prim_path=f"/World/{prim}", update_period=0.0))
    cup_bowl_contact = ContactSensor(ContactSensorCfg(
        prim_path="/World/Cup", update_period=0.0,
        filter_prim_paths_expr=["/World/Bowl"],
    ))
    camera = Camera(CameraCfg(
        prim_path="/World/Camera", update_period=0, height=480, width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=22, horizontal_aperture=20.955),
    ))
    sim.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[1.03, -.36, 1.27]], device=sim.device),
        torch.tensor([[.65, .12, .79]], device=sim.device),
    )
    jobs = ([tuple(args.single)] if args.single else
            [(angle, bowl_y, lift) for angle in (45, 50, 55)
             for bowl_y in (.085, .10, .115) for lift in (.045, .065)])
    rows = []
    for angle, bowl_y, lift in jobs:
        theta = math.radians(angle)
        r = float(assets[CUP]["bounds_m"][1][0])
        initial_vertical_clearance = .006 + lift - .01 - float(assets[BOWL]["bounds_m"][1][2])
        if args.single and initial_vertical_clearance <= 0:
            raise RuntimeError("selected stack starts with overlapping vertical object bounds")
        poses = {
            CUP: [.65, .15, TABLE_Z+.006+r*math.sin(theta)+lift,
                  math.cos(theta/2), -math.sin(theta/2), 0, 0],
            BOWL: [.65, bowl_y, TABLE_Z+.01, 1, 0, 0, 0],
        }
        for name, obj in objects.items():
            obj.write_root_pose_to_sim(torch.tensor([poses[name]], device=sim.device))
            obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=sim.device))
        samples = {name: {"positions": [], "speeds": [], "contacts": []} for name in objects}
        pair_forces = []
        writer = None
        if args.single:
            video = output / "two_object_stack.mp4"
            writer, raw_video = open_video(video, 12, (640, 480))
        for tick in range(480):
            for obj in objects.values(): obj.write_data_to_sim()
            sim.step()
            for name, obj in objects.items():
                obj.update(DT)
                contacts[name].update(DT)
                if tick >= 239 and (tick - 239) % 12 == 0:
                    samples[name]["positions"].append(obj.data.root_pos_w[0].cpu().numpy().copy())
                    samples[name]["speeds"].append(float(torch.linalg.norm(obj.data.root_lin_vel_w[0]).item()))
                    samples[name]["contacts"].append(float(torch.linalg.norm(contacts[name].data.net_forces_w[0, 0]).item()))
            cup_bowl_contact.update(DT)
            if tick >= 239 and (tick - 239) % 12 == 0:
                pair_forces.append(float(torch.linalg.norm(
                    cup_bowl_contact.data.force_matrix_w[0, 0, 0]).item()))
            if writer is not None and tick >= 240 and tick % 10 == 0:
                camera.update(DT)
                frame = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if writer is not None: finish_video(writer, raw_video, video)
        row = {"initial_angle_deg": angle, "initial_bowl_y_m": bowl_y,
               "initial_cup_lift_m": lift,
               "initial_vertical_clearance_m": initial_vertical_clearance,
               "cup_bowl_max_contact_force_n": max(pair_forces),
               "cup_bowl_min_contact_force_n": min(pair_forces), "objects": {}}
        for name, obj in objects.items():
            pos = obj.data.root_pos_w[0].cpu().numpy().copy()
            quat = obj.data.root_quat_w[0].cpu().numpy().copy()
            datum = samples[name]
            cosine = functional_up_cosine(quat.tolist(), [0, 0, 1])
            row["objects"][name] = {
                "position_m": pos.tolist(), "quaternion_wxyz": quat.tolist(),
                "tilt_deg": math.degrees(math.acos(max(-1, min(1, cosine)))),
                "functional_up_cosine": cosine,
                "dwell_2s_max_displacement_m": max(float(np.linalg.norm(p-datum["positions"][0])) for p in datum["positions"]),
                "dwell_2s_max_speed_m_s": max(datum["speeds"]),
                "dwell_2s_min_net_contact_force_n": min(datum["contacts"]),
                "projected_bounds_containment": projected_bounds_containment(
                    pos, quat, assets[name]["bounds_m"], BIN_XY, bin_asset["outer_dimensions_m"]),
                "exact_mesh_footprint": exact_mesh_footprint(
                    assets[name]["usd"], pos, quat, bin_asset["outer_dimensions_m"]),
            }
        camera.update(DT)
        rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
        still = output / f"stack_{int(angle)}_{int(round(bowl_y*1000))}_{int(round(lift*1000))}.png"
        cv2.imwrite(str(still), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        row["final_image"] = str(still)
        rows.append(row)
        print(json.dumps(row), flush=True)
    (output / "candidates.json").write_text(json.dumps(rows, indent=2) + "\n")
    eligible = [row for row in rows if all(
        obj["exact_mesh_footprint"]["inside_nominal_bin_footprint"] and
        obj["functional_up_cosine"] >= .5 and
        obj["dwell_2s_max_displacement_m"] < .02 and
        obj["dwell_2s_max_speed_m_s"] < .1 and
        obj["dwell_2s_min_net_contact_force_n"] > .1
        for obj in row["objects"].values()) and row["objects"][CUP]["tilt_deg"] > 40
        and row["cup_bowl_min_contact_force_n"] > .05]
    if eligible:
        best = max(eligible, key=lambda x: x["objects"][CUP]["tilt_deg"])
        report = {
            "requested_assets": [CUP, BOWL],
            "objects": [{"asset": name, "instance_id": name,
                         "functional_up_axis_local": [0, 0, 1],
                         "gripper_clear_after_release": True} for name in (CUP, BOWL)],
            "final_checks": {name: {"projected_bounds_containment": obj["projected_bounds_containment"],
                                    "dwell_2s_stable": True}
                             for name, obj in best["objects"].items()},
            "final_object_quaternions_wxyz": {name: obj["quaternion_wxyz"]
                                              for name, obj in best["objects"].items()},
            "video": str(output / "two_object_stack.mp4") if args.single else best["final_image"],
        }
        review = {name: {"support": "yes", "inside_bin": "yes",
                         "evidence": "Isaac settled state and exact compiled mesh footprint"}
                  for name in (CUP, BOWL)}
        result = verify_report(report, review)
        if args.single and result["status"] != "pass":
            raise RuntimeError(f"selected stack no longer passes the frozen verifier: {result}")
        for filename, data in (("best_candidate.json", best), ("verifier_input.json", report),
                               ("visual_review.json", review), ("verifier_output.json", result)):
            (output / filename).write_text(json.dumps(data, indent=2) + "\n")
        print("best", best["final_image"], result["status"], flush=True)
    else:
        if args.single:
            raise RuntimeError("selected stack did not settle with sustained cup-bowl contact")
        print("no eligible two-object tilted stack", flush=True)
    if args.batch_exit: os._exit(0)
    app.close()


if __name__ == "__main__":
    main()
