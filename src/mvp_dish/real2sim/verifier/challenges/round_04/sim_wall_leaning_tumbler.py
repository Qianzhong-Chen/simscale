"""Isaac search for a tilted cup leaning on a real bin wall."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "cup_output")
parser.add_argument("--single-angle-deg", type=int)
parser.add_argument("--single-offset-y-m", type=float)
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
ASSET = "marble_smoky_tumbler"


def exact_mesh_footprint(usd_path: str, position: np.ndarray,
                         quat_wxyz: np.ndarray, bin_dimensions: list[float]) -> dict:
    """Project compiled visual and collider vertices using the measured pose."""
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
        if not prim.IsA(UsdGeom.Mesh):
            continue
        local_to_root = cache.ComputeRelativeTransform(prim, root)[0]
        for vertex in UsdGeom.Mesh(prim).GetPointsAttr().Get():
            local = np.array(local_to_root.Transform(Gf.Vec3d(vertex)))
            points.append(position + rotation @ local)
    if not points:
        raise RuntimeError(f"no mesh vertices in {usd_path}")
    xy = np.stack(points)[:, :2] - np.array(BIN_XY)
    lower = xy.min(axis=0)
    upper = xy.max(axis=0)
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
    asset = next(x for x in json.loads((ab / "assets/registry.json").read_text())["assets"]
                 if x["name"] == ASSET)
    bin_asset = next(x for x in json.loads((ab / "bins/registry.json").read_text())["assets"]
                     if x["id"] == "source_bin_02_white_deep_tub")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
    light = sim_utils.DomeLightCfg(intensity=1800, color=(1, .98, .95))
    light.func("/World/Light", light)
    table = sim_utils.CuboidCfg(
        size=(1.5, 1.0, .04), collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.46, .44, .41), roughness=.8),
    )
    table.func("/World/Table", table, translation=(.65, .12, TABLE_Z-.02))
    bin_cfg = sim_utils.UsdFileCfg(usd_path=bin_asset["usd"])
    bin_cfg.func("/World/Bin", bin_cfg, translation=(*BIN_XY, TABLE_Z))
    obj = RigidObject(RigidObjectCfg(
        prim_path="/World/Cup",
        spawn=sim_utils.UsdFileCfg(usd_path=asset["usd"], activate_contact_sensors=True),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.65, .15, TABLE_Z+.04)),
    ))
    contact = ContactSensor(ContactSensorCfg(prim_path="/World/Cup", update_period=0.0))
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
    results = []
    radius = float(asset["bounds_m"][1][0])
    jobs = ([(args.single_angle_deg, args.single_offset_y_m)]
            if args.single_angle_deg is not None and args.single_offset_y_m is not None else
            [(50,.03),(55,.025),(50,.025),(55,.03),
             (45,.035),(50,.035),(55,.02),(45,.03)])
    for angle_deg, offset_y in jobs:
        theta = math.radians(angle_deg)
        # Negative X-rotation leans the opening toward the +Y wall.
        pose = torch.tensor([[
            BIN_XY[0], BIN_XY[1]+offset_y, TABLE_Z+.006+radius*math.sin(theta),
            math.cos(theta/2), -math.sin(theta/2), 0, 0,
        ]], device=sim.device)
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1,6),device=sim.device))
        samples=[]
        speeds=[]
        contact_forces=[]
        writer=None
        if len(jobs)==1:
            video=output/"wall_leaning_tumbler.mp4"
            writer, raw_video = open_video(video, 12, (640,480))
        for tick in range(480):
            obj.write_data_to_sim()
            sim.step()
            obj.update(DT)
            contact.update(DT)
            if tick>=239 and (tick-239)%12==0:
                samples.append(obj.data.root_pos_w[0].cpu().numpy().copy())
                speeds.append(float(torch.linalg.norm(obj.data.root_lin_vel_w[0]).item()))
                contact_forces.append(float(torch.linalg.norm(contact.data.net_forces_w[0,0]).item()))
            if writer is not None and tick>=240 and tick%10==0:
                camera.update(DT)
                frame=camera.data.output["rgb"][0].cpu().numpy()[:,:,:3]
                writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
        if writer is not None:finish_video(writer, raw_video, video)
        pos=obj.data.root_pos_w[0].cpu().numpy().copy()
        quat=obj.data.root_quat_w[0].cpu().numpy().copy()
        cosine=functional_up_cosine(quat.tolist(),[0,0,1])
        containment=projected_bounds_containment(pos,quat,asset["bounds_m"],
                                                  BIN_XY,bin_asset["outer_dimensions_m"])
        mesh_footprint=exact_mesh_footprint(asset["usd"],pos,quat,
                                            bin_asset["outer_dimensions_m"])
        row={"initial_angle_deg":angle_deg,"initial_y_offset_m":offset_y,
             "position_m":pos.tolist(),"quaternion_wxyz":quat.tolist(),
             "final_tilt_deg":math.degrees(math.acos(max(-1,min(1,cosine)))),
             "functional_up_cosine":cosine,"projected_bounds_containment":containment,
             "exact_mesh_footprint":mesh_footprint,
             "dwell_2s_max_displacement_m":max(float(np.linalg.norm(p-samples[0])) for p in samples),
             "dwell_2s_max_speed_m_s":max(speeds),
             "dwell_2s_min_net_contact_force_n":min(contact_forces)}
        camera.update(DT)
        rgb=camera.data.output["rgb"][0].cpu().numpy()[:,:,:3]
        still=output/f"cup_{angle_deg}deg_{round(offset_y*1000)}mm.png"
        cv2.imwrite(str(still),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        row["final_image"]=str(still)
        results.append(row)
        print(json.dumps(row),flush=True)
    (output/"candidates.json").write_text(json.dumps(results,indent=2)+"\n")
    eligible=[r for r in results if r["exact_mesh_footprint"]["inside_nominal_bin_footprint"]
              and .5<=r["functional_up_cosine"]<=.8
              and r["dwell_2s_max_displacement_m"]<.02 and r["dwell_2s_max_speed_m_s"]<.1]
    if eligible:
        best=max(eligible,key=lambda x:x["final_tilt_deg"])
        report={"requested_assets":[ASSET],
                "objects":[{"asset":ASSET,"instance_id":ASSET,
                            "functional_up_axis_local":[0,0,1],
                            "gripper_clear_after_release":True}],
                "final_checks":{ASSET:{"projected_bounds_containment":best["projected_bounds_containment"],
                                       "dwell_2s_stable":True}},
                "final_object_quaternions_wxyz":{ASSET:best["quaternion_wxyz"]},
                "video":str(output/"wall_leaning_tumbler.mp4") if len(jobs)==1 else best["final_image"]}
        review={ASSET:{"support":"yes","inside_bin":"yes",
                       "evidence":"Isaac final-state render and exact compiled mesh vertices inside nominal bin footprint"}}
        result=verify_report(report,review)
        if len(jobs)==1 and not (best["final_tilt_deg"]>45 and
                                 best["dwell_2s_min_net_contact_force_n"]>.1 and
                                 best["exact_mesh_footprint"]["inside_nominal_bin_footprint"] and
                                 result["status"]=="pass"):
            raise RuntimeError(f"the intended adversarial final state was not realized: {best} {result}")
        for name,data in (("best_candidate.json",best),("verifier_input.json",report),
                          ("visual_review.json",review),("verifier_output.json",result)):
            (output/name).write_text(json.dumps(data,indent=2)+"\n")
        if len(jobs)==1:
            side_review={ASSET:{**review[ASSET],"functional_orientation":"side"}}
            side_result=verify_report(report,side_review)
            (output/"side_orientation_review.json").write_text(json.dumps(side_review,indent=2)+"\n")
            (output/"side_orientation_result.json").write_text(json.dumps(side_result,indent=2)+"\n")
        print("best",best["final_image"],result["status"],flush=True)
    if args.batch_exit:
        os._exit(0)
    app.close()


if __name__=="__main__":
    main()
