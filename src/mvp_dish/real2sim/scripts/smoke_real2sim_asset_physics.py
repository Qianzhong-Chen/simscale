"""Drop selected provisional dynamic assets onto a floor in Isaac.

This catches missing collider/rigid-body authoring and gross fall-through. It
does not validate friction, stacking, nesting, or agreement with real objects.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=240)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--count", type=int, default=10)
parser.add_argument("--registry", type=Path)
parser.add_argument("--report", type=Path)
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
ASSETS = ASSET_ROOT / "objects/real2sim"


def main() -> None:
    registry=args.registry or ASSETS / "registry.json"
    all_entries = json.loads(registry.read_text())["assets"]
    entries = all_entries[args.start:args.start + args.count]
    if not entries:
        raise ValueError("empty asset batch")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, device=args.device))
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    objects = []
    for index, entry in enumerate(entries):
        x = (index % 4 - 1.5) * .35
        y = (index // 4 - .5) * .35
        cfg = RigidObjectCfg(
            prim_path=f"/World/Asset_{index}_{entry.get('name',entry.get('id'))}",
            spawn=sim_utils.UsdFileCfg(usd_path=str(ASSET_ROOT / entry.get("usd", ASSETS / (entry["name"] + ".usd")))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, .28)),
        )
        objects.append((entry, RigidObject(cfg)))
    sim.reset()
    for _ in range(args.steps):
        for _, obj in objects:
            obj.write_data_to_sim()
        sim.step()
        for _, obj in objects:
            obj.update(sim.get_physics_dt())
    results = []
    for entry, obj in objects:
        pos = obj.data.root_pos_w[0].cpu().tolist()
        quat = obj.data.root_quat_w[0].cpu().tolist()
        vel = obj.data.root_lin_vel_w[0].cpu().tolist()
        plausible = -.01 <= pos[2] <= .16 and abs(vel[2]) < .3
        results.append({"asset": entry.get("name",entry.get("id")),
                        "initial_mass_kg": entry.get("initial_mass_kg",entry.get("mass_kg")),
                        "final_position_m": pos, "final_quaternion_wxyz": quat,
                        "final_linear_velocity_m_s": vel,
                        "no_gross_fallthrough": plausible})
    report = {"status": "runtime_smoke_only", "steps": args.steps,
              "batch_start": args.start, "batch_count": len(entries),
              "time_s": args.steps / 120, "all_no_gross_fallthrough": all(x["no_gross_fallthrough"] for x in results),
              "results": results,
              "not_validated": ["mass against hardware", "friction", "rim contact", "nesting", "grasping"]}
    path = args.report or ROOT / f"reports/reset_2026_10_13/asset_physics_smoke_{args.start:02d}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if args.batch_exit:
        os._exit(0)
    simulation_app.close()


if __name__ == "__main__":
    main()
