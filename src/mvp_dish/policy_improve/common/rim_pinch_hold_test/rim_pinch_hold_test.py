"""Rim-pinch hold test: does the sim gripper hold a rim-pinched plate the way the real gripper does?

Shared plate gate (owner pim-object). See README.md for the spec, the real reference and the pass criterion.

Two cases per plate, `--trials` jittered trials each, all envs in one Isaac process (physics only, no cameras):
  * replay: both arms replay the REAL measured joints and gripper command of that plate's real jam solo carry
    (real_reference.py), 30 Hz, through the same controller semantics as the matched eval runner
    (run_reset_policy_verifier.py apply(): targets within +-JOINT_SLEW of the measured joints, finger targets
    within +-FINGER_SLEW of the measured finger). At the real close instant the plate is put with its rim
    between the sim pads (pinned flat until the real pinch settles), so pose-fit error cannot cause a miss.
    Pass per trial: the pinch point stays on the rim for the whole real carry, and plate tilt <= TILT_MAX_DEG.
  * twist (handover load): the same pinch, then the arm holds still and the wrist turns joint6 +-0.6 rad and
    joint5 +-0.3 rad at 0.05 rad/tick (teleop p99 speed). Pass per trial: still held, and the plate turns
    <= REL_ROT_MAX_DEG relative to link_6.
A plate passes a case when >= PASS_TRIALS of its trials pass. The version passes when every plate passes both.

The asset/controller version is a JSON (see README; default = the matched-eval stack of 2026-11-16).
`--probe` adds evidence-only variants (squeeze cap, pad friction, torsional patch radius) on a few plates.

    gpu_gate.sh 8 rim-pinch -- ~/miniforge3/envs/yam_lab/bin/python rim_pinch_hold_test.py \
        --version versions/current_20261116.json --out <dir> [--probe]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[3]
VLA_SCRIPTS = SRC / "mvp_dish/policy/vla/scripts"
MATCHED = SRC / "mvp_dish/real2sim/us_mix_dish_real"
for p in (SRC, VLA_SCRIPTS, MATCHED):
    sys.path.insert(0, str(p))
from run_openpi_sim import DT, OPEN, SERRATED_USD  # noqa: E402  (import only)
import reset_matched as rm  # noqa: E402

TABLE_Z = 0.7517
MATCHED_SCENES = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins")
JAM = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
DEFAULT_REF = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/rim_pinch/real_reference")
PLATES = ["navy_plate", "sunflower_plate", "white_ring_plate", "mustard_plate_small", "jade_plate",
          "orange_plate_large", "charcoal_plate", "teal_saucer"]
PROBE_PLATES = ["navy_plate", "charcoal_plate", "white_ring_plate"]
TILT_MAX_DEG = 65.0
REL_ROT_MAX_DEG = 20.0
PASS_TRIALS = 9            # of 10
SETTLE_TICKS = 15          # after the real pinch settles, before the hold window starts
PIN_EXTRA_TICKS = 5        # plate pinned flat until the real pinch settles + this
PAD_FRAC = 0.30            # pinch point on each pad: 30% of the way from the fingertip to the base midpoint
RIM_INSET_M, RIM_DROP_M = 0.002, 0.004  # pad midpoint: 2 mm inside the outer rim, 4 mm below the rim top
JITTER = {"radial_m": 0.003, "tangential_m": 0.005, "vertical_m": 0.002}  # ideal placement
MATCHED_JITTER_M = 0.003   # matched placement: +-3 mm in x and y (trial 0 unjittered)
TWIST = [(5, 0.6), (5, -0.6), (5, 0.0), (4, 0.3), (4, -0.3), (4, 0.0)]  # (joint index, target offset rad)
TWIST_SPEED = 0.05         # rad/tick
PROBES = {  # evidence only: what has to change for the sim pinch to hold
    "squeeze_x4": {"finger_slew_m_per_tick": 0.020},
    "pad_friction_x2": {"pad_friction": [3.2, 2.6]},
    "torsional_patch_1cm": {"finger_torsional_patch_radius_m": 0.010},
    "squeeze_x4+patch": {"finger_slew_m_per_tick": 0.020, "finger_torsional_patch_radius_m": 0.010},
}
DEFAULT_VERSION = {
    "name": "current_20261116",
    "description": "matched-eval stack of jam_matched_10k_sam3d_r5: serrated YAM USD, high_pd gains, runner "
                   "apply() slews, pad friction 1.6/1.3 (max combine), jam catalog with eval physics tuning",
    "robot_usd": str(SERRATED_USD),
    "jam_catalog": str(JAM / "catalog.json"),
    "object_physics_tuning": {"mass_scale": 0.65, "static_scale": 1.6, "dynamic_scale": 1.45},
    "pad_friction": [1.6, 1.3],
    "joint_slew_rad_per_tick": 0.08,
    "finger_slew_m_per_tick": 0.005,
    "gripper_stiffness": None,
    "finger_torsional_patch_radius_m": None,
}


def load_version(path: Path | None) -> dict:
    v = dict(DEFAULT_VERSION)
    if path is not None:
        v.update(json.loads(path.read_text()))
    return v


def build_envs(args, version: dict, refs: dict) -> list[dict]:
    envs = []
    for case in ("replay", "twist"):
        for plate in args.plates:
            for t in range(args.trials):
                envs.append({"case": case, "placement": "matched", "variant": "version", "plate": plate,
                             "trial": t, **version})
    for plate in args.plates:  # diagnostic: rim put between the pads at the real pinch instant
        for t in range(args.ideal_trials):
            envs.append({"case": "replay", "placement": "ideal", "variant": "version", "plate": plate,
                         "trial": t, **version})
    if args.probe:
        for name, over in PROBES.items():
            for plate in [p for p in PROBE_PLATES if p in args.plates]:
                for t in range(args.probe_trials):
                    envs.append({"case": "replay", "placement": "matched", "variant": name, "plate": plate,
                                 "trial": t, **{**version, **over}})
    return envs


def twist_program(q0, joint_count_ticks=None):
    """Joint offsets per tick for the twist case, starting from q0 (6,) of the grasping arm."""
    import numpy as np
    out, cur = [], np.zeros(6)
    for _ in range(15):
        out.append(cur.copy())
    for j, target in TWIST:
        while abs(cur[j] - target) > 1e-9:
            cur[j] += float(np.clip(target - cur[j], -TWIST_SPEED, TWIST_SPEED))
            out.append(cur.copy())
    for _ in range(30):
        out.append(cur.copy())
    return np.asarray(out) + q0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", type=Path, help="asset/controller version JSON (default: current_20261116)")
    ap.add_argument("--reference", type=Path, default=DEFAULT_REF)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plates", nargs="+", default=PLATES)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--probe-trials", type=int, default=5)
    ap.add_argument("--ideal-trials", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; outputs are write-once")
    args.out.mkdir(parents=True, exist_ok=True)
    version = load_version(args.version)
    refs = {p: json.loads((args.reference / f"real_{p}.json").read_text()) for p in args.plates}
    envs = build_envs(args, version, refs)
    n = len(envs)
    started = time.time()

    from isaaclab.app import AppLauncher
    app = AppLauncher(argparse.Namespace(headless=True, enable_cameras=False, device=args.device, experience="",
                                         kit_args="", livestream=0, xr=False, verbose=False, info=False)).app
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    from isaaclab.sim.utils import bind_physics_material, get_current_stage
    from pxr import PhysxSchema, Usd, UsdPhysics
    from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg
    from yamlab.robot.yam import ROBOT
    from mvp_dish.real2sim.reset_manager import apply_scene_physics

    rng = np.random.default_rng(args.seed)
    catalog = {a["id"]: a for a in json.loads(Path(version["jam_catalog"]).read_text())["assets"]}
    cat_root = Path(version["jam_catalog"]).parent
    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
    cfg = YamBimanualSceneCfg(num_envs=n, env_spacing=2.5, replicate_physics=False)
    for side in ("left_arm", "right_arm"):
        getattr(cfg, side).spawn.usd_path = str(version["robot_usd"])
    for cam in ("top_camera", "left_wrist_camera", "right_wrist_camera"):
        if hasattr(cfg, cam):
            setattr(cfg, cam, None)
    scene = InteractiveScene(cfg)
    origins = scene.env_origins.cpu().numpy()
    stage = get_current_stage()

    # per-env: pad material, plate spawn (parked in a table corner until the real close instant), physics
    plate_paths = {}
    for i, e in enumerate(envs):
        env_path = f"/World/envs/env_{i}"
        for arm_name in ("LeftArm", "RightArm"):
            for finger in ("left_finger", "right_finger"):
                link = f"{env_path}/{arm_name}/arm/{finger}"
                mat = link + "/serratedPadMaterial"
                pad = sim_utils.RigidBodyMaterialCfg(static_friction=e["pad_friction"][0],
                                                     dynamic_friction=e["pad_friction"][1], restitution=0.0,
                                                     friction_combine_mode="max", restitution_combine_mode="average")
                pad.func(mat, pad)
                bind_physics_material(link, mat)
                if e.get("finger_torsional_patch_radius_m"):
                    e.setdefault("torsional_patch_prims", 0)
                    for prim in Usd.PrimRange(stage.GetPrimAtPath(link), Usd.TraverseInstanceProxies()):
                        if prim.HasAPI(UsdPhysics.CollisionAPI):
                            try:
                                api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                                r = float(e["finger_torsional_patch_radius_m"])
                                api.CreateTorsionalPatchRadiusAttr().Set(r)
                                api.CreateMinTorsionalPatchRadiusAttr().Set(r)
                                e["torsional_patch_prims"] += 1
                            except Exception as exc:  # instance proxies cannot be edited
                                e["torsional_patch_error"] = str(exc)[:200]
        a = catalog[e["plate"]]
        e["rim_r"], e["rim_h"] = a["geometry"]["outer_profile"][-1]
        mobj = json.loads((MATCHED_SCENES / f"{refs[e['plate']]['episode']}.json").read_text())["objects"][0]
        jit = (np.zeros(2) if e["trial"] == 0 else rng.uniform(-MATCHED_JITTER_M, MATCHED_JITTER_M, 2))
        e["matched_pose_local"] = [mobj["position_m"][0] + jit[0], mobj["position_m"][1] + jit[1],
                                   mobj["position_m"][2], float(mobj["yaw_rad"]) + rng.uniform(0, 2 * math.pi)]
        e["matched_jitter_m"] = jit.tolist()
        park = (0.95, 0.45 if i % 2 else -0.45, TABLE_Z + 0.005 - a["bounds_m"][0][2])
        path = f"{env_path}/Plate"
        ucfg = sim_utils.UsdFileCfg(usd_path=str(cat_root / a["usd"]))
        ucfg.func(path, ucfg, translation=park)
        plate_paths[i] = path
        phys = rm.tuned_physics(a["physics"], e["object_physics_tuning"])
        e["physics_applied"] = apply_scene_physics(stage, {"objects": [{"instance_id": "p", "physics": phys}]},
                                                   {"p": path})["p"]
    plate = RigidObject(RigidObjectCfg(prim_path="/World/envs/env_.*/Plate", spawn=None))

    sim.reset()
    scene.reset()
    arms = {s: scene[f"{s}_arm"] for s in ("left", "right")}
    J = {s: [arms[s].joint_names.index(f"joint{k+1}") for k in range(6)] for s in arms}
    F = {s: [arms[s].joint_names.index(f) for f in ("left_finger", "right_finger")] for s in arms}
    B = {s: {b: arms[s].body_names.index(b) for b in ("left_finger", "right_finger", "link_6")} for s in arms}
    kp = {k: np.asarray(ROBOT.fingers[k]["keypoints"], dtype=np.float32) for k in ("lf", "rf")}
    pad_local = {k: torch.tensor(v[0] + PAD_FRAC * ((v[1] + v[2]) / 2 - v[0]), device=args.device)
                 for k, v in kp.items()}
    dev = args.device

    # per-env schedules (30 Hz ticks): joint targets for both arms, gripper commands, events
    T = 0
    sched = []
    for i, e in enumerate(envs):
        r = refs[e["plate"]]
        hz = r["hz"]
        q = {"left": np.asarray(r["q_left"]), "right": np.asarray(r["q_right"])}
        g = {"left": np.asarray(r["gripcmd_left"]), "right": np.asarray(r["gripcmd_right"])}
        k_close, k_hold, k_open = (int(round(r[k] * hz)) for k in ("t_close_s", "t_hold_s", "t_open_s"))
        arm = r["arm"]
        if e["case"] == "twist":
            k_b = min(k_hold + 30, k_open - 1)
            prog = twist_program(q[arm][k_b])
            for s in q:
                hold = np.repeat(q[s][k_b:k_b + 1], len(prog), 0)
                q[s] = np.concatenate([q[s][:k_b], prog if s == arm else hold])
                g[s] = np.concatenate([g[s][:k_b], np.full(len(prog), g[s][k_b])])
            win = (k_b, len(q[arm]))
        else:
            win = (k_hold + SETTLE_TICKS, k_open)
        sched.append({"q": q, "g": g, "k_close": k_close, "k_hold": k_hold, "k_pin_end": k_hold + PIN_EXTRA_TICKS, "win": win,
                      "arm": arm, "len": len(q[arm])})
        T = max(T, len(q[arm]))
    Q = {s: np.stack([np.concatenate([x["q"][s], np.repeat(x["q"][s][-1:], T - x["len"], 0)]) for x in sched])
         for s in arms}
    G = {s: np.stack([np.concatenate([x["g"][s], np.repeat(x["g"][s][-1:], T - x["len"], 0)]) for x in sched])
         for s in arms}
    Qt = {s: torch.tensor(Q[s], dtype=torch.float32, device=dev) for s in arms}
    Gt = {s: torch.tensor(G[s], dtype=torch.float32, device=dev) for s in arms}
    jslew = torch.tensor([e["joint_slew_rad_per_tick"] for e in envs], device=dev)[:, None]
    fslew = torch.tensor([e["finger_slew_m_per_tick"] for e in envs], device=dev)[:, None]
    stiff = [i for i, e in enumerate(envs) if e.get("gripper_stiffness")]
    if stiff:
        for s in arms:
            ks = torch.tensor([[envs[i]["gripper_stiffness"]] * 2 for i in stiff], device=dev)
            arms[s].write_joint_stiffness_to_sim(ks, joint_ids=F[s], env_ids=torch.tensor(stiff, device=dev))

    def step():
        scene.write_data_to_sim()
        plate.write_data_to_sim()
        sim.step(render=False)
        scene.update(DT)
        plate.update(DT)

    def pads(s: str):
        pose = arms[s].data.body_pose_w
        out = []
        for key, body in (("lf", "left_finger"), ("rf", "right_finger")):
            p, qw = pose[:, B[s][body], :3], pose[:, B[s][body], 3:]
            out.append(p + quat_apply(qw, pad_local[key].expand(len(p), 3)))
        return out

    def set_arms(tick_of_env) -> None:
        """Teleport both arms to the reference joints at a per-env tick (fingers from the gripper command)."""
        for s, arm in arms.items():
            q0 = arm.data.default_joint_pos.clone()
            rows = torch.arange(n, device=dev)
            ks = torch.tensor(tick_of_env, device=dev)
            q0[:, J[s]] = Qt[s][rows, ks]
            q0[:, F[s]] = (OPEN * Gt[s][rows, ks].clamp(0, 1))[:, None].repeat(1, 2)
            arm.write_joint_state_to_sim(q0, torch.zeros_like(q0))
            arm.set_joint_position_target(q0)

    # Kinematic pre-pass (plates still parked): pad positions at the real close and real pinch instants.
    fk = {}
    for name, key in (("close", "k_close"), ("hold", "k_hold")):
        set_arms([x[key] for x in sched])
        step()
        m_all, ax_all = {}, {}
        for s in arms:
            pl, pr = pads(s)
            m_all[s], ax_all[s] = ((pl + pr) / 2).cpu().numpy(), (pr - pl).cpu().numpy()
        fk[name] = [(m_all[x["arm"]][i], ax_all[x["arm"]][i]) for i, x in enumerate(sched)]
    calib = []
    pin_pose = {}
    for i, (e, x) in enumerate(zip(envs, sched)):
        m_h, axis = fk["hold"][i]
        o = origins[i]
        c_matched = np.asarray(e["matched_pose_local"][:3]) + o
        rim_radial = float(np.linalg.norm(m_h[:2] - c_matched[:2]))
        calib.append({"pad_mid_above_table_close_m": float(fk["close"][i][0][2] - TABLE_Z - o[2]),
                      "pad_mid_above_table_hold_m": float(m_h[2] - TABLE_Z - o[2]),
                      "rim_top_above_table_m": float(e["rim_h"]),
                      "pinch_to_matched_centre_m": rim_radial, "rim_r_m": float(e["rim_r"]),
                      "pinch_radial_error_m": rim_radial - float(e["rim_r"]),
                      "pad_gap_hold_m": float(np.linalg.norm(axis)), "matched_jitter_m": e["matched_jitter_m"]})
        if e["placement"] == "ideal":  # rim between the pads where the real pinch settled
            ah = np.array([axis[0], axis[1], 0.0])
            ah /= max(np.linalg.norm(ah), 1e-6)
            u = ah if np.dot(ah, np.r_[c_matched[:2] - m_h[:2], 0.0]) >= 0 else -ah
            tang = np.cross([0, 0, 1], u)
            j = {kk: (0.0 if e["trial"] == 0 else rng.uniform(-v, v)) for kk, v in JITTER.items()}
            c = m_h + u * (e["rim_r"] - RIM_INSET_M + j["radial_m"]) + tang * j["tangential_m"]
            z_base = m_h[2] + RIM_DROP_M + j["vertical_m"] - e["rim_h"]
            c[2] = max(z_base, TABLE_Z + o[2] + 0.0005)
            yaw = e["matched_pose_local"][3]
            pin_pose[i] = (c, np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]), bool(z_base > TABLE_Z + o[2]))
            calib[i]["ideal_jitter"] = j
            calib[i]["ideal_plate_pinned_in_air"] = pin_pose[i][2]
    # start: arms at the reference's first frame, plates at their matched pose (ideal: parked until k_close)
    set_arms([0] * n)
    poses = []
    for i, e in enumerate(envs):
        x, y, z, yaw = e["matched_pose_local"]
        if e["placement"] == "ideal":
            x, y = 0.95, (0.45 if i % 2 else -0.45)
        poses.append([x + origins[i][0], y + origins[i][1], z + origins[i][2],
                      math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    plate.write_root_pose_to_sim(torch.tensor(poses, dtype=torch.float32, device=dev))
    plate.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
    for _ in range(60):
        step()

    arm_of = [x["arm"] for x in sched]
    pin = {}  # env -> (pos, quat) while pinned
    tilt = np.full((n, T), np.nan)
    rel = np.full((n, T), np.nan)
    held = np.zeros((n, T), bool)
    force = np.full((n, T), np.nan)
    r_link = None
    for k in range(T):
        for s, arm in arms.items():  # runner apply() semantics
            target = arm.data.joint_pos.clone()
            lim = arm.data.joint_pos_limits
            des = torch.maximum(torch.minimum(Qt[s][:, k], lim[:, J[s], 1]), lim[:, J[s], 0])
            cur = target[:, J[s]]
            target[:, J[s]] = torch.maximum(torch.minimum(des, cur + jslew), cur - jslew)
            fdes = (OPEN * Gt[s][:, k].clamp(0, 1))[:, None].repeat(1, 2)
            cur = target[:, F[s]]
            target[:, F[s]] = torch.maximum(torch.minimum(fdes, cur + fslew), cur - fslew)
            arm.set_joint_position_target(target)
        for i, x in enumerate(sched):
            if i in pin_pose and k == x["k_close"]:
                c, qq, in_air = pin_pose[i]
                pin[i] = (c, qq)
                if not in_air:  # resting on the table: place once, no pinning
                    plate.write_root_pose_to_sim(torch.tensor([[*c, *qq]], dtype=torch.float32, device=dev),
                                                 env_ids=torch.tensor([i], device=dev))
                    plate.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev), env_ids=torch.tensor([i], device=dev))
                    pin.pop(i)
            if k == x["k_pin_end"]:
                pin.pop(i, None)
        if pin:
            ids = sorted(pin)
            pose = torch.tensor([[*pin[i][0], *pin[i][1]] for i in ids], dtype=torch.float32, device=dev)
            plate.write_root_pose_to_sim(pose, env_ids=torch.tensor(ids, device=dev))
            plate.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=torch.tensor(ids, device=dev))
        for _ in range(4):
            step()
        # metrics
        pq = plate.data.root_quat_w
        up = quat_apply(pq, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3))
        tilt[:, k] = torch.rad2deg(torch.acos(up[:, 2].clamp(-1, 1))).cpu().numpy()
        for s in arms:
            idx = [i for i in range(n) if arm_of[i] == s]
            if not idx:
                continue
            ii = torch.tensor(idx, device=dev)
            pl, pr = pads(s)
            m = ((pl + pr) / 2)[ii]
            loc = quat_apply(quat_conj(pq[ii]), m - plate.data.root_pos_w[ii])
            radial = torch.linalg.norm(loc[:, :2], dim=1)
            rr = torch.tensor([envs[i]["rim_r"] for i in idx], device=dev)
            hh = torch.tensor([envs[i]["rim_h"] for i in idx], device=dev)
            ok = ((radial - rr).abs() < 0.03) & (loc[:, 2] > -0.02) & (loc[:, 2] < hh + 0.03)
            held[idx, k] = ok.cpu().numpy()
            l6 = arms[s].data.body_pose_w[ii, B[s]["link_6"], 3:]
            relq = quat_mul(quat_conj(l6), pq[ii])
            if r_link is None:
                r_link = torch.zeros(n, 4, device=dev)
            for row, i in enumerate(idx):
                if k == sched[i]["win"][0]:
                    r_link[i] = relq[row]
            ang = 2 * torch.acos((relq * r_link[ii]).sum(1).abs().clamp(max=1.0))
            rel[idx, k] = torch.rad2deg(ang).cpu().numpy()
            eff = arms[s].data.applied_torque[ii][:, F[s]].abs().mean(1)
            force[idx, k] = eff.cpu().numpy()

    results = []
    for i, (e, x) in enumerate(zip(envs, sched)):
        a, b = x["win"]
        w = slice(a, b)
        held_all = bool(held[i, w].all())
        drop_tick = None if held_all else int(a + np.argmax(~held[i, w]))
        max_tilt = float(np.nanmax(tilt[i, w]))
        max_rel = float(np.nanmax(rel[i, w])) if e["case"] == "twist" else None
        ok = held_all and (max_tilt <= TILT_MAX_DEG if e["case"] == "replay" else max_rel <= REL_ROT_MAX_DEG)
        results.append({"case": e["case"], "placement": e["placement"], "variant": e["variant"],
                        "plate": e["plate"], "trial": e["trial"],
                        "pass": bool(ok), "held_whole_window": held_all,
                        "drop_s_after_window_start": None if drop_tick is None else (drop_tick - a) / 30,
                        "window_s": (b - a) / 30, "max_tilt_deg": max_tilt, "max_rel_rot_deg": max_rel,
                        "median_finger_force_n": float(np.nanmedian(force[i, w])),
                        "calibration": calib[i], "physics_applied": e["physics_applied"],
                        "torsional_patch_prims": e.get("torsional_patch_prims"),
                        "torsional_patch_error": e.get("torsional_patch_error"),
                        "tilt_curve_deg": np.round(tilt[i, max(0, x["k_close"] - 15):x["len"]], 1).tolist()})
    summary = {}
    for r in results:
        key = (r["variant"], r["case"] if r["placement"] == "matched" else "replay_ideal", r["plate"])
        s = summary.setdefault(key, {"trials": 0, "passed": 0, "held": 0, "max_tilt_deg": [], "max_rel_rot_deg": []})
        s["trials"] += 1
        s["passed"] += r["pass"]
        s["held"] += r["held_whole_window"]
        s["max_tilt_deg"].append(round(r["max_tilt_deg"], 1))
        if r["max_rel_rot_deg"] is not None:
            s["max_rel_rot_deg"].append(round(r["max_rel_rot_deg"], 1))
    table = []
    for (variant, case, p), s in sorted(summary.items()):
        need = math.ceil(PASS_TRIALS / 10 * s["trials"])
        table.append({"variant": variant, "case": case, "plate": p, **s, "required": need,
                      "pass": s["passed"] >= need})
    version_rows = [t for t in table if t["variant"] == "version" and t["case"] in ("replay", "twist")]
    out = {
        "test": "rim_pinch_hold_test", "version": version, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "criteria": {"tilt_max_deg": TILT_MAX_DEG, "rel_rot_max_deg": REL_ROT_MAX_DEG,
                     "pass_trials_of_10": PASS_TRIALS, "settle_ticks": SETTLE_TICKS, "jitter": JITTER,
                     "twist": {"program": TWIST, "speed_rad_per_tick": TWIST_SPEED}},
        "version_pass": all(t["pass"] for t in version_rows),
        "per_plate": table, "trials": results, "wall_s": time.time() - started,
        "real_reference": {p: {k: refs[p][k] for k in ("episode", "arm", "carry_s", "grip_while_held",
                                                       "real_tilt_median_deg", "real_tilt_p90_deg",
                                                       "real_tilt_max_deg")} for p in refs},
    }
    (args.out / "result.json").write_text(json.dumps(out, indent=1))
    for t in table:
        print(f"{t['variant']:22s} {t['case']:7s} {t['plate']:20s} {t['passed']}/{t['trials']} "
              f"held {t['held']} tilt {t['max_tilt_deg']} rel {t['max_rel_rot_deg']} -> {'PASS' if t['pass'] else 'FAIL'}",
              flush=True)
    print("VERSION", "PASS" if out["version_pass"] else "FAIL", flush=True)
    import os
    os._exit(0)  # as run_reset_policy_verifier.py: Isaac's app.close() can hang and would keep the GPU lock


def quat_apply(q, v):
    """Rotate v (n,3) by quaternions q (n,4) wxyz."""
    import torch
    w, xyz = q[:, :1], q[:, 1:]
    t = 2 * torch.cross(xyz, v, dim=1)
    return v + w * t + torch.cross(xyz, t, dim=1)


def quat_conj(q):
    return q * q.new_tensor([1, -1, -1, -1])


def quat_mul(a, b):
    import torch
    w1, x1, y1, z1 = a.unbind(1)
    w2, x2, y2, z2 = b.unbind(1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


if __name__ == "__main__":
    main()
