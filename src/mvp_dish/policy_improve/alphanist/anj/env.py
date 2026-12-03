"""AlphaNIST-J environment: MultiAssetDishEnv on the jam-station instrument, with the demo-pattern task.

Subclass of alphanist/multi_env.MultiAssetDishEnv (never edited). __init__ and reset are adapted copies; the
observation (864 points, 30-D proprio), the 7-D action, PPO and the reset bank/SGS machinery are unchanged.
Instrument parity (record_runner.py is the reference; values come from the config, see config/anj_v1.yaml):
  robot USD collision_v2; physics dt 1/240 s, 8 steps per 30 Hz tick; joint step <= 0.08 rad/tick and finger step
  <= 5 mm/tick around the measured joint (env.step's joint_delta / gripper_delta); YAM actuator velocity limits
  (100, i.e. not overridden); pad material 1.6/1.3, combine max, restitution 0 (average); object mass/friction as
  apply_scene_physics with the instrument tuning; kinematic yawed bins; same scene config, arm bases and table.
Task changes: bin-side arm only (layout.py), both arms start from the real start pool (start_pool.py) and the idle
arm holds its start, demo outcome rules (outcome.py), 30 objects incl. bowls/cups (assignment.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from alphanist.active_arm import ActiveArm  # noqa: E402
from alphanist.curriculum import REACH_FAMILIES, ResetBank, configured_families  # noqa: E402
from alphanist.geometry import MeshFootprints, usd_geometry  # noqa: E402
from alphanist.layout import slot_pairs  # noqa: E402
from alphanist.multi_env import MultiAssetDishEnv  # noqa: E402
from alphanist.paired_sampler import PairedSuccessGuidedSampler  # noqa: E402
from anj import roots  # noqa: E402
from anj.assignment import slot_pair_indices  # noqa: E402
from anj.catalog import verifier_points  # noqa: E402
from anj.layout import (modes_for_arms, object_bin_boxes, quat_yaw, sample_layouts_anj, sample_layouts_nearest,  # noqa: E402
                        yaw_from_quat)
from anj.outcome import AnJOutcome, opening_tensor, points_tensor  # noqa: E402
from anj.start_pool import StartPool  # noqa: E402

OPEN = -0.0475
BANK_FORMAT = "anj_bank_v1"
# Settings a reset bank was proven under; a bank prepared with different values is rejected.
BANK_ENV_KEYS = ("robot_usd", "physics_dt", "decimation", "pad_static_friction", "pad_dynamic_friction",
                 "arm_velocity_limit", "gripper_velocity_limit", "table_z", "layout", "joint_delta", "gripper_delta",
                 "start_pool", "object_physics", "arm", "randomization", "start_mode",
                 "override_actuator_velocity_limits")


def front_camera_quat(position, target) -> list:
    """OpenGL camera quaternion (wxyz) at `position` looking at `target` with world +z up."""
    from anj.fk import mat_to_quat
    forward = np.asarray(target, float) - np.asarray(position, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return mat_to_quat(np.stack([right, up, -forward], 1)).tolist()


def robot_cloud_cache_path(cache_dir, robot_digest: str, per_link: int) -> Path:
    return Path(cache_dir) / f"robot_cloud_{robot_digest[:16]}_{per_link}.pt"


def apply_object_physics(stage, prim_path: str, physics: dict) -> dict:
    """reset_manager.physics.apply_scene_physics for one spawned object (PrimRange instead of a stage traversal)."""
    from pxr import Usd, UsdPhysics
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"missing spawned object prim: {prim_path}")
    materials = [p for p in Usd.PrimRange(prim) if p != prim and p.HasAPI(UsdPhysics.MaterialAPI)]
    if len(materials) != 1:
        raise ValueError(f"expected one physics material under {prim_path}, found {len(materials)}")
    mass = UsdPhysics.MassAPI(prim).GetMassAttr()
    if not mass.IsValid():
        raise ValueError(f"missing mass API on {prim_path}")
    material = UsdPhysics.MaterialAPI(materials[0])
    mass.Set(float(physics["mass_kg"]))
    material.GetStaticFrictionAttr().Set(float(physics["static_friction"]))
    material.GetDynamicFrictionAttr().Set(float(physics["dynamic_friction"]))
    return {"prim_path": prim_path, "material_path": str(materials[0].GetPath()),
            **{k: physics[k] for k in ("mass_kg", "static_friction", "dynamic_friction")}}


class AnJDishEnv(MultiAssetDishEnv):
    def __init__(self, config, curriculum=None, *, render=False, allow_unprepared=False, load_bank=True,
                 sample_observations=True):
        from isaaclab.app import AppLauncher
        started = time.monotonic()
        self.config, self.device = config, config["device"]
        if config["arm"] not in ("bin_side", "nearest"):
            raise ValueError("AlphaNIST-J arm must be bin_side (anj_v1 layouts) or nearest (the old AlphaNIST layout)")
        if config.get("start_mode", "pool") not in ("pool", "rest"):
            raise ValueError("start_mode must be pool (real first frames) or rest (the old default pose)")
        self.num_envs, self.dt = config["num_envs"], config["physics_dt"] * config["decimation"]
        self.max_episode_length = round(config["episode_seconds"] / self.dt)
        self.app = AppLauncher(argparse.Namespace(headless=os.environ.get("ALPHANIST_GUI") != "1", enable_cameras=render,
                                                  device=self.device,
                                                  experience="", kit_args="", livestream=0, xr=False, verbose=False,
                                                  info=False)).app
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.scene import InteractiveScene
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.sim import SimulationContext
        from isaaclab.sim.utils import bind_physics_material
        from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg
        from yamlab.robot.yam import ROBOT
        assignment = config["_assets"]
        self.assets, self.bin_assets = assignment["plates"], assignment["bins"]
        self.pairs = torch.tensor(assignment["pairs"], device=self.device, dtype=torch.long)
        if config.get("slot_pair_indices") is None:  # ~2/3 of slots on the 13 jam objects
            config["slot_pair_indices"] = slot_pair_indices(self.num_envs, assignment["pairs"], assignment["jam_objects"],
                                                            assignment["jam_fraction"])
        self.pair_index = slot_pairs(self.num_envs, len(self.pairs), config["slot_pair_indices"], self.device)
        self.asset_index, self.bin_index = self.pairs[self.pair_index].unbind(-1)
        sequence = self.pair_index.cpu().tolist()
        plate_paths = [self.assets[assignment["pairs"][i][0]]["usd"] for i in sequence]
        bin_paths = [self.bin_assets[assignment["pairs"][i][1]]["usd"] for i in sequence]
        self.sim = SimulationContext(sim_utils.SimulationCfg(dt=config["physics_dt"], render_interval=config["decimation"],
                                                             device=self.device,
                                                             physx=sim_utils.PhysxCfg(**config.get("physx", {}))))
        scene_cfg = YamBimanualSceneCfg(num_envs=self.num_envs, env_spacing=config["env_spacing"], replicate_physics=False)
        cameras = config.get("render_cameras", ["top_camera"]) if render else []
        if "front_camera" in cameras:  # diagnostic only (diag_grasp.py): looks back at the arms from beyond the table
            from isaaclab.sensors import TiledCameraCfg
            scene_cfg.front_camera = scene_cfg.top_camera.replace(prim_path="{ENV_REGEX_NS}/FrontCamera",
                offset=TiledCameraCfg.OffsetCfg(pos=tuple(config.get("front_camera_pos", (0.95, 0.0, 1.30))),
                                                rot=tuple(front_camera_quat(config.get("front_camera_pos", (0.95, 0.0, 1.30)),
                                                                            config.get("front_camera_target", (0.55, 0.0, 0.76)))),
                                                convention="opengl"))
        for camera in ("top_camera", "left_wrist_camera", "right_wrist_camera"):
            if camera not in cameras:
                setattr(scene_cfg, camera, None)
        for side in ("left", "right"):
            arm_cfg = getattr(scene_cfg, side + "_arm")
            arm_cfg.spawn.usd_path = config["robot_usd"]
            if config.get("override_actuator_velocity_limits", False):  # the instrument does not override them
                for name, actuator in arm_cfg.actuators.items():
                    actuator.velocity_limit_sim = (config["gripper_velocity_limit"] if "gripper" in name
                                                   else config["arm_velocity_limit"])
        fast = config.get("fast_authoring", True)
        spawn_mode = config.get("spawn_mode", "unique" if fast else "stock")
        pad = config["pad_material"]
        self.applied_physics = []
        physics_by_usd = {a["usd"]: a["physics"] for a in self.assets}

        def author_pads(arm_root):
            """The serrated pad material on both fingers of one arm (Isaac Lab material + nested physics binding)."""
            for finger in ("left_finger", "right_finger"):
                path = f"{arm_root}/arm/{finger}"
                material = sim_utils.RigidBodyMaterialCfg(static_friction=config["pad_static_friction"],
                    dynamic_friction=config["pad_dynamic_friction"], friction_combine_mode=pad["friction_combine_mode"],
                    restitution=pad["restitution"], restitution_combine_mode=pad["restitution_combine_mode"])
                material.func(path + "/" + pad["name"], material)
                bind_physics_material(path, path + "/" + pad["name"])

        def author_bin(prim_path):
            sim_utils.define_rigid_body_properties(prim_path,
                sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True))

        def author_object(prim_path, usd):
            if config.get("object_physics", "instrument") == "instrument":
                self.applied_physics.append(apply_object_physics(sim_utils.get_current_stage(), prim_path,
                                                                 physics_by_usd[usd]))

        if fast:
            # Author everything at spawn time, before the per-env copies and before the physics scene exists:
            # the pads on env_0's arms before the Cloner copies them, the bin flags and object physics on the
            # templates before they are copied to the envs. After the scene exists every Usd edit is slow
            # (~4.8 s per env for the old loop; a post-scene Sdf copy of the same specs stalled for >5 min).
            from anj.fast_spawn import clone_with_source_hook
            for side in ("left", "right"):
                getattr(scene_cfg, side + "_arm").spawn.func = clone_with_source_hook(author_pads)
        if spawn_mode in ("unique", "per_env_timed"):
            # One template per distinct USD (30 objects, 2 bins) and an explicit env -> template map; the stock
            # MultiUsdFileCfg makes one template per env (4096 USD loads, then a 20+ min clone/delete).
            # per_env_timed reproduces the stock one-template-per-env cost with timing lines (a probe).
            from anj.fast_spawn import assigned_usd_cfg
            dedup = spawn_mode == "unique"
            plate_spawn = assigned_usd_cfg(plate_paths, dedup=dedup, activate_contact_sensors=True,
                                           template_hook=author_object if fast else None)
            bin_spawn = assigned_usd_cfg(bin_paths, dedup=dedup,
                                         template_hook=(lambda proto, usd: author_bin(proto)) if fast else None)
        else:  # the original path (kept for check_authoring.py)
            plate_spawn = sim_utils.MultiUsdFileCfg(usd_path=plate_paths, random_choice=False, activate_contact_sensors=True)
            bin_spawn = sim_utils.MultiUsdFileCfg(usd_path=bin_paths, random_choice=False)
        scene_cfg.policy_plate = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/PolicyPlate", spawn=plate_spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.49, .32, config["table_z"] + .003)))
        scene_cfg.policy_bin = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/PolicyBin", spawn=bin_spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.75, 0., config["table_z"] + .001)))
        scene_cfg.plate_support = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/PolicyPlate", update_period=0.,
                                                   filter_prim_paths_expr=["{ENV_REGEX_NS}/PolicyBin"])
        # Finger contact defines "holding" for the gripper-width rule (outcome.py).
        scene_cfg.plate_grip = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/PolicyPlate", update_period=0.,
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/{side}/arm/{finger}"
                                    for side in ("LeftArm", "RightArm") for finger in ("left_finger", "right_finger")])
        clock = time.monotonic()
        self.timings = {"app_s": round(clock - started, 1)}
        self.scene = InteractiveScene(scene_cfg)
        self.timings["scene_s"] = round(time.monotonic() - clock, 1)
        self.origins = self.scene.env_origins
        self.left, self.right = self.scene["left_arm"], self.scene["right_arm"]
        self.plate, self.bin = self.scene["policy_plate"], self.scene["policy_bin"]
        self.support_sensor, self.grip_sensor = self.scene["plate_support"], self.scene["plate_grip"]
        stage = sim_utils.get_current_stage()
        clock = time.monotonic()
        if not fast:  # the original per-env loop (Usd-level edits after the scene exists: ~4.8 s per env at 4096)
            for index in range(self.num_envs):
                author_bin(f"/World/envs/env_{index}/PolicyBin")
                for side in ("LeftArm", "RightArm"):
                    author_pads(f"/World/envs/env_{index}/{side}")
                author_object(f"/World/envs/env_{index}/PolicyPlate", plate_paths[index])
        self.timings["authoring_s"] = round(time.monotonic() - clock, 1)
        clock = time.monotonic()
        self.sim.reset()
        self.scene.reset()
        self.timings["sim_reset_s"] = round(time.monotonic() - clock, 1)
        for index, pair in enumerate(sequence):
            for leaf, path in (("PolicyPlate", self.assets[assignment["pairs"][pair][0]]["usd"]),
                               ("PolicyBin", self.bin_assets[assignment["pairs"][pair][1]]["usd"])):
                prim = stage.GetPrimAtPath(f"/World/envs/env_{index}/{leaf}")
                if not any(spec.layer.identifier == path for spec in prim.GetPrimStack()):
                    raise RuntimeError(f"{leaf} geometry/spawner assignment mismatch in environment {index}")
        self._post_scene_setup(config, curriculum, arm_positions=[ROBOT.arm_position(side) for side in ("left", "right")],
                               load_bank=load_bank, allow_unprepared=allow_unprepared,
                               sample_observations=sample_observations)
        if sample_observations:
            self._sample_robot_cloud(sim_utils, config)
            self._save_robot_cloud(config)
        self.reset()
        for _ in range(config["settle_steps"]):
            self.physics_step()
        self.outcome.reset(self.env_ids)
        self.timings["total_init_s"] = round(time.monotonic() - started, 1)
        print("ANJ_ENV_TIMINGS " + json.dumps(self.timings), flush=True)

    def _post_scene_setup(self, config, curriculum, *, arm_positions, load_bank, allow_unprepared, sample_observations):
        """Everything after the scene exists (CPU-testable with stand-in articulations: tests/test_env_cpu.py)."""
        assignment = config["_assets"]
        self.env_ids = torch.arange(self.num_envs, device=self.device)
        self.arm_index = torch.ones_like(self.env_ids)
        self.other_index = torch.zeros_like(self.env_ids)
        self.arm = ActiveArm(self.left, self.right, self.arm_index)
        self.other_arm = ActiveArm(self.left, self.right, self.other_index)
        self.arm_positions = torch.tensor(arm_positions, device=self.device, dtype=torch.float32)
        self.arm_joint_ids = [self.arm.joint_names.index(f"joint{i}") for i in range(1, 7)]
        self.finger_ids = [self.arm.joint_names.index(name) for name in ("left_finger", "right_finger")]
        self.left_finger_id = self.arm.joint_names.index("left_finger")
        self.eef_id = self.other_eef_id = self.arm.body_names.index("link_6")
        self.arm_start_pool = None  # the old pool (alphanist/arm_starts.py) is replaced by the real start pool
        self.start_pool = self.pool_points = None
        if config.get("start_mode", "pool") == "pool":
            self.start_pool = StartPool(config["start_pool"], config.get("jam_start_fraction", 1 / 3))
            self.pool_rng = np.random.default_rng(config["seed"])
            self.pool_points = torch.as_tensor(self.start_pool.points, device=self.device)  # (P, 2, S, 3)
        self.start_q = self.left.data.default_joint_pos.clone()[:, None].repeat(1, 2, 1)  # (N, 2 arms, J)
        self.bounds = torch.tensor([a["bounds_m"] for a in self.assets], device=self.device)
        self.all_bin_bounds = torch.tensor([a["bounds_m"] for a in self.bin_assets], device=self.device)
        self.bin_bounds = self.all_bin_bounds[self.bin_index]
        self.openings = opening_tensor([b["opening"] for b in self.bin_assets], self.device)
        points, centres = zip(*(verifier_points(a) for a in self.assets))
        self.verifier_points, self.verifier_centres = points_tensor(points, centres, self.device)
        self.upright = torch.tensor([a["type"] != "plate" for a in self.assets], device=self.device)
        self.bank_entries = torch.full_like(self.env_ids, -1)
        self.auto_reset, self.update_sampler, self.force_ordinary = True, True, False
        self.finished = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.episode_length_buf = torch.zeros_like(self.env_ids)
        self.last_action = torch.zeros(self.num_envs, 7, device=self.device)
        self.joint_target = self.arm.data.default_joint_pos.clone()
        self.pickup_position = torch.zeros(self.num_envs, 3, device=self.device)
        self.bin_mode = torch.zeros_like(self.env_ids)
        outcome = dict(config["outcome"])
        if outcome.pop("containment_geometry", "opening") != "opening":
            raise ValueError("AlphaNIST-J containment is the verifier's bin-opening rule (containment_geometry: opening)")
        geometry_batch = outcome.pop("geometry_batch_size", 1024)
        self.outcome = AnJOutcome(self.num_envs, self.dt, self.device, table_z=config["table_z"], **outcome)
        plate_geometry = [usd_geometry(a, config["points"]["dish"], self.device, config.get("geometry_cache"))
                          for a in self.assets]
        self.footprints = MeshFootprints([g[0] for g in plate_geometry], self.device, batch_size=geometry_batch)
        self.num_points = None
        if sample_observations:
            bin_geometry = [usd_geometry(a, config["points"]["bin"], self.device, config.get("geometry_cache"))
                            for a in self.bin_assets]
            self.dish_points = torch.stack([g[1] for g in plate_geometry])
            self.bin_points = torch.stack([g[1] for g in bin_geometry])
        self.families = configured_families(curriculum or {"families": REACH_FAMILIES})
        self.bank = self.sampler = None
        if load_bank and curriculum and Path(curriculum["bank"]).is_file():
            self.bank = ResetBank(torch.load(curriculum["bank"], map_location="cpu", weights_only=False), self.device,
                                  require_all=not curriculum.get("allow_missing_groups", False))
            metadata = self.bank.metadata
            if (metadata.get("anj_format") != BANK_FORMAT or metadata["assignment_sha256"] != assignment["sha256"]
                    or self.bank.families != self.families):
                raise ValueError("reset bank and AlphaNIST-J assignment/curriculum differ")
            for key in BANK_ENV_KEYS:
                saved, current = metadata["env_config"].get(key), config.get(key)
                if key in ("robot_usd", "start_pool"):  # host-portable: compare paths relative to the asset root
                    saved, current = roots.relative_to_assets(saved), roots.relative_to_assets(current)
                if saved != current:
                    raise ValueError(f"reset bank environment mismatch: {key}")
            self.sampler = PairedSuccessGuidedSampler(self.bank, self.pair_index, device=self.device,
                history=curriculum["history"], floor=curriculum["floor"], seed=config["seed"],
                uniform=curriculum.get("uniform", False), uniform_mix=curriculum.get("uniform_mix", 0.),
                success_offset=curriculum.get("success_offset", 0.),
                success_estimator=curriculum.get("success_estimator", "entry"),
                pair_refine_min_episodes=curriculum.get("pair_refine_min_episodes", 32))
        elif not allow_unprepared:
            raise FileNotFoundError("prepare the AlphaNIST-J reset bank before training (train_anj.py --mode prepare)")

    # ------------------------------------------------------------------ geometry cache for the collection expert
    def _save_robot_cloud(self, config):
        cache = config.get("geometry_cache")
        if not cache:
            return
        digest = hashlib.sha256(Path(config["robot_usd"]).read_bytes()).hexdigest()
        path = robot_cloud_cache_path(cache, digest, config["points"]["robot_per_link"])
        if path.exists():
            # Use the cached cloud so every host (and the collection expert) sees identical robot points; a fresh
            # Isaac sample can differ between GPUs/RNG streams.
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["robot_body_ids"].tolist() != list(self.robot_body_ids) or saved["body_names"] != list(self.arm.body_names):
                raise RuntimeError(f"robot cloud cache {path} has a different link order")
            if not torch.equal(saved["robot_points"], self.robot_points.cpu()):
                print(f"ANJ_ROBOT_CLOUD using cached points {path.name} (fresh sample differs)", flush=True)
            self.robot_points = saved["robot_points"].to(self.device)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        # link_6 twist in the observation is body_state_w[7:13]: centre-of-mass velocity; the expert needs the offset.
        com = getattr(self.left.data, "body_com_pos_b", None)
        com = (com[0, self.eef_id].cpu() if com is not None else torch.zeros(3))
        torch.save({"robot_points": self.robot_points.cpu(), "robot_body_ids": torch.tensor(self.robot_body_ids),
                    "body_names": list(self.arm.body_names), "joint_names": list(self.arm.joint_names),
                    "robot_sha256": digest, "link6_com_b": com}, temporary)
        temporary.replace(path)

    # ------------------------------------------------------------------ resets
    def start_joint_pos(self):
        """(N, 6) episode start of the active arm."""
        return self.start_q[self.env_ids, self.arm_index][:, self.arm_joint_ids]

    def _full_q(self, joints6: torch.Tensor) -> torch.Tensor:
        q = self.left.data.default_joint_pos[: len(joints6)].clone()
        q[:, self.arm_joint_ids] = joints6
        q[:, self.finger_ids] = OPEN
        return q

    def _layout(self, ids, arm_indices=None, layout_overrides=None):
        if self.config["arm"] == "nearest":
            # The old AlphaNIST layout (alphanist/layout.sample_layouts, env.randomization): plate and bin boxes,
            # the arm nearest the pickup, no bin yaw; the bin sits on the table. Batched draws, same distribution.
            layout = dict(self.config["randomization"], table_z=self.config["table_z"])
            layout.update(layout_overrides or {})
            arms = None if arm_indices is None else torch.as_tensor(arm_indices, device=self.device)
            obj, bins, arm = sample_layouts_nearest(self.bounds[self.asset_index[ids]], self.bin_bounds[ids], layout,
                                                    self.arm_positions, arm_indices=arms)
            zeros = torch.zeros(len(ids), device=self.device)
            return obj, bins, zeros, arm, torch.zeros_like(arm)
        modes = None
        if arm_indices is not None:  # SGS asks for an arm: left -> left bin; right -> centre or right bin
            modes = modes_for_arms(torch.as_tensor(arm_indices, device=self.device), self.config["layout"])
        obj, bins, yaw, arm, mode = sample_layouts_anj(self.bounds[self.asset_index[ids]], self.bin_bounds[ids],
                                                       self.config["layout"], self.arm_positions,
                                                       table_z=self.config["table_z"], modes=modes)
        return obj, bins, yaw, arm, mode

    def _draw_starts(self, obj, bins, yaw, ids):
        """Pool frame per slot (both arms), redrawn until no surface sample touches the object or bin box."""
        clearance = self.config.get("start_clearance", 0.015)
        low, high = object_bin_boxes(obj, self.bounds[self.asset_index[ids]], bins, self.bin_bounds[ids], yaw, clearance)
        index = torch.as_tensor(self.start_pool.draw(len(ids), self.pool_rng), device=self.device)
        for _ in range(256):
            pts = self.pool_points[index].flatten(1, 2)
            blocked = ((pts[:, :, None] >= low[:, None]) & (pts[:, :, None] <= high[:, None])).all(-1).any((1, 2))
            if not bool(blocked.any()):
                return index
            redraw = blocked.nonzero().flatten()
            index[redraw] = torch.as_tensor(self.start_pool.draw(len(redraw), self.pool_rng), device=self.device)
        raise RuntimeError(f"{int(blocked.sum())} start poses touch their object or bin after 256 draws")

    def reset(self, ids=None, *, ordinary=False, bank_entries=None, asset_indices=None, arm_indices=None,
              layout_overrides=None, perturb_arms=None):
        ids = self.env_ids if ids is None else ids
        if not len(ids):
            return
        ordinary = ordinary or self.force_ordinary or self.bank is None
        if not ordinary and self.sampler.cached_size != len(self.sampler.pair):
            entry = (self.sampler.sample_for_pairs(self.pair_index[ids]) if bank_entries is None
                     else torch.as_tensor(bank_entries, device=self.device))
            if entry.shape != ids.shape or bool(((entry < 0) | (entry >= len(self.sampler.pair))).any()):
                raise ValueError("invalid reset sampling identities")
            if bool((self.sampler.pair[entry] != self.pair_index[ids]).any()):
                raise ValueError("explicit reset entries do not match the slots object/bin geometry")
            procedural = entry >= len(self.bank)
            if bool(procedural.any()):
                selected = ids[procedural]
                self.reset(selected, ordinary=True, arm_indices=self.sampler.entry_labels["arm_index"][entry[procedural]])
                self.bank_entries[selected] = entry[procedural]
            ids, bank_entries = ids[~procedural], entry[~procedural]
            if not len(ids):
                return
        if not ordinary:
            entry = (self.sampler.sample_for_pairs(self.pair_index[ids]) if bank_entries is None
                     else torch.as_tensor(bank_entries, device=self.device))
            if entry.shape != ids.shape or bool((self.bank.tensors["pair_index"][entry] != self.pair_index[ids]).any()):
                raise ValueError("explicit reset entries do not match the slots object/bin geometry")
            self.bank_entries[ids] = entry
            self.restore({key: value[entry] for key, value in self.bank.tensors.items()}, ids)
        else:
            obj, bins, yaw, arms, mode = self._layout(ids, arm_indices, layout_overrides)
            if self.start_pool is None:  # start_mode rest: both arms at the robot default (the old AlphaNIST start)
                q_both = self.left.data.default_joint_pos[ids][:, None].repeat(1, 2, 1).clone()
            else:
                pool = self._draw_starts(obj, bins, yaw, ids)
                starts = torch.as_tensor(self.start_pool.joint_pos, device=self.device)[pool]  # (n, 2, 6)
                q_both = torch.stack([self._full_q(starts[:, s]) for s in range(2)], 1)  # (n, 2, J)
            self._set_arms(ids, arms)
            self.bin_mode[ids] = mode
            self.start_q[ids] = q_both
            self.bank_entries[ids] = -1
            self.pickup_position[ids] = obj
            for side, arm in enumerate((self.left, self.right)):
                q = q_both[:, side]
                arm.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
                arm.set_joint_position_target(q, env_ids=ids)
                arm.reset(ids)
            self.joint_target[ids] = q_both[torch.arange(len(ids), device=self.device), arms]
            state = torch.zeros(len(ids), 13, device=self.device)
            state[:, 3] = 1
            state[:, :3] = obj + self.origins[ids]
            self._write_objects(ids, state)
            bin_state = torch.zeros_like(state)
            bin_state[:, 3:7] = quat_yaw(yaw)
            bin_state[:, :3] = bins + self.origins[ids]
            self.bin.write_root_state_to_sim(bin_state, env_ids=ids)
            self.bin.reset(ids)
        self.support_sensor.reset(ids)
        self.grip_sensor.reset(ids)
        self.episode_length_buf[ids] = 0
        self.last_action[ids] = 0
        self.finished[ids] = False
        self.outcome.reset(ids)

    def snapshot(self, family):
        data = super().snapshot(family)
        data["start_both"] = self.start_q.clone()
        data["bin_mode"] = self.bin_mode.clone()
        return data

    def restore(self, snapshot, ids=None):
        ids = self.env_ids if ids is None else ids
        if bool((snapshot["pair_index"] != self.pair_index[ids]).any()):
            raise ValueError("cannot restore a different object/bin pair into a fixed-geometry slot")
        self._set_arms(ids, snapshot["arm_index"])
        self.start_q[ids] = snapshot["start_both"]
        self.bin_mode[ids] = snapshot["bin_mode"]
        self.arm.write_joint_state_to_sim(snapshot["joint_pos"], snapshot["joint_vel"], env_ids=ids)
        self.arm.set_joint_position_target(snapshot["joint_target"], env_ids=ids)
        self.arm.reset(ids)
        self.joint_target[ids] = snapshot["joint_target"]
        self.pickup_position[ids] = snapshot["pickup_position"]
        state = snapshot["object_state"].clone()
        state[:, :3] += self.origins[ids]
        self._write_objects(ids, state)
        bins = snapshot["bin_state"].clone()
        bins[:, :3] += self.origins[ids]
        self.bin.write_root_state_to_sim(bins, env_ids=ids)
        self.bin.reset(ids)
        # The idle arm holds its own start pose (not the zero/default pose).
        idle = snapshot["start_both"][torch.arange(len(ids), device=self.device), 1 - snapshot["arm_index"]]
        self.other_arm.write_joint_state_to_sim(idle, torch.zeros_like(idle), env_ids=ids)
        self.other_arm.set_joint_position_target(idle, env_ids=ids)
        self.other_arm.reset(ids)
        self.outcome.reset(ids)
        self.last_action[ids] = 0
        self.episode_length_buf[ids] = 0

    # ------------------------------------------------------------------ outcome
    def gripper_state(self):
        """Instrument state: clip(q[left_finger] / OPEN, 0, 1) of the active arm (1 = open)."""
        return (self.arm.data.joint_pos[:, self.left_finger_id] / OPEN).clamp(0, 1)

    def check_outcome(self):
        state = self.object_state()
        support = self.support_sensor.data.force_matrix_w[:, :, :, 2].clamp_min(0).sum((1, 2))
        grip = torch.linalg.vector_norm(self.grip_sensor.data.force_matrix_w, dim=-1).sum((1, 2))
        grippers = torch.stack((self.left.data.body_pose_w[:, self.eef_id, :3],
                                self.right.data.body_pose_w[:, self.eef_id, :3]), 1)
        low, _ = self.footprints.world_bounds(state, self.asset_index)
        opening = {key: value[self.bin_index] for key, value in self.openings.items()}
        return self.outcome.update_anj(state, points_local=self.verifier_points[self.asset_index],
                                       centre_local=self.verifier_centres[self.asset_index], lowest_z=low[:, 2],
                                       bin_pos=self.bin.data.root_pos_w, bin_yaw=yaw_from_quat(self.bin.data.root_quat_w),
                                       opening=opening, grippers=grippers, support=support, grip_force=grip,
                                       gripper_state=self.gripper_state(),
                                       arm_joint_pos=self.arm.data.joint_pos[:, self.arm_joint_ids],
                                       start_joint_pos=self.start_joint_pos(), upright_required=self.upright[self.asset_index],
                                       origin_z=self.origins[:, 2])

    def step(self, actions):
        mode = self.bin_mode.clone()  # before auto-reset replaces finished slots
        obs, reward, done, info = super().step(actions)
        info.update(bin_mode=mode)
        return obs, reward, done, info
