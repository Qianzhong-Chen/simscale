"""Independent Isaac dish rollout pipeline, adapted from the VLA evaluator.

No VLA modules are imported or modified. Asset USDs and dataset calibration
are shared read-only. Slots finish independently; resets happen between waves.
"""
from __future__ import annotations
from collections import deque
import copy
import json
import math
from pathlib import Path
import numpy as np

DT, OPEN = 1 / 120, -0.0475
PROMPT = 'place the mixed dishes into the plastic bin'
SERRATED_USD = Path('/nfs_us/david_chen/yamlab_assets/mvp_dish/vla/yam_xdof_crankshaft_serrated.usd')
DATASET = Path('/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin')
SOURCES = {'top_camera': 'top_camera', 'left_wrist_camera': 'left_camera',
           'right_wrist_camera': 'right_camera'}


class ResetSettlingError(RuntimeError):
    """A sampled layout did not remain stable while physics settled."""


class DishChunkEnv:
    def __init__(self, config):
        import argparse
        from isaaclab.app import AppLauncher
        self.config = config
        self.num_envs = n = config['num_envs']
        self.app = AppLauncher(argparse.Namespace(
            headless=True, enable_cameras=True, device=config['device'], experience='',
            kit_args='', livestream=0, xr=False, verbose=False, info=False)).app
        import cv2
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.scene import InteractiveScene
        from isaaclab.sensors.contact_sensor import ContactSensor, ContactSensorCfg
        from isaaclab.sim import SimulationContext, schemas
        from isaaclab.sim.utils import bind_physics_material, get_current_stage
        from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg
        from yamlab.robot.yam import ROBOT
        from yamlab.utils.perception import intrinsics_to_matrix
        from mvp_dish.real2sim.reset_manager import generate_reset_batch, verify_reset_batch, apply_scene_physics
        self.device = config['device']
        reset_config = dict(config['reset'])
        for key in ('catalog_path', 'background_registry_path'):
            if key in reset_config:
                reset_config[key] = Path(reset_config[key])
        batch = generate_reset_batch(n, base_seed=config['seed'], **reset_config)
        if batch.errors or batch.unplaced or len(batch.scenes) != n:
            raise RuntimeError(f'reset generation failed: {batch.errors}; {batch.unplaced}')
        self.scenes = batch.scenes
        if any(x['status'] != 'pass' for x in verify_reset_batch(self.scenes).results.values()):
            raise RuntimeError('reset preflight failed')
        self.sim = sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4,
                                                                   device=self.device))
        cfg = YamBimanualSceneCfg(num_envs=n, env_spacing=config['env_spacing'], replicate_physics=False)
        robot_usd = config.get('robot_usd') or SERRATED_USD
        if not Path(robot_usd).is_file():
            raise FileNotFoundError('set env.robot_usd to the serrated robot USD')
        for side in ('left_arm', 'right_arm'):
            getattr(cfg, side).spawn.usd_path = str(Path(robot_usd).resolve())
        cfg.top_camera.offset.pos = (0.0865, 0.0, 1.714)
        cfg.top_camera.offset.rot = (0.68301276, 0.18301274, -0.18301272, -0.68301262)
        for sensor in ('left_wrist_camera', 'right_wrist_camera'):
            getattr(cfg, sensor).offset.pos = (-0.0017, 0.069638, 0.073063)
            getattr(cfg, sensor).offset.rot = (0.0, 0.0, 0.906307, 0.422621)
        intrinsics = {name: [] for name in SOURCES}
        for i in range(n):
            background = self.scenes[i].get('background')
            meta = json.loads((DATASET / background['episode_id'] / 'metadata.json').read_text()) if background else None
            for sensor, source in SOURCES.items():
                matrix = (meta['camera_info'][source]['intrinsics']['rgb']['intrinsics_matrix']
                          if meta else intrinsics_to_matrix(ROBOT.camera_intrinsics(sensor.removesuffix('_camera'))))
                intrinsics[sensor].append(np.asarray(matrix, np.float32).reshape(3, 3))
        self.warps = {}
        for sensor, matrices in intrinsics.items():
            reference = min(matrices, key=lambda k: float(k[0, 0]))
            getattr(cfg, sensor).spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=reference.reshape(-1).tolist(), width=640, height=480,
                f_stop=0., projection_type='pinhole', lock_camera=False)
            self.warps[sensor] = []
            for matrix in matrices:
                scale = float(reference[0, 0] / matrix[0, 0])
                self.warps[sensor].append(np.asarray([[scale, 0, 320*(1-scale)],
                                                     [0, scale, 240*(1-scale)]], np.float32))
        self.robot = robot = InteractiveScene(cfg)
        self.origins = robot.env_origins.cpu().numpy()
        self.objects, self.sensors = [[] for _ in range(n)], [[] for _ in range(n)]
        self.bins = []
        for i, spec in self.scenes.items():
            env_path = f'/World/envs/env_{i}'
            for arm in ('LeftArm', 'RightArm'):
                for finger in ('left_finger', 'right_finger'):
                    link = f'{env_path}/{arm}/arm/{finger}'
                    material_path = link + '/serratedPadMaterial'
                    pad = sim_utils.RigidBodyMaterialCfg(static_friction=1.6, dynamic_friction=1.3,
                        restitution=0., friction_combine_mode='max', restitution_combine_mode='average')
                    pad.func(material_path, pad)
                    bind_physics_material(link, material_path)
            if spec['background'] is not None:
                bg = sim_utils.UsdFileCfg(usd_path=spec['background']['usd'])
                bg.func(f'{env_path}/VideoDerivedBackground', bg)
            bin_cfg = sim_utils.UsdFileCfg(usd_path=spec['bin']['usd'])
            bin_cfg.func(f'{env_path}/PolicyBin', bin_cfg, translation=tuple(spec['bin']['position_m']))
            schemas.define_rigid_body_properties(f'{env_path}/PolicyBin',
                sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True))
            self.bins.append(RigidObject(RigidObjectCfg(prim_path=f'{env_path}/PolicyBin', spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(spec['bin']['position_m'])))))
            paths = {entry['instance_id']: f"{env_path}/PolicyObject_{entry['instance_id']}" for entry in spec['objects']}
            for entry in spec['objects']:
                yaw = entry['yaw_rad']
                path = paths[entry['instance_id']]
                self.objects[i].append(RigidObject(RigidObjectCfg(prim_path=path,
                    spawn=sim_utils.UsdFileCfg(usd_path=entry['usd'], activate_contact_sensors=True),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(entry['position_m']),
                        rot=(math.cos(yaw/2), 0, 0, math.sin(yaw/2))))))
                filters = [f'{env_path}/PolicyBin', *(p for name, p in paths.items() if name != entry['instance_id'])]
                self.sensors[i].append(ContactSensor(ContactSensorCfg(prim_path=path,
                    update_period=0., filter_prim_paths_expr=filters)))
            apply_scene_physics(get_current_stage(), spec, paths)
        self.max_objects = config['reset']['number_of_objects']
        self.episode_steps = round(config['episode_seconds'] * 30)
        self.wave = 0
        sim.reset()
        self.reset()
        self.privileged_dim = self.privileged_state().shape[1]

    def _physics_step(self, render=False):
        self.robot.write_data_to_sim()
        for obj in self.bins:
            obj.write_data_to_sim()
        for group in self.objects:
            for obj in group:
                obj.write_data_to_sim()
        self.sim.step(render=render)
        self.robot.update(DT)
        for obj in self.bins:
            obj.update(DT)
        for group in self.objects:
            for obj in group:
                obj.update(DT)
        for group in self.sensors:
            for sensor in group:
                sensor.update(DT)

    def reset(self, count=None):
        """Start up to N new trajectories. Inactive spare slots never enter data."""
        attempts = self.config.get('reset_max_attempts', 1)
        if attempts < 1:
            raise ValueError('reset_max_attempts must be positive')
        for attempt in range(attempts):
            try:
                return self._reset_once(count)
            except ResetSettlingError:
                if attempt+1 >= attempts:
                    raise
                # An unsuccessful reset has produced no training/cache samples.
                # Advance its seed so the retry samples a different layout.
                self.wave += 1
                print(f'Resampling unstable reset layout (attempt {attempt+2}/{attempts})', flush=True)

    def _reset_once(self, count=None):
        import torch
        from mvp_dish.real2sim.reset_manager import resample_reset
        count = self.num_envs if count is None else count
        if not 1 <= count <= self.num_envs:
            raise ValueError('reset count must be within vector batch size')
        self.robot.reset()
        for i, spec in self.scenes.items():
            if self.wave:
                spec = copy.deepcopy(spec)
                spec['seed'] = self.config['seed'] + self.wave * self.num_envs + i
                self.scenes[i] = resample_reset(spec)
            bin_state = self.bins[i].data.default_root_state.clone()
            bin_state[0, :3] = torch.tensor(self.scenes[i]['bin']['position_m'], device=self.device) + self.robot.env_origins[i]
            bin_state[0, 3:7] = bin_state.new_tensor([1, 0, 0, 0])
            bin_state[:, 7:] = 0
            self.bins[i].write_root_state_to_sim(bin_state)
            self.bins[i].reset()
            for obj, entry in zip(self.objects[i], self.scenes[i]['objects']):
                state = obj.data.default_root_state.clone()
                state[0, :3] = torch.tensor(entry['position_m'], device=self.device) + self.robot.env_origins[i]
                yaw = entry['yaw_rad']
                state[0, 3:7] = state.new_tensor([math.cos(yaw/2), 0, 0, math.sin(yaw/2)])
                state[:, 7:] = 0
                obj.write_root_state_to_sim(state)
                obj.reset()
        for side in ('left', 'right'):
            arm = self.robot[f'{side}_arm']
            q = arm.data.default_joint_pos.clone()
            for finger in ('left_finger', 'right_finger'):
                q[:, arm.joint_names.index(finger)] = OPEN
            arm.write_joint_state_to_sim(q, torch.zeros_like(q))
            arm.set_joint_position_target(q)
        for step in range(self.config.get('settle_steps', 60)):
            self._physics_step(render=step == self.config.get('settle_steps', 60) - 1)
        for i in range(count):
            for obj, entry in zip(self.objects[i], self.scenes[i]['objects']):
                expected = np.asarray(entry['position_m']) + self.origins[i]
                if np.linalg.norm(obj.data.root_pos_w[0].cpu().numpy()[:2] - expected[:2]) > .025:
                    raise ResetSettlingError(f'reset object in slot {i} moved during settling')
        self.running = np.arange(self.num_envs) < count
        self.steps = np.zeros(self.num_envs, np.int64)
        self.verdicts = [None] * self.num_envs
        self.histories = [[deque(maxlen=21) for _ in group] for group in self.objects]
        self.wave += 1

    def observations(self):
        import cv2
        state = np.zeros((self.num_envs, 14), np.float32)
        for side, offset in (('left', 0), ('right', 7)):
            arm = self.robot[f'{side}_arm']
            q = arm.data.joint_pos.cpu().numpy()
            for j in range(6):
                state[:, offset+j] = q[:, arm.joint_names.index(f'joint{j+1}')]
            state[:, offset+6] = np.clip(q[:, arm.joint_names.index('left_finger')] / OPEN, 0, 1)
        result = [{'state': state[i], 'prompt': PROMPT} for i in range(self.num_envs)]
        for sensor, source in SOURCES.items():
            images = self.robot[sensor].data.output['rgb'].cpu().numpy()[..., :3]
            for i in range(self.num_envs):
                warp = self.warps[sensor][i]
                rgb = images[i]
                if abs(float(warp[0, 0]) - 1) >= 1e-4:
                    rgb = cv2.warpAffine(rgb, warp, (640, 480),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                result[i][f'{source}-images-rgb'] = np.ascontiguousarray(rgb)
        return result

    def _apply(self, actions):
        import torch
        for side, offset in (('left', 0), ('right', 7)):
            arm = self.robot[f'{side}_arm']
            target = arm.data.joint_pos.clone()
            limits = arm.data.joint_pos_limits
            for i in np.flatnonzero(self.running):
                for j in range(6):
                    index = arm.joint_names.index(f'joint{j+1}')
                    desired = np.clip(actions[i, offset+j], float(limits[i, index, 0]), float(limits[i, index, 1]))
                    current = float(target[i, index])
                    target[i, index] = float(np.clip(desired, current-.08, current+.08))
                for finger in ('left_finger', 'right_finger'):
                    index = arm.joint_names.index(finger)
                    current = float(target[i, index])
                    target[i, index] = float(np.clip(OPEN*np.clip(actions[i, offset+6], 0, 1), current-.005, current+.005))
            arm.set_joint_position_target(target)

    def evidence(self, i):
        import torch
        from mvp_dish.real2sim.reset_manager.geometry import rotated_bounds_xy
        measured, spec = {}, self.scenes[i]
        for j, entry in enumerate(spec['objects']):
            obj = self.objects[i][j]
            pos = obj.data.root_pos_w[0].cpu().numpy().copy()
            quat = obj.data.root_quat_w[0].cpu().numpy().copy()
            bounds = rotated_bounds_xy(pos - self.origins[i], quat, entry['local_bounds_m'])
            bin_entry = spec['bin']
            low = np.asarray(bin_entry['position_m'][:2]) + np.asarray(bin_entry['local_bounds_m'][0][:2])
            high = np.asarray(bin_entry['position_m'][:2]) + np.asarray(bin_entry['local_bounds_m'][1][:2])
            fully = all(bounds[0][axis] >= low[axis]+.01 and bounds[1][axis] <= high[axis]-.01 for axis in (0, 1))
            disjoint = any(bounds[1][axis] < low[axis] or bounds[0][axis] > high[axis] for axis in (0, 1))
            inside = fully and spec['table_z_m']+.002 < pos[2]-self.origins[i, 2] < spec['table_z_m']+.4
            clear = all(float(torch.linalg.vector_norm(
                self.robot[f'{side}_arm'].data.body_pose_w[i, self.robot[f'{side}_arm'].body_names.index('link_6'), :3]
                - torch.tensor(pos, device=self.device))) > .10 for side in ('left', 'right'))
            speed = float(torch.linalg.vector_norm(obj.data.root_lin_vel_w[0]))
            matrix = self.sensors[i][j].data.force_matrix_w
            force = float(matrix[0, 0, :, 2].clamp_min(0).sum()) if matrix is not None else None
            supported = force is not None and force > .05
            history = self.histories[i][j]
            history.append((pos, speed, inside, clear, supported))
            stable = len(history) == 21 and all(row[1] < .10 for row in history) and max(
                np.linalg.norm(row[0] - history[-1][0]) for row in history) < .012
            measured[entry['instance_id']] = dict(inside_bin=bool(inside),
                projected_bounds_containment='pass' if inside else 'fail' if disjoint else 'unknown',
                released=clear, dwell_2s_stable=bool(stable),
                supported_by_bin_or_object=None if force is None else supported,
                final_quaternion_wxyz=quat.tolist(), functional_up_axis_local=[0, 0, 1])
        return measured

    def step_chunk(self, actions, frame_callback=None, *, before_step_callback=None, render_mode=None):
        """Execute [N,H,14]; valid excludes every control after success or timeout."""
        from mvp_dish.real2sim.verifier import verify_episode
        if actions.ndim != 3 or actions.shape[0] != self.num_envs or actions.shape[2] != 14 or not np.isfinite(actions).all():
            raise ValueError('invalid action chunk')
        horizon = actions.shape[1]
        dense = (render_mode or self.config.get('render_mode', 'sparse')) == 'dense'
        valid, success = np.zeros((self.num_envs, horizon), bool), np.zeros((self.num_envs, horizon), np.float32)
        for index in range(horizon):
            active = self.running.copy()
            if not active.any():
                break
            valid[:, index] = active
            if before_step_callback is not None:
                before_step_callback(self, index, active)
            self._apply(actions[:, index])
            for physics in range(4):
                self._physics_step(render=(physics == 3 and (dense or frame_callback is not None or index == horizon-1)))
            self.steps[active] += 1
            for i in np.flatnonzero(active):
                if self.steps[i] % 3 == 0 or self.steps[i] == self.episode_steps:
                    self.verdicts[i] = verify_episode(self.scenes[i], self.evidence(i))
                    if self.verdicts[i]['status'] == 'pass':
                        success[i, index] = 1.
                        self.running[i] = False
                if self.steps[i] >= self.episode_steps:
                    self.running[i] = False
            if frame_callback is not None:
                frame_callback(self, index, active)
        # If every slot finished before horizon, refresh the final observation without physics.
        self.sim.render()
        return dict(valid=valid, success=success, done=~self.running.copy())

    def privileged_state(self):
        """Full dynamic robot/object state plus geometry, physics and verifier history.

        Station-local coordinates; object slots padded to configured maximum.
        No privileged values enter actor observations.
        """
        rows = []
        for i in range(self.num_envs):
            row = []
            for side in ('left', 'right'):
                arm = self.robot[f'{side}_arm']
                root = arm.data.root_state_w[i].cpu().numpy().copy()
                root[:3] -= self.origins[i]
                row.extend(np.concatenate((root, arm.data.joint_pos[i].cpu().numpy(), arm.data.joint_vel[i].cpu().numpy())))
            bin_entry = self.scenes[i]['bin']
            row.extend([*bin_entry['position_m'], bin_entry['yaw_rad'], *np.asarray(bin_entry['local_bounds_m']).reshape(-1)])
            for j in range(self.max_objects):
                slot = np.zeros(171, np.float32)  # 13 pose/vel + 6 bounds + 3 physics + mask/length + 21*7 history
                if j < len(self.objects[i]):
                    entry = self.scenes[i]['objects'][j]
                    state = self.objects[i][j].data.root_state_w[0].cpu().numpy().copy()
                    state[:3] -= self.origins[i]
                    slot[:13] = state
                    slot[13:19] = np.asarray(entry['local_bounds_m']).reshape(-1)
                    slot[19:22] = [entry['physics'][k] for k in ('mass_kg', 'static_friction', 'dynamic_friction')]
                    slot[22:24] = [1, len(self.histories[i][j])/21]
                    for k, (pos, speed, inside, clear, supported) in enumerate(self.histories[i][j]):
                        slot[24+k*7:31+k*7] = [*(pos-self.origins[i]), speed, inside, clear, supported]
                row.extend(slot)
            row.append(1 - self.steps[i] / self.episode_steps)
            rows.append(row)
        return np.asarray(rows, np.float32)

    def close(self):
        self.app.close()
