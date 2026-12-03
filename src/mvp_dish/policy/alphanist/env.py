"""Camera-free, GPU-batched, single-dish YAM environment.

Each environment contains the configured dish variants. Only the sampled variant
is placed in the workspace; others are parked on the floor outside it. This permits
global SGS sampling over (asset, reset) entries without changing USD topology.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import torch
from tensordict import TensorDict

from .curriculum import ResetBank, SuccessGuidedSampler, configured_families
from .geometry import MeshFootprints
from .outcome import DishOutcome, quaternion_apply, quaternion_inverse_apply


def step_cost(command, speed, torque, placing, placed, config):
    """Per-step control cost plus two terms that only apply while placing.

    placing: the plate is over the bin, from release through success; the arm's
    actions cost `placement_action_cost` (the gripper action is free, so opening is).
    placed: the plate also rests on the bin; arm joint speed costs `post_release_speed_cost`.
    Reaching and transport keep the original cost. speed and torque cover the six arm joints.
    """
    control = (command.square().sum(-1)+speed.square().sum(-1)+torque.square().sum(-1))*config['control_cost']
    action = placing*command[:,:6].square().sum(-1)*config.get('placement_action_cost',0.)
    swing = placed*speed.square().sum(-1)*config.get('post_release_speed_cost',0.)
    return control,action,swing


class AlphaDishEnv:
    num_actions = 7

    def __init__(self, config, curriculum=None, *, render=False, allow_unprepared=False):
        from isaaclab.app import AppLauncher
        self.config, self.device = config, config['device']
        if config.get('ordinary_arm_start'):
            raise ValueError('ordinary_arm_start requires the multi-asset environment')
        if config['outcome'].get('release_force') is not None:
            raise ValueError('outcome.release_force requires the multi-asset environment (finger contact sensor)')
        self.num_envs, self.dt = config['num_envs'], config['physics_dt']*config['decimation']
        self.max_episode_length = round(config['episode_seconds']/self.dt)
        self.app = AppLauncher(argparse.Namespace(headless=os.environ.get('ALPHANIST_GUI') != '1', enable_cameras=render,
            device=self.device, experience='', kit_args='', livestream=0, xr=False,
            verbose=False, info=False)).app
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
        from isaaclab.scene import InteractiveScene
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.sim import SimulationContext
        from isaaclab.sim.utils import bind_physics_material
        from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg
        self.sim = SimulationContext(sim_utils.SimulationCfg(dt=config['physics_dt'],
            render_interval=config['decimation'], device=self.device,
            physx=sim_utils.PhysxCfg(**config.get('physx', {}))))
        catalog = {a['id']: a for a in json.loads(Path(config['catalog']).read_text())['assets']}
        self.assets = [catalog[name] for name in config['dish_ids']]
        self.bin_asset = catalog[config['bin_id']]
        cfg = YamBimanualSceneCfg(num_envs=self.num_envs, env_spacing=config['env_spacing'],
                                   replicate_physics=True)
        for camera in ('top_camera', 'left_wrist_camera', 'right_wrist_camera'):
            if not render or camera != 'top_camera':
                setattr(cfg, camera, None)
        for side in ('left', 'right'):
            arm_cfg = getattr(cfg, f'{side}_arm')
            arm_cfg.spawn.usd_path = config['robot_usd']
            for name, actuator in arm_cfg.actuators.items():
                actuator.velocity_limit_sim = (config['gripper_velocity_limit'] if 'gripper' in name
                                                else config['arm_velocity_limit'])
        cfg.policy_bin = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/PolicyBin',
            spawn=sim_utils.UsdFileCfg(usd_path=self.bin_asset['usd']),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(config['bin_position'])))
        cfg.dishes = RigidObjectCollectionCfg(rigid_objects={
            f'dish_{i}': RigidObjectCfg(prim_path=f'{{ENV_REGEX_NS}}/Dish_{i}',
                spawn=sim_utils.UsdFileCfg(usd_path=asset['usd'], activate_contact_sensors=True),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(-.65-.25*i,0,.003)))
            for i, asset in enumerate(self.assets)})
        for i in range(len(self.assets)):
            setattr(cfg, f'support_{i}', ContactSensorCfg(prim_path=f'{{ENV_REGEX_NS}}/Dish_{i}',
                update_period=0., filter_prim_paths_expr=['{ENV_REGEX_NS}/PolicyBin']))
        self.scene = InteractiveScene(cfg)
        self.origins = self.scene.env_origins
        self.arm = self.scene[f"{config['arm']}_arm"]
        self.other_arm = self.scene['right_arm' if config['arm'] == 'left' else 'left_arm']
        self.dishes, self.bin = self.scene['dishes'], self.scene['policy_bin']
        self.support_sensors = [self.scene[f'support_{i}'] for i in range(len(self.assets))]
        # Bind identical pad materials before initializing physics views.
        for env_index in range(self.num_envs):
            sim_utils.define_rigid_body_properties(f'/World/envs/env_{env_index}/PolicyBin',
                sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True))
            for side in ('LeftArm','RightArm'):
                for finger in ('left_finger','right_finger'):
                    path = f'/World/envs/env_{env_index}/{side}/arm/{finger}'
                    material = sim_utils.RigidBodyMaterialCfg(
                        static_friction=config['pad_static_friction'], dynamic_friction=config['pad_dynamic_friction'],
                        friction_combine_mode='max', restitution=0.)
                    material.func(path+'/RLPadMaterial', material)
                    bind_physics_material(path, path+'/RLPadMaterial')
        self.sim.reset()
        self.scene.reset()
        self.arm_joint_ids = [self.arm.joint_names.index(f'joint{i}') for i in range(1,7)]
        self.finger_ids = [self.arm.joint_names.index(k) for k in ('left_finger','right_finger')]
        self.eef_id = self.arm.body_names.index('link_6')
        self.other_eef_id = self.other_arm.body_names.index('link_6')
        self.bounds = torch.tensor([a['bounds_m'] for a in self.assets], device=self.device)
        self.bin_bounds = torch.tensor(self.bin_asset['bounds_m'], device=self.device)
        self.env_ids = torch.arange(self.num_envs, device=self.device)
        self.asset_index = self.env_ids % len(self.assets)
        self.bank_entries = torch.full_like(self.env_ids, -1)
        self.auto_reset, self.update_sampler, self.force_ordinary = True, True, False
        self.finished = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.episode_length_buf = torch.zeros_like(self.env_ids)
        self.last_action = torch.zeros(self.num_envs,7,device=self.device)
        self.joint_target = self.arm.data.default_joint_pos.clone()
        outcome_config = dict(config['outcome'])
        mode = outcome_config.pop('containment_geometry', 'mesh')
        if mode != 'mesh':
            raise ValueError('outcome.containment_geometry must be mesh')
        geometry_batch_size = outcome_config.pop('geometry_batch_size', 1024)
        # Record the resolved verifier even when evaluating a legacy checkpoint.
        config['outcome'].update(containment_geometry=mode, geometry_batch_size=geometry_batch_size)
        self.footprints = MeshFootprints.from_stage(sim_utils.get_current_stage(),
            [f'/World/envs/env_0/Dish_{i}' for i in range(len(self.assets))],
            device=self.device, batch_size=geometry_batch_size)
        self.outcome = DishOutcome(self.num_envs, self.dt, self.device, **outcome_config)
        self.bank = self.sampler = None
        self.families = configured_families(curriculum or {})
        if curriculum and Path(curriculum['bank']).is_file():
            self.bank = ResetBank.load(curriculum['bank'], self.device)
            if self.bank.families != self.families:
                raise ValueError('reset bank curriculum families differ; prepare the configured five-stage bank')
            expected = self.bank.metadata
            if expected['dish_ids'] != config['dish_ids'] or expected['bin_id'] != config['bin_id']:
                raise ValueError('reset bank assets differ from environment configuration')
            if expected.get('arm') != config['arm'] or expected.get('bin_position') != config['bin_position']:
                raise ValueError('reset bank robot/bin configuration mismatch')
            for key in ('robot_usd','physics_dt','decimation','pad_static_friction','pad_dynamic_friction',
                        'arm_velocity_limit','gripper_velocity_limit','table_z'):
                if expected['env_config'][key] != config[key]:
                    raise ValueError(f'reset bank physics mismatch: {key}')
            self.sampler = SuccessGuidedSampler(len(self.bank), curriculum['history'], curriculum['floor'],
                self.device, config['seed'], curriculum.get('uniform', False),
                uniform_mix=curriculum.get('uniform_mix',0.),
                groups=self.bank.tensors['family']*len(self.assets)+self.bank.tensors['asset_index'],
                success_offset=curriculum.get('success_offset',0.))
        elif not allow_unprepared:
            raise FileNotFoundError('Prepare a validated reset bank with train_alphanist.py --mode prepare before training')
        self._sample_clouds()
        self.reset()
        for _ in range(config['settle_steps']):
            self.physics_step()
        # Clear dwell history after initialization; restoring a bank never steps all slots.
        self.outcome.reset(self.env_ids)

    def _sample_clouds(self):
        from isaaclab_tasks.manager_based.manipulation.dexsuite.mdp.utils import sample_object_point_cloud
        from isaaclab.sim.utils import get_all_matching_child_prims
        cfg = self.config['points']
        self.dish_points = torch.stack([sample_object_point_cloud(1, cfg['dish'],
            f'/World/envs/env_0/Dish_{i}', self.device)[0] for i in range(len(self.assets))])
        self.bin_points = sample_object_point_cloud(1, cfg['bin'],
            '/World/envs/env_0/PolicyBin', self.device)[0]
        arm_name = 'LeftArm' if self.config['arm'] == 'left' else 'RightArm'
        self.robot_points, self.robot_body_ids = [], []
        for body_id, name in enumerate(self.arm.body_names):
            path = f'/World/envs/env_0/{arm_name}/arm/{name}'
            meshes = get_all_matching_child_prims(path, predicate=lambda p: p.GetTypeName() == 'Mesh')
            if meshes:
                self.robot_points.append(sample_object_point_cloud(1, cfg['robot_per_link'],path,self.device)[0])
                self.robot_body_ids.append(body_id)
        if not self.robot_points:
            raise RuntimeError('robot USD has no sampled link geometry')
        self.robot_points = torch.stack(self.robot_points)
        self.num_points = cfg['dish']+cfg['bin']+len(self.robot_body_ids)*cfg['robot_per_link']

    def physics_step(self, render=False):
        self.scene.write_data_to_sim()
        self.sim.step(render=render)
        self.scene.update(self.config['physics_dt'])

    def object_state(self):
        return self.dishes.data.object_state_w[self.env_ids,self.asset_index]

    def _write_objects(self, ids, active_state):
        states = torch.zeros(len(ids),len(self.assets),13,device=self.device)
        states[...,3] = 1
        states[...,:3] = self.origins[ids,None]
        states[...,0] -= .65+.25*torch.arange(len(self.assets),device=self.device)
        states[...,2] += .003
        states[torch.arange(len(ids),device=self.device),self.asset_index[ids]] = active_state
        self.dishes.write_object_state_to_sim(states, env_ids=ids)
        # Keep actor topology stable. Toggling PhysX disable-simulation flags
        # changes tensor-view indexing on this Isaac version. Floor parking also
        # avoids ground-plane depenetration impulses from below-ground bodies.
        self.dishes.reset(ids)

    def reset(self, ids=None, *, ordinary=False, bank_entries=None, asset_indices=None):
        ids = self.env_ids if ids is None else ids
        if len(ids) == 0:
            return
        ordinary = ordinary or self.force_ordinary
        if self.bank is not None and not ordinary:
            entry = (self.sampler.sample(len(ids)) if bank_entries is None else
                     torch.as_tensor(bank_entries,device=self.device,dtype=torch.long))
            if bank_entries is not None and (entry.shape != ids.shape or bool(((entry < 0) | (entry >= len(self.bank))).any())):
                raise ValueError('invalid explicit reset-bank entries')
            self.bank_entries[ids] = entry
            self.asset_index[ids] = self.bank.tensors['asset_index'][entry]
            q = self.bank.tensors['joint_pos'][entry].clone()
            qd = self.bank.tensors['joint_vel'][entry].clone()
            state = self.bank.tensors['object_state'][entry].clone()
            state[:,:3] += self.origins[ids]
            target = self.bank.tensors['joint_target'][entry].clone()
        else:
            self.bank_entries[ids] = -1
            self.asset_index[ids] = (torch.randint(len(self.assets),(len(ids),),device=self.device)
                                    if asset_indices is None else
                                    torch.as_tensor(asset_indices,device=self.device,dtype=torch.long))
            q = self.arm.data.default_joint_pos[ids].clone()
            qd = torch.zeros_like(q)
            target = q.clone()
            state = torch.zeros(len(ids),13,device=self.device)
            state[:,3] = 1
            state[:,:3] = torch.tensor(self.config['object_position'],device=self.device)+self.origins[ids]
            # Perturb ordinary tabletop positions without overlapping the bin.
            state[:,:2] += (torch.rand(len(ids),2,device=self.device)-.5)*.035
        self.arm.write_joint_state_to_sim(q, qd, env_ids=ids)
        self.arm.set_joint_position_target(target, env_ids=ids)
        self.joint_target[ids] = target
        self.arm.reset(ids)
        other_q = self.other_arm.data.default_joint_pos[ids].clone()
        self.other_arm.write_joint_state_to_sim(other_q, torch.zeros_like(other_q), env_ids=ids)
        self.other_arm.set_joint_position_target(other_q, env_ids=ids)
        self.other_arm.reset(ids)
        self._write_objects(ids,state)
        for sensor in self.support_sensors:
            sensor.reset(ids)
        self.episode_length_buf[ids] = 0
        self.last_action[ids] = 0
        self.finished[ids] = False
        self.outcome.reset(ids)

    def snapshot(self, family):
        state = self.object_state().clone()
        state[:,:3] -= self.origins
        return dict(asset_index=self.asset_index.clone(), family=torch.full_like(self.asset_index,family),
            joint_pos=self.arm.data.joint_pos.clone(), joint_vel=self.arm.data.joint_vel.clone(),
            joint_target=self.joint_target.clone(), object_state=state)

    def restore(self, snapshot, ids=None):
        ids = self.env_ids if ids is None else ids
        self.asset_index[ids] = snapshot['asset_index']
        self.arm.write_joint_state_to_sim(snapshot['joint_pos'],snapshot['joint_vel'],env_ids=ids)
        self.arm.set_joint_position_target(snapshot['joint_target'],env_ids=ids)
        self.arm.reset(ids)
        self.joint_target[ids] = snapshot['joint_target']
        state = snapshot['object_state'].clone()
        state[:,:3] += self.origins[ids]
        self._write_objects(ids,state)
        self.outcome.reset(ids)
        self.last_action[ids] = 0
        self.episode_length_buf[ids] = 0

    def get_observations(self):
        state = self.object_state()
        q, pos = state[:,3:7], state[:,:3]
        dish = quaternion_apply(q[:,None].expand(-1,self.dish_points.shape[1],-1),
                                self.dish_points[self.asset_index])+pos[:,None]
        bp = self.bin.data.root_pos_w
        bq = self.bin.data.root_quat_w
        bins = quaternion_apply(bq[:,None].expand(-1,len(self.bin_points),-1),
                                 self.bin_points[None].expand(self.num_envs,-1,-1))+bp[:,None]
        body = self.arm.data.body_pose_w[:,self.robot_body_ids]
        robot = quaternion_apply(body[:,:,None,3:].expand(-1,-1,self.robot_points.shape[1],-1),
            self.robot_points[None].expand(self.num_envs,-1,-1,-1))+body[:,:,None,:3]
        cloud = torch.cat((dish,bins,robot.flatten(1,2)),1)
        eef = self.arm.data.body_pose_w[:,self.eef_id]
        cloud = quaternion_inverse_apply(eef[:,None,3:].expand(-1,self.num_points,-1),cloud-eef[:,None,:3])
        local_pose = eef.clone()
        local_pose[:,:3] -= self.origins
        twist = self.arm.data.body_state_w[:,self.eef_id,7:13]
        progress = torch.stack((1-self.episode_length_buf/self.max_episode_length,
                               self.outcome.count/self.outcome.window),-1)
        proprio = torch.cat((local_pose,twist,self.arm.data.joint_pos,self.last_action,progress),-1)
        return TensorDict({'point_cloud':cloud,'proprio':proprio}, batch_size=[self.num_envs])

    def step(self, actions):
        command = torch.where(self.finished[:,None],0.,actions.tanh())
        target = self.arm.data.joint_pos.clone()
        limits = self.arm.data.joint_pos_limits
        arm_ids, finger_ids = self.arm_joint_ids, self.finger_ids
        target[:,arm_ids] = (target[:,arm_ids]+command[:,:6]*self.config['joint_delta']).clamp(
            limits[:,arm_ids,0],limits[:,arm_ids,1])
        finger = (target[:,finger_ids].mean(-1)+command[:,6]*self.config['gripper_delta']).clamp(-.0475,0)
        target[:,finger_ids] = finger[:,None]
        self.joint_target = target
        self.arm.set_joint_position_target(target)
        for _ in range(self.config['decimation']):
            self.physics_step()
        self.last_action = command
        self.episode_length_buf += ~self.finished
        success, checks = self.check_outcome()
        state = self.object_state()
        speed = self.arm.data.joint_vel[:,arm_ids]
        failed = ((state[:,2] < self.origins[:,2]+self.config['table_z']-.12) |
                  (speed.abs().amax(-1) > 2*self.config['arm_velocity_limit']) |
                  self.outcome.arm_moved)  # outcome.release_hold: a joint left its release pose; success is no longer possible
        timeout = self.episode_length_buf >= self.max_episode_length
        done = (success | failed | timeout) & ~self.finished
        # Placing: the plate is over the bin; placed: it also rests on the bin.
        placing = checks['inside']
        placed = placing & checks['supported']
        cost,action_cost,swing = step_cost(command,speed,self.arm.data.applied_torque[:,arm_ids],placing,placed,self.config)
        reward = success.float()-cost-action_cost-swing
        extras = dict(success=success,failed=failed,timeout=timeout,checks=checks,
                      family=self.reset_families(),
                      reset_entry=self.bank_entries.clone(),
                      placement=placing,placement_action_cost=action_cost,
                      post_release=placed,arm_speed=torch.linalg.vector_norm(speed,dim=-1),post_release_cost=swing)
        ids = done.nonzero().flatten()
        if self.sampler is not None and self.update_sampler:
            valid = ids[self.bank_entries[ids] >= 0]
            self.sampler.update(self.bank_entries[valid],success[valid])
        if self.auto_reset:
            self.reset(ids)
        else:
            self.finished |= done
        return self.get_observations(),reward,done,extras

    def reset_families(self):
        if self.bank is None:
            return torch.full_like(self.bank_entries,self.families.index('ordinary'))
        labels = getattr(self.sampler,'entry_labels',self.bank.tensors)
        return torch.where(self.bank_entries>=0,labels['family'][self.bank_entries.clamp_min(0)],
                           self.families.index('ordinary'))

    def check_outcome(self):
        forces = torch.stack([sensor.data.force_matrix_w[:,:, :,2].clamp_min(0).sum((1,2))
                              for sensor in self.support_sensors],-1)
        support = forces[self.env_ids,self.asset_index]
        grippers = torch.stack((self.arm.data.body_pose_w[:,self.eef_id,:3],
                              self.other_arm.data.body_pose_w[:,self.other_eef_id,:3]),1)
        state = self.object_state()
        return self.outcome.update(state,self.footprints.world_bounds(state,self.asset_index),
                                  self.bin.data.root_pos_w,self.bin_bounds,grippers,support,
                                  arm_joint_pos=self.arm.data.joint_pos[:,self.arm_joint_ids])

    def close(self):
        self.app.close()
