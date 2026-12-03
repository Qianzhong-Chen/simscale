"""One plate and one bin per slot, with mixed geometries and per-episode arms."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import hashlib
import torch
from tensordict import TensorDict
from .active_arm import ActiveArm
from .arm_starts import ArmStartPool, arm_start_mask, arm_start_settings, place_ordinary_starts
from .curriculum import ResetBank, configured_families, REACH_FAMILIES
from .env import AlphaDishEnv
from .configuration import yamlab_paths
from .geometry import MeshFootprints, usd_geometry, geometry_random_seed, mesh_vertices
from .layout import slot_pairs, sample_layouts
from .outcome import DishOutcome, quaternion_apply, quaternion_inverse_apply
from .paired_sampler import PairedSuccessGuidedSampler


class MultiAssetDishEnv(AlphaDishEnv):
    def __init__(self,config,curriculum=None,*,render=False,allow_unprepared=False,load_bank=True,sample_observations=True):
        from isaaclab.app import AppLauncher
        self.config,self.device = config,config['device']
        if config['arm']!='nearest':
            raise ValueError('fixed-pair multi-asset scenes require arm: nearest')
        self.num_envs,self.dt = config['num_envs'],config['physics_dt']*config['decimation']
        self.max_episode_length = round(config['episode_seconds']/self.dt)
        self.app = AppLauncher(argparse.Namespace(headless=os.environ.get('ALPHANIST_GUI')!='1',enable_cameras=render,device=self.device,
            experience='',kit_args='',livestream=0,xr=False,verbose=False,info=False)).app
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.scene import InteractiveScene
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.sim import SimulationContext
        from isaaclab.sim.utils import bind_physics_material
        from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg
        from yamlab.robot.yam import ROBOT
        assignment = config['_assets']
        self.assets,self.bin_assets = assignment['plates'],assignment['bins']
        self.pairs = torch.tensor(assignment['pairs'],device=self.device,dtype=torch.long)
        self.pair_index = slot_pairs(self.num_envs,len(self.pairs),config.get('slot_pair_indices'),self.device)
        self.asset_index,self.bin_index = self.pairs[self.pair_index].unbind(-1)
        # MultiUsdFileCfg cycles its template list. An explicit eval assignment
        # can be shorter than the complete training pair list.
        sequence = (self.pair_index.cpu().tolist() if config.get('slot_pair_indices') is not None else
                    list(range(min(self.num_envs,len(self.pairs)))))
        plate_paths = [self.assets[assignment['pairs'][i][0]]['usd'] for i in sequence]
        bin_paths = [self.bin_assets[assignment['pairs'][i][1]]['usd'] for i in sequence]
        self.sim = SimulationContext(sim_utils.SimulationCfg(dt=config['physics_dt'],
            render_interval=config['decimation'],device=self.device,
            physx=sim_utils.PhysxCfg(**config.get('physx',{}))))
        scene_cfg = YamBimanualSceneCfg(num_envs=self.num_envs,env_spacing=config['env_spacing'],replicate_physics=False)
        for camera in ('top_camera','left_wrist_camera','right_wrist_camera'):
            if not render or camera!='top_camera':
                setattr(scene_cfg,camera,None)
        for side in ('left','right'):
            arm_cfg = getattr(scene_cfg,side+'_arm')
            arm_cfg.spawn.usd_path = config['robot_usd']
            for name,actuator in arm_cfg.actuators.items():
                actuator.velocity_limit_sim = config['gripper_velocity_limit'] if 'gripper' in name else config['arm_velocity_limit']
        scene_cfg.policy_plate = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/PolicyPlate',
            spawn=sim_utils.MultiUsdFileCfg(usd_path=plate_paths,random_choice=False,activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.49,.32,config['table_z']+.003)))
        scene_cfg.policy_bin = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/PolicyBin',
            spawn=sim_utils.MultiUsdFileCfg(usd_path=bin_paths,random_choice=False),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.60,0.,config['table_z'])))
        scene_cfg.plate_support = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/PolicyPlate',update_period=0.,
                                                   filter_prim_paths_expr=['{ENV_REGEX_NS}/PolicyBin'])
        if config['outcome'].get('release_force') is not None:
            # Released means no finger of either arm touches the plate.
            scene_cfg.plate_grip = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/PolicyPlate',update_period=0.,
                filter_prim_paths_expr=[f'{{ENV_REGEX_NS}}/{side}/arm/{finger}'
                                        for side in ('LeftArm','RightArm') for finger in ('left_finger','right_finger')])
        self.scene = InteractiveScene(scene_cfg)
        self.origins = self.scene.env_origins
        self.left,self.right = self.scene['left_arm'],self.scene['right_arm']
        self.plate,self.bin = self.scene['policy_plate'],self.scene['policy_bin']
        self.support_sensor = self.scene['plate_support']
        self.grip_sensor = self.scene['plate_grip'] if config['outcome'].get('release_force') is not None else None
        for index in range(self.num_envs):
            # Bin USDs are static collision geometry; define the rigid API
            # before physics views initialize, as in the original environment.
            sim_utils.define_rigid_body_properties(f'/World/envs/env_{index}/PolicyBin',
                sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True))
            for side in ('LeftArm','RightArm'):
                for finger in ('left_finger','right_finger'):
                    path = f'/World/envs/env_{index}/{side}/arm/{finger}'
                    material = sim_utils.RigidBodyMaterialCfg(static_friction=config['pad_static_friction'],
                        dynamic_friction=config['pad_dynamic_friction'],friction_combine_mode='max',restitution=0.)
                    material.func(path+'/RLPadMaterial',material)
                    bind_physics_material(path,path+'/RLPadMaterial')
        self.sim.reset();self.scene.reset()
        # Compare x/y only: rendering apps advance physics during reset, so the
        # plate can already have dropped onto the table by this point.
        expected = torch.tensor([.49,.32],device=self.device)
        if not torch.allclose((self.plate.data.root_pos_w-self.origins)[:,:2],expected.expand(self.num_envs,-1),atol=.001,rtol=0):
            raise RuntimeError('heterogeneous rigid-body rows do not match environment origins')
        # Guard against a spawner traversal order silently mislabeling geometry.
        stage = sim_utils.get_current_stage()
        for index,pair in enumerate(self.pair_index.cpu().tolist()):
            for leaf,path in (('PolicyPlate',self.assets[assignment['pairs'][pair][0]]['usd']),
                              ('PolicyBin',self.bin_assets[assignment['pairs'][pair][1]]['usd'])):
                prim = stage.GetPrimAtPath(f'/World/envs/env_{index}/{leaf}')
                if not any(spec.layer.identifier==path for spec in prim.GetPrimStack()):
                    raise RuntimeError(f'{leaf} geometry/spawner assignment mismatch in environment {index}')
        self.env_ids = torch.arange(self.num_envs,device=self.device)
        self.arm_index = torch.zeros_like(self.env_ids)
        self.other_index = torch.ones_like(self.env_ids)
        self.arm = ActiveArm(self.left,self.right,self.arm_index)
        self.other_arm = ActiveArm(self.left,self.right,self.other_index)
        self.arm_positions = torch.tensor([ROBOT.arm_position(side) for side in ('left','right')],device=self.device)
        self.arm_joint_ids = [self.arm.joint_names.index(f'joint{i}') for i in range(1,7)]
        settings = arm_start_settings(config.get('ordinary_arm_start'),self.arm.joint_names,self.device)
        self.arm_start_pool = None
        if settings is not None:
            limits = self.left.data.joint_pos_limits[0,settings['joint_ids']]
            if bool(((settings['ranges'][:,0]<limits[:,0]-1e-4)|(settings['ranges'][:,1]>limits[:,1]+1e-4)).any()):
                raise ValueError('ordinary_arm_start ranges exceed the robot joint limits')
            robot_digest = hashlib.sha256(Path(config['robot_usd']).read_bytes()).hexdigest()
            self.arm_start_pool = ArmStartPool(settings,self.arm.joint_names,robot_digest,self.device)
            if not torch.allclose(self.arm_start_pool.joint_pos[0],self.left.data.default_joint_pos[0],atol=1e-5):
                raise ValueError('arm start pool rest pose differs from the robot default pose')
        self.finger_ids = [self.arm.joint_names.index(name) for name in ('left_finger','right_finger')]
        self.eef_id = self.other_eef_id = self.arm.body_names.index('link_6')
        self.bounds = torch.tensor([a['bounds_m'] for a in self.assets],device=self.device)
        self.all_bin_bounds = torch.tensor([a['bounds_m'] for a in self.bin_assets],device=self.device)
        self.bin_bounds = self.all_bin_bounds[self.bin_index]
        self.bank_entries = torch.full_like(self.env_ids,-1)
        self.auto_reset,self.update_sampler,self.force_ordinary = True,True,False
        self.finished = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.episode_length_buf = torch.zeros_like(self.env_ids)
        self.last_action = torch.zeros(self.num_envs,7,device=self.device)
        self.joint_target = self.arm.data.default_joint_pos.clone()
        self.pickup_position = torch.zeros(self.num_envs,3,device=self.device)
        outcome = dict(config['outcome'])
        if outcome.pop('containment_geometry','mesh')!='mesh':
            raise ValueError('multi-asset containment requires mesh geometry')
        geometry_batch = outcome.pop('geometry_batch_size',1024)
        self.outcome = DishOutcome(self.num_envs,self.dt,self.device,**outcome)
        if sample_observations:
            plate_geometry = [usd_geometry(a,config['points']['dish'],self.device,config.get('geometry_cache')) for a in self.assets]
            bin_geometry = [usd_geometry(a,config['points']['bin'],self.device,config.get('geometry_cache')) for a in self.bin_assets]
            vertices = [g[0] for g in plate_geometry]
            self.dish_points = torch.stack([g[1] for g in plate_geometry])
            self.bin_points = torch.stack([g[1] for g in bin_geometry])
        else:
            from pxr import Usd
            print(f'RESET_SCENE_READY environments={self.num_envs} pairs={len(self.pairs)}',flush=True)
            vertices = []
            for asset in self.assets:
                asset_stage = Usd.Stage.Open(asset['usd'])
                vertices.append(mesh_vertices(asset_stage,asset_stage.GetDefaultPrim().GetPath()))
            print(f'RESET_MESH_GEOMETRY_READY assets={len(vertices)}',flush=True)
        self.footprints = MeshFootprints(vertices,self.device,batch_size=geometry_batch)
        self.num_points = None
        if sample_observations:
            self._sample_robot_cloud(sim_utils,config)
        self.families = configured_families(curriculum or {'families':REACH_FAMILIES})
        self.bank = self.sampler = None
        if load_bank and curriculum and Path(curriculum['bank']).is_file():
            self.bank = ResetBank.load(curriculum['bank'],self.device)
            metadata = self.bank.metadata
            if self.bank.format!='alphanist_dish_reset_v2' or metadata['assignment_sha256']!=assignment['sha256'] or self.bank.families!=self.families:
                raise ValueError('reset bank and asset assignment/curriculum differ')
            for key in ('robot_usd','physics_dt','decimation','pad_static_friction','pad_dynamic_friction','arm_velocity_limit','gripper_velocity_limit','table_z','randomization'):
                saved,current = metadata['env_config'][key],config[key]
                if key=='robot_usd':  # host-portable: both sides through src/mvp_dish/paths.py
                    saved,current = yamlab_paths.resolve_str(saved),yamlab_paths.resolve_str(current)
                if saved!=current:
                    raise ValueError(f'reset bank environment mismatch: {key}')
            self.sampler = PairedSuccessGuidedSampler(self.bank,self.pair_index,device=self.device,
                history=curriculum['history'],floor=curriculum['floor'],seed=config['seed'],
                uniform=curriculum.get('uniform',False),uniform_mix=curriculum.get('uniform_mix',0.),
                success_offset=curriculum.get('success_offset',0.),
                success_estimator=curriculum.get('success_estimator','entry'),
                pair_refine_min_episodes=curriculum.get('pair_refine_min_episodes',32))
        elif not allow_unprepared:
            raise FileNotFoundError('prepare the multi-asset reset bank before training')
        self.reset()
        for _ in range(config['settle_steps']):
            self.physics_step()
        self.outcome.reset(self.env_ids)

    def _sample_robot_cloud(self,sim_utils,config):
        from isaaclab_tasks.manager_based.manipulation.dexsuite.mdp.utils import sample_object_point_cloud
        self.robot_points,self.robot_body_ids = [],[]
        robot_digest = hashlib.sha256(Path(config['robot_usd']).read_bytes()).hexdigest()
        for index,name in enumerate(self.arm.body_names):
            path = f'/World/envs/env_0/LeftArm/arm/{name}'
            meshes = sim_utils.get_all_matching_child_prims(path,predicate=lambda p:p.GetTypeName()=='Mesh')
            if meshes:
                key = f'{robot_digest}:{name}:{config["points"]["robot_per_link"]}'
                seed = int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
                with geometry_random_seed(seed,self.device):
                    self.robot_points.append(sample_object_point_cloud(1,config['points']['robot_per_link'],path,self.device)[0])
                self.robot_body_ids.append(index)
        self.robot_points = torch.stack(self.robot_points)
        self.num_points = self.dish_points.shape[1]+self.bin_points.shape[1]+len(self.robot_body_ids)*self.robot_points.shape[1]
    def object_state(self):
        return self.plate.data.root_state_w

    def _set_arms(self,ids,arms):
        self.arm_index[ids] = arms
        self.other_index[ids] = 1-arms

    def _write_objects(self,ids,state):
        self.plate.write_root_state_to_sim(state,env_ids=ids)
        self.plate.reset(ids)

    def reset(self,ids=None,*,ordinary=False,bank_entries=None,asset_indices=None,arm_indices=None,layout_overrides=None,
              perturb_arms=None):
        """perturb_arms applies to ordinary starts: None uses the training rest share, True/False force it."""
        ids = self.env_ids if ids is None else ids
        if not len(ids):
            return
        ordinary = ordinary or self.force_ordinary or self.bank is None
        if not ordinary and self.sampler.cached_size!=len(self.sampler.pair):
            entry = self.sampler.sample_for_pairs(self.pair_index[ids]) if bank_entries is None else torch.as_tensor(bank_entries,device=self.device)
            if entry.shape!=ids.shape or bool(((entry<0)|(entry>=len(self.sampler.pair))).any()):
                raise ValueError('invalid reset sampling identities')
            if bool((self.sampler.pair[entry]!=self.pair_index[ids]).any()):
                raise ValueError('explicit reset entries do not match the slots plate/bin geometry')
            procedural = entry>=len(self.bank)
            if bool(procedural.any()):
                selected = ids[procedural]
                self.reset(selected,ordinary=True,arm_indices=self.sampler.entry_labels['arm_index'][entry[procedural]],
                           perturb_arms=perturb_arms)
                self.bank_entries[selected] = entry[procedural]
            ids,bank_entries = ids[~procedural],entry[~procedural]
            if not len(ids):
                return
        if not ordinary:
            entry = self.sampler.sample_for_pairs(self.pair_index[ids]) if bank_entries is None else torch.as_tensor(bank_entries,device=self.device)
            if entry.shape!=ids.shape or bool((self.bank.tensors['pair_index'][entry]!=self.pair_index[ids]).any()):
                raise ValueError('explicit reset entries do not match the slots plate/bin geometry')
            self.bank_entries[ids] = entry
            snapshot = {key:value[entry] for key,value in self.bank.tensors.items()}
            self.restore(snapshot,ids)
        else:
            layout = dict(self.config['randomization'],table_z=self.config['table_z'])
            layout.update(layout_overrides or {})
            plate,bins,arms,q,idle_q = self._ordinary_starts(ids,layout,arm_indices,perturb_arms)
            self._set_arms(ids,arms)
            self.bank_entries[ids] = -1
            self.pickup_position[ids] = plate
            self.arm.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=ids)
            self.arm.set_joint_position_target(q,env_ids=ids);self.arm.reset(ids)
            self.joint_target[ids] = q
            state = torch.zeros(len(ids),13,device=self.device);state[:,3] = 1;state[:,:3] = plate+self.origins[ids]
            self._write_objects(ids,state)
            bin_state = torch.zeros_like(state);bin_state[:,3] = 1;bin_state[:,:3] = bins+self.origins[ids]
            self.bin.write_root_state_to_sim(bin_state,env_ids=ids);self.bin.reset(ids)
        q = idle_q if ordinary else self.other_arm.data.default_joint_pos[ids].clone()
        self.other_arm.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=ids)
        self.other_arm.set_joint_position_target(q,env_ids=ids);self.other_arm.reset(ids)
        self.support_sensor.reset(ids)
        self.episode_length_buf[ids] = 0;self.last_action[ids] = 0;self.finished[ids] = False
        self.outcome.reset(ids)

    def _ordinary_starts(self,ids,layout,arm_indices,perturb_arms):
        """A fresh layout and both arms' joint starts; with a pool, neither arm touches this plate or bin."""
        plate_bounds,bin_bounds = self.bounds[self.asset_index[ids]],self.bin_bounds[ids]
        pool = self.arm_start_pool
        if pool is None:
            plate,bins,arms = sample_layouts(plate_bounds,bin_bounds,layout,self.arm_positions,arm_indices=arm_indices)
            return plate,bins,arms,self.arm.data.default_joint_pos[ids].clone(),self.other_arm.data.default_joint_pos[ids].clone()
        move = arm_start_mask(len(ids),pool.settings,perturb_arms,device=self.device)
        plate,bins,arms,active,idle,_ = place_ordinary_starts(pool,plate_bounds,bin_bounds,layout,self.arm_positions,
                                                              arm_indices=arm_indices,move=move)
        return plate,bins,arms,pool.joint_pos[active],pool.joint_pos[idle]

    def snapshot(self,family):
        state = self.object_state().clone();state[:,:3] -= self.origins
        bins = self.bin.data.root_state_w.clone();bins[:,:3] -= self.origins
        return dict(asset_index=self.asset_index.clone(),bin_index=self.bin_index.clone(),pair_index=self.pair_index.clone(),
            arm_index=self.arm_index.clone(),family=torch.full_like(self.asset_index,family),
            joint_pos=self.arm.data.joint_pos.clone(),joint_vel=self.arm.data.joint_vel.clone(),
            joint_target=self.joint_target.clone(),object_state=state,bin_state=bins,pickup_position=self.pickup_position.clone())

    def restore(self,snapshot,ids=None):
        ids = self.env_ids if ids is None else ids
        if bool((snapshot['pair_index']!=self.pair_index[ids]).any()):
            raise ValueError('cannot restore a different plate/bin pair into a fixed-geometry slot')
        self._set_arms(ids,snapshot['arm_index'])
        self.arm.write_joint_state_to_sim(snapshot['joint_pos'],snapshot['joint_vel'],env_ids=ids)
        self.arm.set_joint_position_target(snapshot['joint_target'],env_ids=ids);self.arm.reset(ids)
        self.joint_target[ids] = snapshot['joint_target']
        self.pickup_position[ids] = snapshot['pickup_position']
        state = snapshot['object_state'].clone();state[:,:3] += self.origins[ids]
        self._write_objects(ids,state)
        bins = snapshot['bin_state'].clone();bins[:,:3] += self.origins[ids]
        self.bin.write_root_state_to_sim(bins,env_ids=ids);self.bin.reset(ids)
        q = self.other_arm.data.default_joint_pos[ids].clone()
        self.other_arm.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=ids)
        self.other_arm.set_joint_position_target(q,env_ids=ids);self.other_arm.reset(ids)
        self.outcome.reset(ids);self.last_action[ids] = 0;self.episode_length_buf[ids] = 0

    def get_observations(self):
        state = self.object_state()
        dish = quaternion_apply(state[:,None,3:7],self.dish_points[self.asset_index])+state[:,None,:3]
        bins = quaternion_apply(self.bin.data.root_quat_w[:,None],self.bin_points[self.bin_index])+self.bin.data.root_pos_w[:,None]
        body = self.arm.data.body_pose_w[:,self.robot_body_ids]
        robot = quaternion_apply(body[:,:,None,3:],self.robot_points[None])+body[:,:,None,:3]
        cloud = torch.cat((dish,bins,robot.flatten(1,2)),1)
        eef = self.arm.data.body_pose_w[:,self.eef_id]
        cloud = quaternion_inverse_apply(eef[:,None,3:],cloud-eef[:,None,:3])
        pose = eef.clone();pose[:,:3] -= self.origins
        twist = self.arm.data.body_state_w[:,self.eef_id,7:13]
        progress = torch.stack((1-self.episode_length_buf/self.max_episode_length,self.outcome.count/self.outcome.window),-1)
        proprio = torch.cat((pose,twist,self.arm.data.joint_pos,self.last_action,progress),-1)
        return TensorDict({'point_cloud':cloud,'proprio':proprio},batch_size=[self.num_envs])

    def check_outcome(self):
        support = self.support_sensor.data.force_matrix_w[:,:,:,2].clamp_min(0).sum((1,2))
        grippers = torch.stack((self.arm.data.body_pose_w[:,self.eef_id,:3],self.other_arm.data.body_pose_w[:,self.eef_id,:3]),1)
        grip = (None if self.grip_sensor is None else
                torch.linalg.vector_norm(self.grip_sensor.data.force_matrix_w,dim=-1).sum((1,2)))
        state = self.object_state()
        return self.outcome.update(state,self.footprints.world_bounds(state,self.asset_index),
                                   self.bin.data.root_pos_w,self.bin_bounds,grippers,support,
                                   arm_joint_pos=self.arm.data.joint_pos[:,self.arm_joint_ids],grip_force=grip)

    def step(self,actions):
        arms = self.arm_index.clone()
        obs,reward,done,info = super().step(actions)
        info.update(asset_index=self.asset_index,bin_index=self.bin_index,arm_index=arms)
        return obs,reward,done,info
