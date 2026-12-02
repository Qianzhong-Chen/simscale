"""Generate curriculum initial states by contact-only IK, never BC targets.

An accepted bundle contains one physically executed grasp at all curriculum
starts, including a closed grasp on the table before lifting. Held states are
restored and checked under full object gravity before publishing a complete bank.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
from .curriculum import ResetBank, configured_families
from .outcome import quaternion_apply, quaternion_inverse_apply


def pad_centers(env):
    from yamlab.robot.yam import ROBOT
    centers = []
    for spec in ROBOT.fingers.values():
        pose = env.arm.data.body_pose_w[:,env.arm.body_names.index(spec['link'])]
        keypoints = torch.tensor(spec['keypoints'],device=env.device,dtype=torch.float32)
        points = quaternion_apply(pose[:,None,3:].expand(-1,3,-1),keypoints[None].expand(env.num_envs,-1,-1))
        points = points+pose[:,None,:3]
        centers.append(.5*points[:,0]+.25*points[:,1]+.25*points[:,2])
    return torch.stack(centers,1)


def move(env, target, finger, seconds, *, interpolate=True):
    arm = env.arm
    start = pad_centers(env).mean(1)
    steps = max(1,round(seconds/env.config['physics_dt']))
    for index in range(steps):
        center = pad_centers(env).mean(1)
        eef = arm.data.body_pose_w[:,env.eef_id]
        jac_index = env.eef_id-1 if arm.is_fixed_base else env.eef_id
        jac = arm.root_physx_view.get_jacobians()[:,jac_index,:,:6]
        offset = center-eef[:,:3]
        jac_pad = jac[:,:3]+torch.linalg.cross(jac[:,3:].transpose(1,2),
                                              offset[:,None].expand(-1,6,-1)).transpose(1,2)
        fraction = (index+1)/steps if interpolate else 1.
        desired = start+(target-start)*fraction
        error = desired-center
        identity = torch.eye(3,device=env.device)[None]
        delta = (jac_pad.transpose(1,2) @ torch.linalg.solve(jac_pad@jac_pad.transpose(1,2)+.0001*identity,
                                                           error[:,:,None])).squeeze(-1)
        q = arm.data.joint_pos.clone()
        limits = arm.data.joint_pos_limits
        # This is a target offset to the existing impedance controller, not an
        # instantaneous joint displacement. Tiny per-physics offsets stall its
        # damped wrist actuators. Actual joint speed stays capped by the actuator.
        max_offset = env.preparation_config.get('ik_joint_target_offset',.06)
        q[:,:6] = (q[:,:6]+delta.clamp(-max_offset,max_offset)).clamp(limits[:,:6,0],limits[:,:6,1])
        q[:,env.finger_ids] = torch.as_tensor(finger,device=env.device).reshape(-1,1)
        arm.set_joint_position_target(q)
        env.joint_target = q
        env.physics_step()


def held_mask(env, seconds, drift_limit, *, return_details=False):
    before = env.object_state().clone()
    before_relative = before[:,:3]-pad_centers(env).mean(1)
    before_local = quaternion_inverse_apply(env.arm.data.body_pose_w[:,env.eef_id,3:],before_relative)
    for _ in range(round(seconds/env.config['physics_dt'])):
        env.physics_step()
    now = env.object_state()
    relative = now[:,:3]-pad_centers(env).mean(1)
    after_local = quaternion_inverse_apply(env.arm.data.body_pose_w[:,env.eef_id,3:],relative)
    lifted = now[:,2]-env.origins[:,2] > env.config['table_z']+.06
    drift = torch.linalg.vector_norm(relative-before_relative,dim=-1)
    speed = torch.linalg.vector_norm(now[:,7:10],dim=-1)
    mask = lifted & (drift < drift_limit) & (speed < .2)
    if return_details:
        return mask, dict(relative_drift_m=drift.cpu().tolist(),speed_m_s=speed.cpu().tolist(),
            lifted=lifted.cpu().tolist(),before_relative=before_relative.cpu().tolist(),
            after_relative=relative.cpu().tolist(),
            gripper_frame_drift_m=torch.linalg.vector_norm(after_local-before_local,dim=-1).cpu().tolist())
    return mask


def pre_lift_mask(env, seconds, drift_limit, table_tolerance):
    """The closed-grasp snapshot must remain stable and still touch the table.

    A subsequent restored lift probe verifies that it really holds the dish;
    tabletop stability alone cannot establish a grasp.
    """
    before = env.object_state().clone()
    for _ in range(round(seconds/env.config['physics_dt'])):
        env.physics_step()
    now = env.object_state()
    low, _ = env.footprints.world_bounds(now, env.asset_index)
    table = env.origins[:, 2]+env.config['table_z']
    on_table = (low[:, 2]-table).abs() <= table_tolerance
    stable = torch.linalg.vector_norm(now[:, :3]-before[:, :3], dim=-1) < drift_limit
    return on_table & stable & (torch.linalg.vector_norm(now[:, 7:10], dim=-1) < .1)


def validate_restored_grasps(env, snapshot, config, *, pre_lift=False):
    """Reject grasps that only survive restoration in their original slot.

    Reassign complete relative states, never jitter contacts independently.
    Map each measured outcome back to its original candidate before filtering.
    """
    rounds = config.get('held_validation_permutations',2)
    if not isinstance(rounds,int) or isinstance(rounds,bool) or rounds < 1:
        raise ValueError('held_validation_permutations must be a positive integer')
    valid = torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
    for repeat in range(rounds):
        if hasattr(env,'pair_index'):
            permutation = env.env_ids.clone()
            for pair in env.pair_index.unique():
                ids = (env.pair_index==pair).nonzero().flatten()
                if len(ids)<2 and rounds>1:
                    raise ValueError('multi-asset preparation needs two or more slots per pair for restore validation')
                permutation[ids] = torch.roll(ids,repeat)
        else:
            permutation = torch.roll(env.env_ids,repeat*(env.num_envs//2+1))
        env.restore({key:value[permutation] for key,value in snapshot.items()})
        if pre_lift:
            measured = pre_lift_mask(env,config['held_validation_seconds'],
                config['max_held_drift'],config.get('pre_lift_table_tolerance',.015))
            target = pad_centers(env).mean(1)
            target[:,2] += config['lift_height']
            move(env,target,0.,2.0)
            measured &= held_mask(env,config['held_validation_seconds'],config['max_held_drift'])
        else:
            measured = held_mask(env,config['held_validation_seconds'],config['max_held_drift'])
        valid[permutation] &= measured
    return valid


def prepare_bank(env, config):
    cfg = config['curriculum']
    families = configured_families(cfg)
    vertical = 'transport_vertical' in families
    env.preparation_config = cfg
    path = Path(cfg['bank'])
    if path.exists():
        raise FileExistsError(f'reset bank already exists: {path}; select another path to regenerate')
    goal = cfg['entries_per_family_asset']
    accepted = [[] for _ in env.assets]
    counts = [0]*len(env.assets)
    max_attempts = cfg.get('max_generation_attempts',20)
    for attempt in range(max_attempts):
        env.reset(ordinary=True)
        env.asset_index = env.env_ids % len(env.assets)
        states = env.object_state().clone()
        states[:,:3] = env.origins+torch.tensor(env.config['object_position'],device=env.device)
        states[:,:2] += (torch.rand(env.num_envs,2,device=env.device)-.5)*.045
        states[:,3:7] = torch.tensor([1.,0,0,0],device=env.device)
        states[:,7:] = 0
        env._write_objects(env.env_ids,states)
        for _ in range(env.config['settle_steps']):
            env.physics_step()
        ordinary = env.snapshot(families.index('ordinary'))
        obj = env.object_state()
        offset = torch.tensor(cfg['grasp_offset_xy'],device=env.device).expand(env.num_envs,-1).clone()
        offset += (torch.rand_like(offset)-.5)*.018
        height = env.bounds[env.asset_index,1,2]
        pick = obj[:,:3].clone()
        pick[:,:2] += offset
        pick[:,2] = env.origins[:,2]+env.config['table_z']+height*cfg['grasp_height_fraction']+cfg['grasp_pad_z_offset']
        above = pick.clone()
        above[:,2] += .13
        move(env,above,-.0475,1.2)
        move(env,pick,-.0475,1.2)
        near_grasp = env.snapshot(families.index('near_grasp'))
        move(env,pick,0.,.9,interpolate=False)
        if vertical:
            pre_lift_valid = pre_lift_mask(env,cfg['held_validation_seconds'],
                cfg['max_held_drift'],cfg.get('pre_lift_table_tolerance',.015))
            transport_vertical = env.snapshot(families.index('transport_vertical'))
        lifted = pick.clone()
        lifted[:,2] += cfg['lift_height']
        move(env,lifted,0.,2.0)
        held = held_mask(env,cfg['held_validation_seconds'],cfg['max_held_drift'])
        if vertical:
            held &= pre_lift_valid
        transport = env.snapshot(families.index('transport_horizontal' if vertical else 'transport'))
        print('RESET_LIFT_DIAGNOSTIC '+json.dumps(dict(held=held.cpu().tolist(),
            object_positions=transport['object_state'][:,:3].cpu().tolist(),
            pad_positions=(pad_centers(env).mean(1)-env.origins).cpu().tolist())),flush=True)
        object_now = env.object_state()
        center = pad_centers(env).mean(1)
        delta = center-object_now[:,:3]
        place = env.bin.data.root_pos_w.clone()+delta
        place[:,2] += env.bin_bounds[1,2]+.055
        move(env,place,0.,2.5)
        # Object-to-pad offset rotates during transport. Recompute it instead
        # of assuming the pre-transport offset still places the dish over goal.
        desired_object = env.bin.data.root_pos_w.clone()
        desired_object[:,2] += env.bin_bounds[1,2]+.055
        for _ in range(round(cfg.get('align_seconds',2.)/.04)):
            correction = desired_object-env.object_state()[:,:3]
            target = pad_centers(env).mean(1)+correction
            move(env,target,0.,.04,interpolate=False)
        held &= held_mask(env,cfg['held_validation_seconds'],cfg['max_held_drift'])
        placement = env.snapshot(families.index('placement'))
        print('RESET_PLACE_DIAGNOSTIC '+json.dumps(dict(held=held.cpu().tolist(),
            object_positions=placement['object_state'][:,:3].cpu().tolist(),
            pad_positions=(pad_centers(env).mean(1)-env.origins).cpu().tolist())),flush=True)
        # The near-goal object must actually be above the bin, with a useful pose.
        local = env.object_state()[:,:3]-env.bin.data.root_pos_w
        held &= (local[:,:2].abs() < .055).all(-1)
        held &= local[:,2] > env.bin_bounds[1,2]+.005
        # Prove that restoring the table-level grasp still permits a real lift.
        # No tabletop snapshot is accepted solely because it stayed stationary.
        if vertical:
            held &= validate_restored_grasps(env,transport_vertical,cfg,pre_lift=True)
        # Restore both aerial snapshots, then check restored contact grasps hold.
        for snapshot in (transport,placement):
            held &= validate_restored_grasps(env,snapshot,cfg)
        for index in held.nonzero().flatten().cpu().tolist():
            asset = int(ordinary['asset_index'][index])
            if counts[asset] >= goal:
                continue
            snapshots = ((placement,transport,transport_vertical,near_grasp,ordinary) if vertical else
                         (placement,transport,near_grasp,ordinary))
            bundle = [{k:v[index].detach().cpu().clone() for k,v in snapshot.items()}
                      for snapshot in snapshots]
            accepted[asset].extend(bundle)
            counts[asset] += 1
        print('RESET_BANK_PROGRESS '+json.dumps(dict(attempt=attempt+1,accepted_grasps=counts,
                                                    required_per_asset=goal)),flush=True)
        if min(counts) >= goal:
            break
    if min(counts) < goal:
        raise RuntimeError(f'incomplete physical grasp coverage {counts}; bank not published')
    rows = [row for group in accepted for row in group]
    tensors = {key:torch.stack([row[key] for row in rows]) for key in rows[0]}
    metadata = dict(dish_ids=env.config['dish_ids'],bin_id=env.config['bin_id'],arm=env.config['arm'],
        bin_position=env.config['bin_position'],env_config=env.config,preparation=cfg,
        families=list(families),source='contact_only_ik_full_gravity',
        accepted_grasps_per_asset=counts,held_states_restored_and_validated=True,
        held_validation_permutations=cfg.get('held_validation_permutations',2),
        pre_lift_grasps_restored_and_lift_validated=vertical)
    bank = ResetBank(dict(format='alphanist_dish_reset_v1',metadata=metadata,tensors=tensors))
    bank.save(path)
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('RESET_BANK_COMPLETE '+json.dumps(dict(path=str(path),entries=len(bank))),flush=True)


def validate_bank(env,config):
    """Physical oracle probe: restored near-goal states can earn final success.

    This is a correctness test, not policy training or a capacity benchmark.
    """
    if env.bank is None:
        raise ValueError('bank validation requires a prepared reset bank')
    env.preparation_config = config['curriculum']
    candidates = (env.bank.tensors['family'] == 0).nonzero().flatten()
    entries = candidates[torch.arange(env.num_envs,device=env.device)%len(candidates)]
    snapshot = {k:v[entries].clone() for k,v in env.bank.tensors.items()}
    env.restore(snapshot)
    held,hold_details = held_mask(env,config['curriculum']['held_validation_seconds'],
                     config['curriculum']['max_held_drift'],return_details=True)
    if not held.all():
        failed = (~held).nonzero().flatten()
        report = dict(test='restored_placement_hold',success=False,entries=entries.cpu().tolist(),
                      failed_slots=failed.cpu().tolist(),details=hold_details)
        Path(config['curriculum']['bank']).with_suffix('.validation.json').write_text(json.dumps(report,indent=2)+'\n')
        raise RuntimeError(f'held-state restoration failed in {len(failed)}/{env.num_envs} slots; '
                           'see reset-bank .validation.json for drift and speed diagnostics')
    center = pad_centers(env).mean(1)
    move(env,center,-.0475,.7,interpolate=False)
    retreat = pad_centers(env).mean(1)
    retreat[:,2] += .2
    move(env,retreat,-.0475,1.2)
    for _ in range(env.outcome.window+1):
        for _ in range(env.config['decimation']):
            env.physics_step()
        success,checks = env.check_outcome()
    by_asset = {}
    for index,name in enumerate(env.config['dish_ids']):
        selected = env.asset_index == index
        by_asset[name] = bool(success[selected].any())
    result = dict(test='restored_grasp_open_withdraw_final_verifier',num_envs=env.num_envs,
        success=success.cpu().tolist(),by_asset=by_asset,
        checks={k:v.cpu().tolist() for k,v in checks.items()},
        final_object_state=env.object_state().cpu().tolist())
    path = Path(config['curriculum']['bank']).with_suffix('.validation.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print('RESET_BANK_VALIDATION '+json.dumps(result),flush=True)
    # Some geometries need additional alignment before release. Bootstrap only
    # requires positive terminal outcomes somewhere in the shared task mixture;
    # preserve per-shape results rather than mislabeling them all successful.
    if not any(by_asset.values()):
        raise RuntimeError(f'no near-goal reset produced a positive task signal: {by_asset}')
    return result
