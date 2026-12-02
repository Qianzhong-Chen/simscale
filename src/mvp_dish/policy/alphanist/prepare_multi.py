"""Resumable, physically validated six-stage banks across plate/bin/arm groups."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import torch
from .curriculum import ResetBank, REACH_FAMILIES
from .prepare import move,pad_centers,held_mask,pre_lift_mask,validate_restored_grasps


def preparation_signature(config):
    """Bind cached proofs to geometry/physics and validation, allowing proposal tuning."""
    env = {key:value for key,value in config['env'].items() if key not in ('num_envs','slot_pair_indices')}
    keys = ('bank','families','entries_per_pair_arm','procedural_families','held_validation_seconds',
            'max_held_drift','pre_lift_table_tolerance','held_validation_permutations','validate_release')
    contract = {key:config['curriculum'].get(key) for key in keys}
    return hashlib.sha256(json.dumps(dict(env=env,validation=contract),sort_keys=True).encode()).hexdigest()


def release_probe(env,snapshot):
    env.restore(snapshot)
    move(env,pad_centers(env).mean(1),-.0475,.7,interpolate=False)
    if env.outcome.release_hold is None:  # with a release hold the arm must stay where it let go
        retreat = pad_centers(env).mean(1);retreat[:,2] += .2
        move(env,retreat,-.0475,1.2)
    for _ in range(env.outcome.window+1):
        for _ in range(env.config['decimation']):
            env.physics_step()
        success,_ = env.check_outcome()
    return success


def prepare_multi_bank(env,config):
    cfg = config['curriculum']
    if env.families!=REACH_FAMILIES:
        raise ValueError('multi-asset preparation requires the six-stage curriculum')
    env.preparation_config = cfg
    path = Path(cfg['bank'])
    if path.exists():
        raise FileExistsError(f'reset bank already exists: {path}')
    pairs,quota = len(env.pairs),cfg['entries_per_pair_arm']
    counts = torch.zeros(pairs*2,dtype=torch.long)
    accepted = None
    progress_path = path.with_suffix('.generation.pt')
    signature = preparation_signature(config)
    proposal_history = []
    start = 0
    if progress_path.exists():
        saved = torch.load(progress_path,map_location='cpu',weights_only=False)
        if saved['signature']!=signature:
            raise ValueError('partial bank settings differ; use another bank path or restore its generation config')
        counts,accepted,start = saved['counts'],saved['accepted'],saved['attempt']
        proposal_history = saved.get('proposal_history',[])
        torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng']:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    if not proposal_history or proposal_history[-1]['settings']!=cfg:
        proposal_history.append(dict(first_attempt=start+1,settings=dict(cfg)))
    required_pairs = (counts.reshape(pairs,2)<quota).any(-1).to(env.device)
    slot_counts = torch.bincount(env.pair_index,minlength=pairs)
    if bool((required_pairs&(slot_counts<2)).any()):
        raise ValueError('preparation requires at least two environments for every incomplete pair')
    arm_rank = torch.zeros_like(env.env_ids)
    for pair in env.pair_index.unique():
        ids = (env.pair_index==pair).nonzero().flatten()
        arm_rank[ids] = torch.arange(len(ids),device=env.device)%2
    for attempt in range(start,start+cfg['max_generation_attempts']):
        started = time.monotonic()
        checks = {}
        print('RESET_BANK_ATTEMPT '+json.dumps(dict(attempt=attempt+1,accepted_sequences=int(counts.sum()),
            target_sequences=pairs*2*quota)),flush=True)
        def phase(name,mask=None):
            print('RESET_BANK_PHASE '+json.dumps(dict(attempt=attempt+1,phase=name,
                seconds=round(time.monotonic()-started,1),valid=None if mask is None else int(mask.sum()))),flush=True)
        desired_arms = (arm_rank+attempt)%2
        completed = (counts.reshape(pairs,2)>=quota).to(env.device)[env.pair_index]
        desired_arms = torch.where(completed[:,0]&~completed[:,1],1,desired_arms)
        desired_arms = torch.where(completed[:,1]&~completed[:,0],0,desired_arms)
        layout_overrides = {}
        if cfg.get('bank_layout_max_arm_reach_xy') is not None:
            layout_overrides = dict(max_arm_reach_xy=cfg['bank_layout_max_arm_reach_xy'],
                                    max_attempts=cfg.get('bank_layout_max_attempts',4096))
        env.reset(ordinary=True,arm_indices=desired_arms,layout_overrides=layout_overrides)
        for _ in range(env.config['settle_steps']):
            env.physics_step()
        ordinary = env.snapshot(env.families.index('ordinary'))
        phase('ordinary')
        obj = env.object_state()
        radius = env.bounds[env.asset_index,1,:2].abs().amin(-1)
        scale = (radius/.07).clamp(.4,1.5)*cfg['grasp_offset_scales'][attempt%len(cfg['grasp_offset_scales'])]
        offset = torch.tensor(cfg['grasp_offset_xy'],device=env.device)[None]*scale[:,None]
        offset[:,1] *= 1-2*env.arm_index
        offset += (torch.rand_like(offset)-.5)*cfg.get('grasp_offset_jitter',.018)
        pick = obj[:,:3].clone();pick[:,:2] += offset
        height = env.bounds[env.asset_index,1,2]-env.bounds[env.asset_index,0,2]
        z_offsets = torch.tensor(cfg.get('grasp_pad_z_offsets',[cfg['grasp_pad_z_offset']]),device=env.device)
        z_offset = z_offsets[torch.randint(len(z_offsets),(env.num_envs,),device=env.device)]
        pick[:,2] = env.origins[:,2]+env.config['table_z']+height*cfg['grasp_height_fraction']+z_offset
        above = pick.clone();above[:,2] += cfg['reach_height']
        move(env,above,-.0475,1.2)
        reach_valid = (pad_centers(env).mean(1)-above).norm(dim=-1)<cfg['reach_position_tolerance']
        reach = env.snapshot(env.families.index('reach'))
        phase('reach',reach_valid)
        move(env,pick,-.0475,1.2)
        near = env.snapshot(env.families.index('near_grasp'))
        move(env,pick,0.,.9,interpolate=False)
        valid = pre_lift_mask(env,cfg['held_validation_seconds'],cfg['max_held_drift'],cfg['pre_lift_table_tolerance'])
        valid &= reach_valid
        checks['reach_and_table_grasp'] = int(valid.sum())
        vertical = env.snapshot(env.families.index('transport_vertical'))
        phase('transport_vertical',valid)
        clearances = torch.tensor(cfg.get('placement_clearances',[cfg.get('placement_clearance',.055)]),device=env.device)
        clearance = clearances[torch.randint(len(clearances),(env.num_envs,),device=env.device)]
        lifted = pick.clone()
        lifted[:,2] += torch.maximum(torch.full_like(height,cfg['lift_height']),
                                    env.bin_bounds[:,1,2]+clearance+cfg.get('transport_height_margin',.04))
        move(env,lifted,0.,2.)
        valid &= held_mask(env,cfg['held_validation_seconds'],cfg['max_held_drift'])
        checks['lifted'] = int(valid.sum())
        horizontal = env.snapshot(env.families.index('transport_horizontal'))
        phase('transport_horizontal',valid)
        desired_object = env.bin.data.root_pos_w.clone()
        desired_object[:,2] += env.bin_bounds[:,1,2]+clearance
        move(env,desired_object+pad_centers(env).mean(1)-env.object_state()[:,:3],0.,2.5)
        for _ in range(round(cfg['align_seconds']/.04)):
            move(env,pad_centers(env).mean(1)+desired_object-env.object_state()[:,:3],0.,.04,interpolate=False)
        valid &= held_mask(env,cfg['held_validation_seconds'],cfg['max_held_drift'])
        placement = env.snapshot(env.families.index('placement'))
        local = env.object_state()[:,:3]-env.bin.data.root_pos_w
        valid &= (local[:,:2].abs()<.055).all(-1)&(local[:,2]>env.bin_bounds[:,1,2]+.005)
        checks['above_bin'] = int(valid.sum())
        phase('placement',valid)
        valid &= validate_restored_grasps(env,vertical,cfg,pre_lift=True)
        for snapshot in (horizontal,placement):
            valid &= validate_restored_grasps(env,snapshot,cfg)
        phase('restored_grasps',valid)
        if cfg.get('validate_release',True):
            valid &= release_probe(env,placement)
        checks['restored_and_released'] = int(valid.sum())
        procedural = cfg.get('procedural_families',[])
        snapshots = tuple(snapshot for family,snapshot in zip(env.families,(placement,horizontal,vertical,near,reach,ordinary))
                          if family not in procedural)
        if accepted is None:
            accepted = {key:torch.zeros(pairs*2*quota*len(snapshots),*value.shape[1:],dtype=value.dtype)
                        for key,value in ordinary.items()}
        cached = {key:torch.stack([snapshot[key] for snapshot in snapshots],dim=1).cpu() for key in ordinary}
        for index in valid.nonzero().flatten().cpu().tolist():
            group = int(cached['pair_index'][index,0])*2+int(cached['arm_index'][index,0])
            if counts[group]>=quota:
                continue
            first = (group*quota+int(counts[group]))*len(snapshots)
            for key,value in cached.items():
                accepted[key][first:first+len(snapshots)] = value[index]
            counts[group] += 1
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = progress_path.with_suffix('.tmp')
        torch.save(dict(signature=signature,counts=counts,accepted=accepted,attempt=attempt+1,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            proposal_history=proposal_history),temporary)
        temporary.replace(progress_path)
        print('RESET_BANK_PROGRESS '+json.dumps(dict(attempt=attempt+1,pair_arm_groups=pairs*2,
            completed_groups=int((counts>=quota).sum()),minimum=int(counts.min()),maximum=int(counts.max()),required=quota,
            accepted_sequences=int(counts.sum()),target_sequences=pairs*2*quota,
            seconds=round(time.monotonic()-started,1),checks=checks)),flush=True)
        if bool((counts>=quota).all()):
            break
    if not bool((counts>=quota).all()):
        missing = [dict(plate=env.assets[config['env']['_assets']['pairs'][i//2][0]]['id'],
            bin=env.bin_assets[config['env']['_assets']['pairs'][i//2][1]]['id'],arm=('left','right')[i%2],entries=int(counts[i]))
            for i in (counts<quota).nonzero().flatten().tolist()]
        path.with_suffix('.missing.json').write_text(json.dumps(missing,indent=2)+'\n')
        raise RuntimeError(f'{len(missing)} pair/arm groups incomplete; progress saved for resume in {progress_path}')
    metadata = dict(dish_ids=config['env']['dish_ids'],bin_ids=config['env']['bin_ids'],
        pairs=config['env']['_assets']['pairs'],families=list(env.families),env_config=env.config,
        assignment_sha256=config['env']['_assets']['sha256'],preparation=cfg,
        held_states_restored_and_validated=True,pre_lift_grasps_restored_and_lift_validated=True,
        arm_positions=env.arm_positions.cpu().tolist(),
        nearest_pickup_arm=True,source='contact_only_ik_full_gravity',entries_per_pair_arm=quota,
        procedural_families=cfg.get('procedural_families',[]))
    metadata['proposal_history'] = proposal_history
    metadata['terminal_release_probe_validated'] = cfg.get('validate_release',True)
    bank = ResetBank(dict(format='alphanist_dish_reset_v2',metadata=metadata,tensors=accepted))
    bank.save(path)
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    path.with_suffix('.coverage.json').write_text(json.dumps(bank.coverage(),indent=2)+'\n')
    progress_path.unlink(missing_ok=True)
    path.with_suffix('.missing.json').unlink(missing_ok=True)
    print('RESET_BANK_COMPLETE '+json.dumps(dict(path=str(path),entries=len(bank))),flush=True)


def validate_multi_bank(env,config):
    """Probe every placement and every arm, in waves matched to fixed asset slots."""
    env.preparation_config = config['curriculum']
    candidates = (env.bank.tensors['family']==env.families.index('placement')).nonzero().flatten()
    groups = [(candidates[env.bank.tensors['pair_index'][candidates]==pair]).tolist() for pair in range(len(env.pairs))]
    rows = []
    for wave in range(max(len(group) for group in groups)):
        entries = torch.tensor([groups[int(pair)][wave%len(groups[int(pair)])] for pair in env.pair_index.cpu()],device=env.device)
        env.reset(bank_entries=entries)
        held = held_mask(env,config['curriculum']['held_validation_seconds'],config['curriculum']['max_held_drift'])
        if not bool(held.all()):
            raise RuntimeError(f'{int((~held).sum())} placement grasps failed restoration in validation wave {wave}')
        center = pad_centers(env).mean(1)
        move(env,center,-.0475,.7,interpolate=False)
        retreat = pad_centers(env).mean(1);retreat[:,2] += .2
        move(env,retreat,-.0475,1.2)
        for _ in range(env.outcome.window+1):
            for _ in range(env.config['decimation']):
                env.physics_step()
            success,checks = env.check_outcome()
        for slot,entry in enumerate(entries.cpu().tolist()):
            rows.append(dict(entry=entry,pair=int(env.pair_index[slot]),arm=int(env.arm_index[slot]),
                             success=bool(success[slot]),checks={k:bool(v[slot]) for k,v in checks.items()}))
    unique = {}
    for row in rows:
        if row['entry'] in unique:
            previous = unique[row['entry']]
            previous['success'] &= row['success']
            previous['checks'] = {key:value and row['checks'][key] for key,value in previous['checks'].items()}
        else:
            unique[row['entry']] = row
    failed = [pair for pair in range(len(env.pairs)) if not any(row['success'] for row in unique.values() if row['pair']==pair)]
    result = dict(test='multi_asset_restored_release_withdraw',episodes=len(unique),successes=sum(r['success'] for r in unique.values()),
                  pairs_without_positive_probe=failed,trajectories=list(unique.values()))
    Path(config['curriculum']['bank']).with_suffix('.validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if failed:
        raise RuntimeError(f'{len(failed)} plate/bin pairs have no successful release probe; see bank validation report')
    print('RESET_BANK_VALIDATION '+json.dumps({k:v for k,v in result.items() if k!='trajectories'}),flush=True)
    return result
