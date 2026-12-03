"""Actor-only evaluation of frozen reset distributions, with validated MP4s."""
import copy
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
import yaml
from .env import AlphaDishEnv
from .model import make_actor
from .curriculum import bank_families
from .configuration import use_multi_assets, yamlab_paths
from .evaluation_plan import DISTRIBUTIONS, ORDINARY_DISTRIBUTIONS, reset_plan, evaluation_metrics, evaluation_output_directory
from rsl_rl.storage.vla_warmup_cache import RGBVideo
from rsl_rl.utils.video import probe_video


def evaluate(request_config,checkpoint):
    if checkpoint is None:
        raise ValueError('--checkpoint is required for evaluation')
    checkpoint = Path(checkpoint).resolve()
    data = torch.load(checkpoint,map_location='cpu',weights_only=False)
    if data.get('format') not in ('alphanist_dish_ppo_v1','alphanist_dish_actor_v1'):
        raise ValueError('incompatible AlphaNIST checkpoint')
    # The checkpoint's own config (assets, robot, bank, geometry cache) holds the training host's absolute paths.
    data['config'] = yamlab_paths.remap(data['config'])
    gui = os.environ.get('ALPHANIST_GUI') == '1'  # with a desktop: watch in the Isaac window (env constructors)
    config, evaluation = data['config'],request_config['evaluation']
    distributions = evaluation.get('distributions',['ordinary'])
    if not distributions or len(set(distributions)) != len(distributions) or any(d not in DISTRIBUTIONS for d in distributions):
        raise ValueError('evaluation.distributions must be unique supported distributions')
    trajectories = evaluation['trajectories']
    env_cfg = copy.deepcopy(config['env'])
    env_cfg['num_envs'] = min(evaluation.get('num_envs',4),trajectories)
    env_cfg['seed'] = evaluation['seed']
    if 'ordinary_perturbed' in distributions:
        if not use_multi_assets(env_cfg):
            raise ValueError('ordinary_perturbed evaluation requires the multi-asset environment')
        # Checkpoints trained before perturbed starts take the ranges from the request config.
        env_cfg['ordinary_arm_start'] = env_cfg.get('ordinary_arm_start') or request_config['env'].get('ordinary_arm_start')
    if use_multi_assets(env_cfg):
        pair_count = len(env_cfg['_assets']['pairs'])
        env_cfg['slot_pair_indices'] = [(evaluation['seed']+i)%pair_count for i in range(env_cfg['num_envs'])]
    random.seed(env_cfg['seed']); np.random.seed(env_cfg['seed']); torch.manual_seed(env_cfg['seed'])
    needs_bank = any(d not in ORDINARY_DISTRIBUTIONS for d in distributions)
    env_type = AlphaDishEnv
    if use_multi_assets(env_cfg):
        from .multi_env import MultiAssetDishEnv
        env_type = MultiAssetDishEnv
    env = env_type(env_cfg,config['curriculum'] if needs_bank else None,
                       render=evaluation['record_video'],allow_unprepared=not needs_bank)
    env.auto_reset,env.update_sampler,env.force_ordinary = False,False,False
    if 'curriculum' in distributions:
        if data.get('sampler') is None:
            raise ValueError('current curriculum requires a training checkpoint containing sampler state')
        env.sampler.load_state_dict(data['sampler'])
    actor = make_actor(env.get_observations(),config['model'],env.num_actions).to(env.device).eval()
    actor.load_state_dict(data['actor_state_dict'])
    action_mode = evaluation.get('action_mode','deterministic')
    if action_mode not in ('deterministic','stochastic'):
        raise ValueError('evaluation.action_mode must be deterministic or stochastic')
    output = Path(evaluation.get('output_dir') or evaluation_output_directory(config,evaluation,checkpoint))
    output = output.expanduser().resolve()
    # The launcher creates this folder first to keep its config and native log here.
    output.mkdir(parents=True,exist_ok=True)
    if (output/'results.json').exists():
        raise FileExistsError(f'evaluation results already exist: {output}')
    resolved = copy.deepcopy(config)
    resolved['env'] = env_cfg
    resolved['evaluation'] = dict(evaluation,output_dir=str(output))
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(resolved,sort_keys=False))
    video_output = output if evaluation['record_video'] else None
    results, video_checks = [],[]
    for distribution in distributions:
        seed = evaluation['seed']+1009*DISTRIBUTIONS.index(distribution)
        plan = reset_plan(env.bank,distribution,trajectories,seed,
                          env.sampler.probabilities if distribution == 'curriculum' else None,
                          slot_pair_indices=env.pair_index if use_multi_assets(env_cfg) else None,
                          entry_labels=getattr(env.sampler,'entry_labels',None))
        torch.manual_seed(seed)
        destination = video_output/distribution if video_output else None
        if destination:
            destination.mkdir()
        for base in range(0,trajectories,env.num_envs):
            count = min(env.num_envs,trajectories-base)
            if distribution in ORDINARY_DISTRIBUTIONS:
                assets = torch.arange(base,base+env.num_envs,device=env.device)%len(env.assets)
                options = dict(perturb_arms=distribution == 'ordinary_perturbed') if use_multi_assets(env_cfg) else {}
                env.reset(ordinary=True,asset_indices=assets,**options)
            else:
                entries = plan[base:base+count]
                if count < env.num_envs:
                    entries = torch.cat((entries,entries[-1:].expand(env.num_envs-count)))
                env.reset(bank_entries=entries)
            active = np.arange(env.num_envs) < count
            env.finished[count:] = True
            writers = {}
            placed_steps,placed_speed = np.zeros(env.num_envs),np.zeros(env.num_envs)
            placing_steps,placing_speed = np.zeros(env.num_envs),np.zeros(env.num_envs)
            try:
                for _ in range(env.max_episode_length):
                    with torch.no_grad():
                        active_ids = torch.as_tensor(np.flatnonzero(active),device=env.device)
                        action = torch.zeros(env.num_envs,env.num_actions,device=env.device)
                        action[active_ids] = actor(env.get_observations()[active_ids],
                                                  stochastic_output=action_mode == 'stochastic')
                        _,reward,done,extras = env.step(action)
                    if evaluation['record_video'] or gui:
                        env.sim.render()
                    if evaluation['record_video']:
                        frames = env.scene['top_camera'].data.output['rgb'][...,:3].cpu().numpy()
                        for slot in np.flatnonzero(active):
                            frame = frames[slot]
                            if slot not in writers:
                                path = destination/f'trajectory_{base+slot:04d}.mp4'
                                writers[slot] = RGBVideo(path,frame.shape,evaluation['fps'])
                            writers[slot].write(frame)
                    if 'post_release' in extras:
                        placed = extras['post_release'].cpu().numpy() & active
                        placed_steps += placed
                        placed_speed += extras['arm_speed'].cpu().numpy()*placed
                    if 'placement' in extras:
                        placing = extras['placement'].cpu().numpy() & active
                        placing_steps += placing
                        placing_speed += extras['arm_speed'].cpu().numpy()*placing
                    ended = (done | extras['success']).cpu().numpy() & active
                    ended_ids = torch.as_tensor(np.flatnonzero(ended),device=env.device)
                    env.finished[ended_ids] = True
                    for slot in np.flatnonzero(ended):
                        row = dict(trajectory=base+int(slot),distribution=distribution,slot=int(slot),
                            success=bool(extras['success'][slot]),steps=int(env.episode_length_buf[slot]),
                            asset=env_cfg['dish_ids'][int(env.asset_index[slot])],
                            family='ordinary' if distribution in ORDINARY_DISTRIBUTIONS else
                                   bank_families(env.bank)[int(extras['family'][slot])],
                            reset_entry=int(env.bank_entries[slot]) if distribution not in ORDINARY_DISTRIBUTIONS else None,
                            checks={k:bool(v[slot]) for k,v in extras['checks'].items()})
                        row['seconds'] = row['steps']*env.dt
                        # Mean active-arm joint speed (rad/s) while the plate rested in the bin.
                        row['post_release_arm_speed'] = (float(placed_speed[slot]/placed_steps[slot])
                                                         if placed_steps[slot] else None)
                        # The same while the plate was over the bin, from release on.
                        row['placement_arm_speed'] = (float(placing_speed[slot]/placing_steps[slot])
                                                      if placing_steps[slot] else None)
                        if use_multi_assets(env_cfg):
                            row['bin'] = env_cfg['bin_ids'][int(env.bin_index[slot])]
                            row['arm'] = ('left','right')[int(env.arm_index[slot])]
                            row['pair_index'] = int(env.pair_index[slot])
                        row['termination'] = ('success' if row['success'] else
                            'failure' if extras.get('failed') is not None and bool(extras['failed'][slot]) else
                            'timeout' if extras.get('timeout') is not None and bool(extras['timeout'][slot]) else 'terminated')
                        if slot in writers:
                            writer = writers.pop(slot)
                            writer.close()
                            info = probe_video(writer.path)
                            assert info['codec_name'] == 'h264' and info['pix_fmt'] == 'yuv420p'
                            if int(info['nb_read_frames']) != row['steps']:
                                raise ValueError('video frame count differs from terminal episode length')
                            video_checks.append(dict(path=str(writer.path),distribution=distribution,**info))
                            row['video'] = str(writer.path)
                            row['video_frames'] = int(info['nb_read_frames'])
                        results.append(row)
                        active[slot] = False
                        print('ALPHANIST_EVAL_PROGRESS '+json.dumps(dict(completed=len(results),
                            successes=sum(r['success'] for r in results))),flush=True)
                    if not active.any():
                        break
                if active.any():
                    raise RuntimeError('evaluation exceeded episode horizon without terminal outcomes')
            finally:
                for writer in writers.values():
                    writer.close()
    metrics = evaluation_metrics(results)
    report = dict(checkpoint=str(checkpoint),distributions=distributions,
        success_count=sum(r['success'] for r in results),trajectories=results,videos=video_checks,
        training_updates=data.get('updates'),evaluation_config=evaluation,metrics=metrics,
        outcome_config=env_cfg['outcome'],
        bank_sha256=data.get('reset_bank_sha256'),action_mode=action_mode,video_camera='top_camera',
        video_output=str(video_output) if video_output else None)
    (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ALPHANIST_EVALUATION '+json.dumps(dict(output=str(output),metrics=metrics,
        video_output=str(video_output) if video_output else None,
        successes=report['success_count'],trajectories=len(results),videos=len(video_checks))),flush=True)
    return output
