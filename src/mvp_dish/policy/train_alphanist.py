"""Independent AlphaNIST-style training, reset preparation, evaluation and smoke tests."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil

POLICY = Path(__file__).resolve().parent
for path in (POLICY,POLICY.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0,str(path))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=POLICY/'alphanist/config/train.yaml')
    parser.add_argument('--mode',choices=['train','prepare','validate','eval','smoke'],default='train')
    parser.add_argument('--num-envs',type=int)
    parser.add_argument('--updates',type=int)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--set',action='append',default=[],metavar='KEY=JSON',
                        help='nested config override, e.g. --set evaluation.record_video=true (repeatable)')
    parser.add_argument('--receipt',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    return parser


def training_settings_summary(config):
    """Show resolved, active settings before a long simulator worker starts."""
    algorithm,training = config['algorithm'],config['training']
    actor = config['model']['actor']
    schedule = training.get('learning_rate_schedule')
    decay = (f"cosine -> {schedule['min_learning_rate']:g} / {schedule['decay_updates']} updates"
             if schedule else algorithm['schedule'])
    bounds = (f"[{actor['min_std']:g},{actor['max_std']:g}]" if actor.get('min_std') is not None
              and actor.get('max_std') is not None else 'unbounded')
    from alphanist.curriculum import configured_families
    families = configured_families(config['curriculum'])
    main = (f"Settings: LR={algorithm['learning_rate']:g} ({decay}); std={bounds}; "
            f"mean_limit={actor.get('mean_limit','unbounded')}; entropy={algorithm['entropy_coef']:g}; "
            f"SGS mix={config['curriculum'].get('uniform_mix',0.):.0%}; "
            f"SGS offset={config['curriculum'].get('success_offset',0.):g}")
    main += ('\nCurriculum: '+','.join(families)+
             f"; containment={config['env']['outcome'].get('containment_geometry','mesh')}"+
             f"\nReset bank: {config['curriculum']['bank']}")
    if config['env'].get('_assets'):
        assets = config['env']['_assets']
        main += f"\nAssets: {len(assets['plates'])} plates, {len(assets['bins'])} bins, {len(assets['pairs'])} compatible pairs; arm={config['env']['arm']}"
    evaluation = config['evaluation']
    interval = evaluation.get('every_updates',0)
    if not interval:
        return main+'\nPeriodic eval: disabled'
    periodic = evaluation.get('periodic',{})
    distributions = periodic.get('distributions',['balanced_bank','ordinary'])
    count = periodic.get('trajectories',48)
    video_distributions = periodic.get('video_distributions',distributions)
    videos = periodic.get('video_trajectories',1)*len(video_distributions) if evaluation.get('record_video',True) else 0
    return main+(f"\nPeriodic eval: every {interval} updates; "
                 f"{count} x {','.join(distributions)}; {videos} top-camera MP4s")


def main():
    from alphanist.configuration import load_config,use_multi_assets
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    for item in args.set:  # --set a.b.c=<json>, as train_anj.py
        key,value = item.split('=',1)
        *parents,last = key.split('.')
        node = config
        for part in parents:
            node = node.setdefault(part,{})
        node[last] = json.loads(value)
    if args.resume:
        import torch
        saved = torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved.get('format') != 'alphanist_dish_ppo_v1':
            parser.error('resume requires an AlphaNIST training checkpoint')
        for key in ('env','model','curriculum'):
            config[key] = saved['config'][key]
    from alphanist.model import split_model_config
    config['model'] = split_model_config(config['model'])
    if args.mode in ('prepare','validate'):
        # Stored bank stages are generated and replayed from the rest pose.
        config['env'].pop('ordinary_arm_start',None)
    if args.num_envs is not None:
        config['env']['num_envs'] = args.num_envs
        if args.mode == 'eval':
            config['evaluation']['num_envs'] = args.num_envs
    elif args.mode in ('prepare','validate') and use_multi_assets(config['env']):
        config['env']['num_envs'] = len(config['env']['_assets']['pairs'])*config['curriculum']['generation_envs_per_pair']
    if args.mode=='prepare' and use_multi_assets(config['env']) and config['curriculum'].get('focus_incomplete_pairs',False):
        progress=Path(config['curriculum']['bank']).with_suffix('.generation.pt')
        if progress.is_file():
            import torch
            saved_progress=torch.load(progress,map_location='cpu',weights_only=False)
            pending=(saved_progress['counts'].reshape(-1,2)<config['curriculum']['entries_per_pair_arm']).any(-1).nonzero().flatten().tolist()
            if pending:
                count=config['env']['num_envs']
                if count<2*len(pending):
                    parser.error('focused preparation needs at least two slots per incomplete pair')
                config['env']['slot_pair_indices']=[pending[i%len(pending)] for i in range(count)]
                print(f'RESET_BANK_FOCUS pairs={len(pending)} environments={count}',flush=True)
    if args.updates is not None:
        config['training']['total_updates'] = args.updates
    for value in (config['env']['num_envs'],config['env']['episode_seconds'],
                  config['training']['rollout_steps'],config['training']['total_updates'],
                  config['checkpoint']['every_updates'],config['algorithm']['num_learning_epochs'],
                  config['algorithm']['num_mini_batches']):
        if value <= 0:
            parser.error('environment counts, durations, rollout lengths and update budgets must be positive')
    if config['env']['num_envs']*config['training']['rollout_steps'] < config['algorithm']['num_mini_batches']:
        parser.error('PPO minibatches cannot exceed rollout transitions')
    if config.get('evaluation',{}).get('every_updates',0) < 0:
        parser.error('evaluation.every_updates must be nonnegative')
    if args.mode == 'prepare' and Path(config['curriculum']['bank']).exists():
        parser.error('reset bank already exists; select a different bank path in config to regenerate')
    from alphanist.curriculum import configured_families
    configured_families(config['curriculum'])
    if args.mode in ('train','validate') and not Path(config['curriculum']['bank']).is_file():
        parser.error('configured reset bank is missing; prepare it with --mode prepare before training')
    arm_start = config['env'].get('ordinary_arm_start')
    if args.mode == 'train' and arm_start and not Path(arm_start['pool']).is_file():
        parser.error('configured arm start pool is missing; build it with build_arm_start_pool.py before training')
    logging = config.get('logging',{})
    if logging.get('console','compact') not in ('compact','verbose'):
        parser.error('logging.console must be compact or verbose')
    if args.mode == 'train' and not args.worker:
        from alphanist.console import run_worker
        import yaml
        run_dir = (args.run_dir if args.run_dir else Path(config['checkpoint']['root'])/config['task']/
                   config['model_name']/datetime.now().astimezone().strftime('%Y%m%d/%H%M%S')).resolve()
        run_dir.mkdir(parents=True,exist_ok=True)
        launch_config = run_dir/'launch_config.yaml'
        launch_config.write_text(yaml.safe_dump(config,sort_keys=False))
        shutil.copyfile(args.config,run_dir/'source_config.yaml')
        print(f'Run: {run_dir}\nFull log: {run_dir/"train.log"}',flush=True)
        print(training_settings_summary(config),flush=True)
        # Release all simulation/GPU resources before launching camera evaluation.
        with tempfile.TemporaryDirectory(prefix='alphanist_train_') as directory:
            receipt = Path(directory)/'result.json'
            run_worker([sys.executable,__file__,*sys.argv[1:],'--worker','--receipt',str(receipt),
                        '--run-dir',str(run_dir),'--config',str(launch_config)],run_dir/'train.log',
                       total=config['training']['total_updates'],initial=saved['updates'] if args.resume else 0,
                       options=logging)
            checkpoint = json.loads(receipt.read_text())['checkpoint']
            print(f'Training complete. Checkpoint: {checkpoint}',flush=True)
            if config['evaluation']['at_end']:
                from alphanist.periodic import evaluate_checkpoint
                report = evaluate_checkpoint(config,checkpoint,options=logging)
                print(f"Evaluation: {report['successes']}/{report['trajectories']} successes. "
                      f"Results: {report['output']}",flush=True)
        return
    if args.mode == 'eval' and not args.worker:
        from alphanist.periodic import evaluate_checkpoint
        if args.checkpoint is None:
            parser.error('--checkpoint is required for evaluation')
        report = evaluate_checkpoint(config,args.checkpoint,options=logging)
        print(f"Evaluation: {report['successes']}/{report['trajectories']} successes. "
              f"Results: {report['output']}",flush=True)
        return
    import random
    import numpy as np
    import torch
    seed = config['env']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if args.mode == 'eval':
        from alphanist.evaluation import evaluate
        evaluate(config,args.checkpoint)
        return
    from alphanist.env import AlphaDishEnv
    if use_multi_assets(config['env']):
        from alphanist.multi_env import MultiAssetDishEnv
        env = MultiAssetDishEnv(config['env'],config['curriculum'],
            load_bank=args.mode!='prepare',allow_unprepared=args.mode in ('prepare','smoke'),
            sample_observations=args.mode not in ('prepare','validate'))
    else:
        env = AlphaDishEnv(config['env'],config['curriculum'] if args.mode!='prepare' else None,
                           allow_unprepared=args.mode in ('prepare','smoke'))
    if args.mode == 'prepare':
        if use_multi_assets(config['env']):
            from alphanist.prepare_multi import prepare_multi_bank
            prepare_multi_bank(env,config)
        else:
            from alphanist.prepare import prepare_bank
            prepare_bank(env,config)
    elif args.mode == 'validate':
        if use_multi_assets(config['env']):
            from alphanist.prepare_multi import validate_multi_bank
            validate_multi_bank(env,config)
        else:
            from alphanist.prepare import validate_bank
            validate_bank(env,config)
    elif args.mode == 'smoke':
        from alphanist.runner import make_algorithm
        alg = make_algorithm(env,config)
        obs = env.get_observations()
        before = alg.actor.cloud_encoder[1].weight.detach().clone()
        count = [0]
        alg.optimizer.register_step_post_hook(lambda *a: count.__setitem__(0,count[0]+1))
        with torch.no_grad():
            for _ in range(config['training']['rollout_steps']):
                action = alg.act(obs)
                obs,reward,done,extras = env.step(action)
                assert all(torch.isfinite(v).all() for v in obs.values())
                alg.process_env_step(obs,reward,done,{})
            alg.compute_returns(obs)
        losses = alg.update()
        assert all(np.isfinite(v) for v in losses.values())
        assert not torch.equal(before,alg.actor.cloud_encoder[1].weight)
        if not use_multi_assets(config['env']):
            inactive = torch.arange(len(env.assets),device=env.device)[None] != env.asset_index[:,None]
            inactive_pos = env.dishes.data.object_pos_w-env.origins[:,None]
            assert (inactive_pos[:,:,2][inactive] < env.config['table_z']-.2).all()
            assert (inactive_pos[:,:,0][inactive] < -.5).all(), 'inactive actors entered workspace'
        if env.num_envs > 1:
            other_state = env.object_state()[1:].clone()
            other_joints = env.arm.data.joint_pos[1:].clone()
            env.reset(env.env_ids[:1],ordinary=True)
            torch.testing.assert_close(env.object_state()[1:],other_state,rtol=0,atol=0)
            torch.testing.assert_close(env.arm.data.joint_pos[1:],other_joints,rtol=0,atol=0)
        print('ALPHANIST_SMOKE '+json.dumps(dict(num_envs=env.num_envs,points=env.num_points,
            optimizer_updates=count[0],loss=losses,cloud_encoder_changed=True,
            partial_reset_checked=env.num_envs>1,inactive_actors_parked=True,
            torch_peak_gb=torch.cuda.max_memory_allocated()/1e9)),flush=True)
    else:
        from alphanist.runner import AlphaRunner
        runner = AlphaRunner(env,config,args.run_dir)
        print(f'AlphaNIST run directory: {runner.run_dir}',flush=True)
        checkpoint = runner.run(args.resume)
        if args.receipt:
            args.receipt.write_text(json.dumps(dict(checkpoint=str(checkpoint))))


if __name__ == '__main__':
    import traceback
    from alphanist.console import WorkerError
    code = 0
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.',file=sys.stderr,flush=True)
        code = 130
    except WorkerError as error:
        print(str(error),file=sys.stderr,flush=True)
        code = 1
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
