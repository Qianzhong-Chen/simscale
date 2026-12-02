"""Launch isolated periodic, final and manual checkpoint evaluations."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import time
import yaml
from .console import WorkerError, run_worker
from .evaluation_plan import evaluation_output_directory


def evaluate_checkpoint(config,checkpoint,options=None):
    """Save the complete manual/final evaluation alongside its worker log."""
    import torch
    checkpoint = Path(checkpoint).resolve()
    saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
    destination = evaluation_output_directory(saved['config'],config['evaluation'],checkpoint)
    destination.mkdir(parents=True,exist_ok=False)
    request = copy.deepcopy(config)
    request['evaluation']['output_dir'] = str(destination)
    config_path = destination/'config.yaml'
    config_path.write_text(yaml.safe_dump(request,sort_keys=False))
    log_path = destination/'evaluation.log'
    print(f'Evaluation folder: {destination}\nFull log: {log_path}',flush=True)
    return run_worker([sys.executable,str(Path(__file__).resolve().parents[1]/'train_alphanist.py'),
        '--config',str(config_path),'--mode','eval','--checkpoint',str(checkpoint),'--worker'],
        log_path,total=request['evaluation']['trajectories']*
        len(request['evaluation'].get('distributions',['ordinary'])),evaluation=True,options=options)


def evaluate_training_checkpoint(config,checkpoint,run_dir,updates):
    started = time.perf_counter()
    settings = config['evaluation'].get('periodic',{})
    distributions = settings.get('distributions',['balanced_bank','ordinary'])
    destination = evaluation_output_directory(config,config['evaluation'],checkpoint,updates=updates)
    destination.mkdir(parents=True,exist_ok=False)
    phases = [('metrics',settings.get('trajectories',48),settings.get('num_envs',48),False,distributions)]
    videos = settings.get('video_trajectories',1) if config['evaluation'].get('record_video',True) else 0
    if videos:
        phases.append(('videos',videos,min(videos,settings.get('video_num_envs',2)),True,
                       settings.get('video_distributions',distributions)))
    reports,video_error = {},None
    for name,trajectories,num_envs,record_video,phase_distributions in phases:
        request = copy.deepcopy(config)
        request['evaluation'].update(trajectories=trajectories,num_envs=num_envs,
            distributions=phase_distributions,record_video=record_video,
            action_mode=settings.get('action_mode','stochastic'),output_dir=str(destination/name))
        # Keep metric starts fixed for checkpoint comparisons; vary illustrative
        # starts reproducibly so every evaluation does not show the same entry.
        if record_video and settings.get('vary_video_seed',False):
            request['evaluation']['seed'] += updates
        config_path = destination/f'{name}_config.yaml'
        config_path.write_text(yaml.safe_dump(request,sort_keys=False))
        try:
            summary = run_worker([sys.executable,str(Path(__file__).resolve().parents[1]/'train_alphanist.py'),
                '--config',str(config_path),'--mode','eval','--checkpoint',str(checkpoint),'--worker'],
                destination/f'{name}.log',total=trajectories*len(phase_distributions),evaluation=True,
                options={'console':'compact','progress_bar':False})
        except WorkerError as error:
            # Videos are illustrative; their failure is reported without stopping training.
            if not record_video:
                raise
            video_error = str(error)
            print(f'Periodic video evaluation failed; continuing. {video_error}',file=sys.stderr,flush=True)
            continue
        reports[name] = json.loads((Path(summary['output'])/'results.json').read_text())
    result = dict(optimizer_updates=updates,output=str(destination),
                  metrics=reports['metrics']['metrics'],videos=reports.get('videos',{}).get('videos',[]),
                  video_output=reports.get('videos',{}).get('video_output'),
                  seconds=time.perf_counter()-started)
    if video_error:
        result['video_error'] = video_error
    return result
