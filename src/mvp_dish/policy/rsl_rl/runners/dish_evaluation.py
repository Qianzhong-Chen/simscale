"""Actor-only evaluation: reset -> RL actions -> verifier, with optional video."""
from __future__ import annotations
import json
import copy
from pathlib import Path
import numpy as np
import torch
from rsl_rl.utils.dish_utils import ActionTransform, encode_observations
from rsl_rl.utils.video import make_browser_video


def evaluate(env, actor, config, output_dir, *, source='manual', record_video=True):
    config = copy.deepcopy(config)
    config['evaluation']['record_video'] = record_video
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'eval_config.json').write_text(json.dumps(config, indent=2) + '\n')
    (output / 'evaluation_info.json').write_text(json.dumps({'source': source}, indent=2) + '\n')
    actor.eval()
    torch.manual_seed(config['evaluation']['seed'])
    device = next(actor.actor.parameters()).device
    transform = ActionTransform(config['actions'], device)
    count, reports = config['evaluation']['trajectories'], []
    old_seed = env.config['seed']
    env.config['seed'] = config['evaluation']['seed']
    try:
        while len(reports) < count:
            slots = min(env.num_envs, count-len(reports))
            env.reset(slots)
            folders, writers, videos = [], [], []
            try:
                for i in range(slots):
                    folder = output / f'episode_{len(reports)+i:04d}'
                    folder.mkdir()
                    folders.append(folder)
                    (folder / 'scene.json').write_text(json.dumps(env.scenes[i], indent=2) + '\n')
                    if config['evaluation']['record_video']:
                        import cv2
                        # Publish video.mp4 only after closing, converting and verifying.
                        recording = folder / '.video.recording.mp4'
                        writer = cv2.VideoWriter(str(recording), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 720))
                        if not writer.isOpened():
                            raise RuntimeError(f'cannot open video in {folder}')
                        writers.append(writer)
                        videos.append((recording, folder / 'video.mp4'))
                def frame_callback(current_env, index, active):
                    if not writers or index % 3:
                        return
                    import cv2
                    observations = current_env.observations()
                    for i in range(slots):
                        if not active[i]:
                            continue
                        obs = observations[i]
                        canvas = np.zeros((720, 640, 3), np.uint8)
                        canvas[:240, :320] = cv2.resize(obs['left_camera-images-rgb'], (320, 240))
                        canvas[:240, 320:] = cv2.resize(obs['right_camera-images-rgb'], (320, 240))
                        canvas[240:] = obs['top_camera-images-rgb']
                        writers[i].write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
                while env.running.any():
                    ids = np.flatnonzero(env.running)
                    observations = env.observations()
                    with torch.no_grad():
                        state = encode_observations(actor, [observations[i] for i in ids], device)
                        selected = transform.denormalize(actor.policy_chunk(state)).cpu().numpy()
                    actions = np.zeros((env.num_envs, actor.chunk_size, 14), np.float32)
                    actions[ids] = selected
                    env.step_chunk(actions, frame_callback if writers else None)
                for i in range(slots):
                    report = dict(episode=len(reports), policy_steps=int(env.steps[i]),
                        elapsed_sim_seconds=float(env.steps[i]/30), verifier=env.verdicts[i],
                        success=env.verdicts[i] is not None and env.verdicts[i]['status'] == 'pass')
                    (folders[i] / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
                    reports.append(report)
            finally:
                for writer in writers:
                    writer.release()
            for recording, video in videos:
                make_browser_video(recording, video)
                recording.unlink()
    finally:
        env.config['seed'] = old_seed
    metrics = {'eval/trajectories': len(reports),
               'eval/success_rate': sum(row['success'] for row in reports) / len(reports),
               'eval/mean_control_steps': float(np.mean([row['policy_steps'] for row in reports]))}
    (output / 'summary.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics
