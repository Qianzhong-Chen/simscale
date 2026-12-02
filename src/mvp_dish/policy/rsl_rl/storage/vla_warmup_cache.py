"""LeRobot VLA demonstrations, streamed at 30 Hz and reused for chunk BC.

LeRobot owns metadata, Parquet schemas, episode tables and statistics. RGB is
streamed to H.264 instead of writing hundreds of thousands of temporary PNGs.
Only executed controls are saved; each RGB/state row precedes its action.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

try:
    from mvp_dish import paths
except ModuleNotFoundError:  # src/mvp_dish/policy on sys.path without src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from mvp_dish import paths

CAMERAS = ('top_camera-images-rgb', 'left_camera-images-rgb', 'right_camera-images-rgb')
DEFAULT_ROOT = str(paths.root('R2S2R_DATA') / 'vla_warmup_cache')


def checkpoint_name(config):
    explicit = config['vla'].get('checkpoint_name')
    if explicit:
        name = explicit
    else:
        path = Path(config['vla']['checkpoint_dir']).expanduser()
        name = f'{path.parent.name}_{path.name}'
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('VLA checkpoint name must be a single directory name')
    return name


def cache_output_dir(config):
    now = datetime.now().astimezone()
    cache = config['warmup'].get('cache', {})
    return (Path(cache.get('root', DEFAULT_ROOT)) / config['task'] / checkpoint_name(config)
            / now.strftime('%Y%m%d') / now.strftime('%H%M%S'))


def _write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))+'\n')
    temporary.replace(path)


class RGBVideo:
    """Single-thread CPU encoding keeps many concurrent camera streams bounded."""
    def __init__(self, path, shape, fps):
        import av
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = path.with_suffix('.partial.mp4')
        self.container = av.open(str(self.temporary), 'w', options={'movflags': '+faststart'})
        self.stream = self.container.add_stream('libx264', rate=fps)
        self.stream.width, self.stream.height = shape[1], shape[0]
        self.stream.pix_fmt = 'yuv420p'
        self.stream.codec_context.thread_count = 1
        self.stream.options = {'preset': 'ultrafast', 'crf': '18', 'tune': 'zerolatency',
                               'g': str(fps), 'bf': '0'}
        self.frames = 0

    def write(self, rgb):
        import av
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format='rgb24')
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self, publish=True):
        if self.container is None:
            return
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
            self.container = None
        if publish and self.frames:
            self.temporary.replace(self.path)


class VLAWarmupCache:
    """One local LeRobot dataset, with independent buffers for vector env slots."""
    def __init__(self, config, *, output_dir=None, server_metadata=None):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        cache = config['warmup'].get('cache', {})
        if cache.get('fps', 30) != 30 or cache.get('render_mode', 'dense') != 'dense':
            raise ValueError('VLA caches require dense rendering at the 30 Hz control rate')
        self.root = Path(output_dir) if output_dir is not None else cache_output_dir(config)
        self.root.parent.mkdir(parents=True, exist_ok=True)
        self.config, self.dataset, self.slots = config, None, {}
        self.dataset_type = LeRobotDataset
        self.metadata = dict(format='lerobot', status='collecting', task=config['task'],
            vla_checkpoint_name=checkpoint_name(config), vla_checkpoint_dir=config['vla'].get('checkpoint_dir'),
            fps=30, render_mode='dense', observation_timing='before_action', action_semantics='absolute_joint_targets',
            requested_trajectories=config['warmup']['trajectories'], collected_trajectories=0,
            server_metadata=server_metadata, episodes=[])

    def start_wave(self, env, count):
        observations = env.observations()
        if self.dataset is None:
            features = {
                'state': dict(dtype='float32', shape=(14,), names=['state']),
                'actions': dict(dtype='float32', shape=(14,), names=['actions']),
                'chunk_index': dict(dtype='int64', shape=(1,), names=None),
                'chunk_step': dict(dtype='int64', shape=(1,), names=None),
                'next.done': dict(dtype='bool', shape=(1,), names=None),
                'next.success': dict(dtype='bool', shape=(1,), names=None),
                **{key: dict(dtype='video', shape=observations[0][key].shape,
                             names=['height', 'width', 'channel']) for key in CAMERAS}}
            self.dataset = self.dataset_type.create(repo_id=f'local/{self.config["task"]}',
                root=self.root, fps=30, robot_type='yams', features=features, use_videos=True)
            import yaml
            (self.root/'meta/collection_config.yaml').write_text(yaml.safe_dump(self.config, sort_keys=False))
            _write_json(self.root/'meta/warmup_cache.json', self.metadata)
        if self.slots:
            raise RuntimeError('previous cache wave was not finalized')
        for slot in range(count):
            ep = self.dataset.meta.total_episodes+slot
            self.slots[slot] = dict(buffer=self.dataset.create_episode_buffer(ep), writers={
                key: RGBVideo(self.root/self.dataset.meta.get_video_file_path(ep, key), observations[slot][key].shape, 30)
                for key in CAMERAS}, scene=env.scenes.get(slot) if hasattr(env, 'scenes') else None,
                chunk=-1)

    def start_chunk(self):
        for slot in self.slots.values():
            slot['chunk'] += 1

    def before_control(self, env, index, active, actions):
        observations = env.observations()
        for i in np.flatnonzero(active):
            slot = self.slots[int(i)]
            buffer = slot['buffer']
            frame = buffer['size']
            values = dict(state=np.asarray(observations[i]['state'], np.float32).copy(),
                actions=np.asarray(actions[i, index], np.float32).copy(),
                chunk_index=slot['chunk'], chunk_step=index, **{'next.done': False, 'next.success': False},
                frame_index=frame, timestamp=frame/30)
            for key, value in values.items():
                buffer[key].append(value)
            for key, writer in slot['writers'].items():
                writer.write(observations[i][key])
            buffer['size'] += 1

    def after_control(self, env, index, active):
        for i in np.flatnonzero(active):
            if env.running[i]:
                continue
            slot = self.slots[int(i)]
            slot['buffer']['next.done'][-1] = True
            slot['buffer']['next.success'][-1] = (env.verdicts[i] or {}).get('status') == 'pass'

    def finish_wave(self, env):
        for i, slot in self.slots.items():
            size, ep = slot['buffer']['size'], slot['buffer']['episode_index']
            if env.running[i] or not size or not slot['buffer']['next.done'][-1]:
                raise RuntimeError('only complete, nonempty trajectories can be published')
            for writer in slot['writers'].values():
                if writer.frames != size:
                    raise RuntimeError('RGB and action lengths differ')
                writer.close()
            self.dataset.save_episode(task='place the mixed dishes into the plastic bin',
                                      encode_videos=False, episode_data=slot['buffer'])
            self.metadata['episodes'].append(dict(episode_index=ep, length=size,
                success=(env.verdicts[i] or {}).get('status') == 'pass', scene=slot['scene']))
        self.slots.clear()
        self.metadata['collected_trajectories'] = self.dataset.meta.total_episodes
        _write_json(self.root/'meta/warmup_cache.json', self.metadata)

    def finish(self):
        if self.slots or self.dataset is None:
            raise RuntimeError('unfinished/empty cache')
        self.dataset.consolidate(run_compute_stats=True, lowdim_only_stats=True)
        self.metadata['status'] = 'complete'
        self.metadata['total_frames'] = self.dataset.meta.total_frames
        _write_json(self.root/'meta/warmup_cache.json', self.metadata)
        return self.root

    def abort(self):
        for slot in self.slots.values():
            for writer in slot['writers'].values():
                writer.close(publish=False)
        if self.root.exists():
            self.metadata['status'] = 'interrupted'
            _write_json(self.root/'meta/warmup_cache.json', self.metadata)


def collect_vla_cache(env, reference, config, output_dir=None, on_progress=print):
    """Collect complete trajectories without constructing any RL model/optimizer."""
    import torch
    from rsl_rl.utils.dish_utils import ActionTransform
    transform = ActionTransform(config['actions'], 'cpu')
    recorder = VLAWarmupCache(config, output_dir=output_dir, server_metadata=reference.metadata)
    total, launched, started = config['warmup']['trajectories'], 0, time.perf_counter()
    try:
        while launched < total:
            count = min(env.num_envs, total-launched)
            env.reset(count)
            recorder.start_wave(env, count)
            while env.running.any():
                ids = np.flatnonzero(env.running)
                obs = env.observations()
                targets = transform.normalize(torch.from_numpy(reference.actions([obs[i] for i in ids])))
                actions = np.zeros((env.num_envs, 50, 14), np.float32)
                actions[ids] = transform.denormalize(targets).numpy()
                recorder.start_chunk()
                env.step_chunk(actions, render_mode='dense',
                    before_step_callback=lambda e, j, active: recorder.before_control(e, j, active, actions),
                    frame_callback=recorder.after_control)
                on_progress(json.dumps(dict(cache=str(recorder.root), trajectories=launched,
                    active=int(env.running.sum()), max_sim_seconds=float(env.steps.max()/30),
                    policy_batch_plan=reference.last_policy_timing, wall_seconds=round(time.perf_counter()-started, 1))))
            recorder.finish_wave(env)
            launched += count
            on_progress(json.dumps(dict(cache=str(recorder.root), trajectories=launched, requested=total)))
        return recorder.finish()
    except BaseException:
        recorder.abort()
        raise


def open_local_lerobot(root):
    """Use vendored LeRobot locally, bypassing its unconditional Hub snapshot call.

    Its v2.0 constructor downloads metadata even when root already exists and
    local_files_only=True. Populate the same attributes from its public local
    readers; all table loading, indexing and video decoding remain LeRobot's.
    Accept v2.1 metadata (same episode layout) used by the user's datasets.
    """
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.common.datasets.utils import (load_info, load_stats, load_tasks, load_episodes,
        get_episode_data_index, check_timestamps_sync)
    root = Path(root).expanduser().resolve()
    info = load_info(root)
    if info['codebase_version'] not in ('v2.0', 'v2.1'):
        raise ValueError(f'unsupported LeRobot version: {info["codebase_version"]}')
    marker = root/'meta/warmup_cache.json'
    if marker.exists() and json.loads(marker.read_text())['status'] != 'complete':
        raise ValueError('VLA warmup cache is incomplete')
    meta = LeRobotDatasetMetadata.__new__(LeRobotDatasetMetadata)
    meta.repo_id, meta.root, meta.local_files_only = f'local/{root.name}', root, True
    meta.info, meta.stats = info, load_stats(root)
    meta.tasks, meta.episodes = load_tasks(root), load_episodes(root)
    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.meta, dataset.repo_id, dataset.root = meta, meta.repo_id, root
    dataset.episodes = dataset.image_transforms = dataset.delta_timestamps = dataset.delta_indices = None
    dataset.image_writer = dataset.episode_buffer = None
    dataset.local_files_only, dataset.tolerance_s, dataset.video_backend = True, 1e-4, 'pyav'
    dataset.hf_dataset = dataset.load_hf_dataset()
    dataset.episode_data_index = get_episode_data_index(meta.episodes, None)
    check_timestamps_sync(dataset.hf_dataset, dataset.episode_data_index, dataset.fps, dataset.tolerance_s)
    return dataset


def load_bc_cache(runner, root):
    """Encode cached chunk-boundary observations; never cross an episode end."""
    import torch
    from rsl_rl.storage.chunk_replay import ChunkReplay
    dataset = open_local_lerobot(root)
    cfg = runner.config['warmup']
    cache_cfg = cfg.get('cache', {})
    if dataset.fps != 30:
        raise ValueError('BC data must use the 30 Hz dish control rate')
    total = cfg['trajectories']
    if dataset.num_episodes < total:
        raise ValueError(f'BC requests {total} trajectories; cache only contains {dataset.num_episodes}')
    state_key = next((key for key in ('state', 'observation.state') if key in dataset.features), None)
    action_key = next((key for key in ('actions', 'action') if key in dataset.features), None)
    if state_key is None or action_key is None or any(key not in dataset.features for key in CAMERAS):
        raise ValueError('cache requires 14-D state/actions and top/left/right RGB views')
    if 'chunk_step' in dataset.features:
        selected_end = int(dataset.episode_data_index['to'][total-1])
        chunk_count = int((np.asarray(dataset.hf_dataset.select(range(selected_end))['chunk_step']) == 0).sum())
    else:
        chunk_count = sum((row['length']+runner.model.chunk_size-1)//runner.model.chunk_size
                          for row in dataset.meta.episodes[:total])
    capacity = min(cfg['capacity'], max(1, chunk_count))
    training, validation = ChunkReplay(capacity), ChunkReplay(capacity)
    held_count = min(total-1, max(1, round(total*cfg['validation_fraction']))) if total > 1 and cfg['validation_fraction'] else 0
    held = set(np.random.default_rng(runner.config['env']['seed']).choice(total, held_count, replace=False).tolist())
    batch_size, pending = cache_cfg.get('encode_batch_size', 8), []

    def flush():
        if not pending:
            return
        states = runner.encode([row[0] for row in pending])
        targets = runner.transform.normalize(torch.from_numpy(np.stack([row[1] for row in pending])).to(runner.device))
        valid = torch.from_numpy(np.stack([row[2] for row in pending])).to(runner.device)
        for is_held, buffer in ((False, training), (True, validation)):
            keep = torch.tensor([row[3] == is_held for row in pending], device=runner.device)
            buffer.add(state=states[keep], actions=targets[keep], valid=valid[keep])
        pending.clear()

    for ep in range(total):
        start, end = (int(dataset.episode_data_index[key][ep]) for key in ('from', 'to'))
        table = dataset.hf_dataset.select(range(start, end))
        # For external datasets, trim at first terminal even if rows follow it.
        if 'next.done' in dataset.features:
            terminal = np.flatnonzero(np.asarray(table['next.done'], dtype=bool))
            if len(terminal):
                end = start+int(terminal[0])+1
                table = dataset.hf_dataset.select(range(start, end))
        actions = np.asarray(table[action_key], dtype=np.float32)
        starts = np.flatnonzero(np.asarray(table['chunk_step']) == 0) if 'chunk_step' in dataset.features else np.arange(0, end-start, runner.model.chunk_size)
        for position, offset in enumerate(starts):
            stop = min(int(starts[position+1]) if position+1 < len(starts) else end-start,
                       int(offset)+runner.model.chunk_size)
            count = stop-int(offset)
            if count <= 0:
                continue
            item = dataset[start+int(offset)]
            obs = {'state': np.asarray(item[state_key], np.float32)}
            for key in CAMERAS:
                obs[key] = (item[key].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8)
            target = np.zeros((runner.model.chunk_size, 14), np.float32)
            target[:count] = actions[offset:stop]
            valid = np.arange(runner.model.chunk_size) < count
            pending.append((obs, target, valid, ep in held))
            if len(pending) >= batch_size:
                flush()
        runner.completed_trajectories = ep+1
    flush()
    runner.log(dict(cache=str(dataset.root), trajectories=total, train_chunks=len(training),
                    validation_chunks=len(validation)), 'bc_cache_load')
    return training, validation
