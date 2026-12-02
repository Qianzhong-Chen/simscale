import json
from pathlib import Path
import numpy as np
import pytest
import torch

from rsl_rl.storage.vla_warmup_cache import (VLAWarmupCache, collect_vla_cache,
    open_local_lerobot, load_bc_cache, cache_output_dir)
from rsl_rl.utils.dish_utils import VLAReference
from test_dish_ppo import ppo_config, ppo_model
from test_dish_training import FakeEnv, FakeReference
from rsl_rl.runners.dish_ppo_runner import DishPPORunner


class CacheEnv(FakeEnv):
    def observations(self):
        rows = super().observations()
        for i, row in enumerate(rows):
            for key in list(row):
                if 'images' in key:
                    row[key] = np.full((16, 16, 3), int(self.steps[i]) % 255, np.uint8)
        return rows

    def step_chunk(self, actions, frame_callback=None, *, before_step_callback=None, render_mode=None):
        assert render_mode == 'dense'
        valid, success = np.zeros((4, 50), bool), np.zeros((4, 50), np.float32)
        thresholds = [3, 70, 103, 150]
        for j in range(50):
            active = self.running.copy()
            if not active.any():
                break
            valid[:, j] = active
            if before_step_callback:
                before_step_callback(self, j, active)
            self.x[active] += actions[active, j, 0]*.01
            self.steps[active] += 1
            for i in np.flatnonzero(active):
                if self.steps[i] == thresholds[i]:
                    self.running[i] = False
                    success[i, j] = int(i == 0)
                    self.verdicts[i] = {'status': 'pass' if i == 0 else 'fail'}
            if frame_callback:
                frame_callback(self, j, active)
        return dict(valid=valid, success=success, done=~self.running.copy())


class Reference(FakeReference):
    metadata = {'batched_vla_protocol': 1}
    last_policy_timing = None


def config():
    cfg = ppo_config()
    cfg['warmup']['trajectories'] = 5  # final wave has spare inactive slots
    cfg['warmup']['updates'] = 2
    cfg['warmup']['cache'].update(save=True, encode_batch_size=2)
    return cfg


def test_lerobot_collection_load_bc_and_terminal_alignment(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    cfg, env, ref = config(), CacheEnv(), Reference()
    root = collect_vla_cache(env, ref, cfg, tmp_path/'cache', on_progress=lambda _: None)
    ds = open_local_lerobot(root)
    assert ds.num_episodes == 5 and ds.num_frames == 329
    assert ds.fps == 30 and ds.meta.robot_type == 'yams'
    assert [row['length'] for row in ds.meta.episodes] == [3, 70, 103, 150, 3]
    info = json.loads((root/'meta/info.json').read_text())
    assert info['total_videos'] == 15
    assert info['features']['top_camera-images-rgb']['info']['video.codec'] == 'h264'
    first = ds[0]
    assert first['state'][0] == 0
    assert first['top_camera-images-rgb'].shape == (3, 16, 16)
    assert first['top_camera-images-rgb'].max() == 0
    assert ds[1]['state'][0] == pytest.approx(.001)
    assert ds[2]['next.done'] and ds[2]['next.success']
    assert ref.requests == [4, 3, 2, 1]  # active slots only; no padded trajectories
    assert not list(root.rglob('*.partial.mp4'))
    metadata = json.loads((root/'meta/warmup_cache.json').read_text())
    assert metadata['status'] == 'complete'
    assert metadata['vla_checkpoint_name'] == 'delivery_variable_dish_full_30k_10000'
    cfg['warmup']['cache']['load'] = str(root)
    # Cached BC must never call either the VLA or simulation.
    monkeypatch.setattr(ref, 'actions', lambda _: pytest.fail('cached BC queried VLA'))
    monkeypatch.setattr(env, 'reset', lambda *a: pytest.fail('cached BC reset simulation'))
    runner = DishPPORunner(env, ref, ppo_model(cfg), cfg, tmp_path/'runner')
    train, validation = runner.collect_bc()
    assert len(train)+len(validation) == 10
    assert train.capacity == validation.capacity == 10
    assert sum(int(buffer.data['valid'][:len(buffer)].sum()) for buffer in (train, validation)) == 329
    assert runner.completed_trajectories == 5
    runner.warmup()
    assert runner.bc_updates == 2 and runner.train_step == 0
    assert runner.algorithm.storage.step == 0
    runner.logger.close()


def test_live_runner_can_save_cache_without_changing_bc(tmp_path):
    cfg = config()
    cfg['warmup']['cache']['root'] = str(tmp_path/'caches')
    runner = DishPPORunner(CacheEnv(), Reference(), ppo_model(cfg), cfg, tmp_path/'run')
    train, validation = runner.collect_bc()
    marker, = (tmp_path/'caches').rglob('warmup_cache.json')
    assert json.loads(marker.read_text())['collected_trajectories'] == 5
    assert len(train)+len(validation) == 10
    assert 'delivery_variable_dish_full_30k_10000' in str(marker)
    runner.logger.close()


def test_incomplete_cache_rejected_and_dataset_count_checked(tmp_path):
    cfg = config()
    root = collect_vla_cache(CacheEnv(), Reference(), cfg, tmp_path/'cache', on_progress=lambda _: None)
    cfg['warmup']['trajectories'] = 6
    runner = DishPPORunner(CacheEnv(), Reference(), ppo_model(cfg), cfg, tmp_path/'run')
    with pytest.raises(ValueError, match='only contains 5'):
        load_bc_cache(runner, root)
    marker = root/'meta/warmup_cache.json'
    metadata = json.loads(marker.read_text())
    metadata['status'] = 'interrupted'
    marker.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='incomplete'):
        open_local_lerobot(root)
    runner.logger.close()


def test_reference_default_full_request_and_explicit_microbatch():
    class Codec:
        @staticmethod
        def unpackb(value): return value
    class Packer:
        @staticmethod
        def pack(value): return value
    class WS:
        def __init__(self): self.sent = []
        def send(self, payload): self.sent.append(payload)
        def recv(self, timeout):
            count = len(self.sent[-1]['batch'])
            return dict(actions=np.full((count, 50, 14), count, np.float32),
                        policy_timing=dict(batch_size=count, microbatches=[count], model_batch_sizes=[count], infer_ms=2))
    ref = VLAReference.__new__(VLAReference)
    ref.codec, ref.packer, ref.ws = Codec(), Packer(), WS()
    ref.timeout, ref.microbatch_size = 10, 0
    assert ref.actions([{}]*8).shape == (8, 50, 14)
    assert [len(row['batch']) for row in ref.ws.sent] == [8]
    ref.ws.sent.clear()
    ref.microbatch_size = 3
    result = ref.actions([{}]*8)
    assert [len(row['batch']) for row in ref.ws.sent] == [3, 3, 2]
    assert list(result[:, 0, 0]) == [3]*6+[2]*2
    assert ref.last_policy_timing['batch_size'] == 8
    assert ref.last_policy_timing['microbatches'] == [3, 3, 2]
    assert ref.last_policy_timing['infer_ms'] == 6


def test_external_v21_dataset_discards_post_terminal_rows(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cfg = config()
    root = collect_vla_cache(CacheEnv(), Reference(), cfg, tmp_path/'cache', on_progress=lambda _: None)
    # An external v2.1 dataset may have no chunk metadata, and may contain
    # extra rows after done. Exercise both cases with genuine LeRobot files.
    info_path = root/'meta/info.json'
    info = json.loads(info_path.read_text())
    info['codebase_version'] = 'v2.1'
    for key in ('chunk_index', 'chunk_step'):
        del info['features'][key]
    info_path.write_text(json.dumps(info))
    for path in sorted(root.glob('data/*/*.parquet')):
        table = pq.read_table(path).drop(['chunk_index', 'chunk_step'])
        if path.name == 'episode_000000.parquet':
            table = table.set_column(table.schema.get_field_index('next.done'), 'next.done',
                                     pa.array([False, True, True]))
        pq.write_table(table, path)
    cfg['warmup']['trajectories'] = 2
    runner = DishPPORunner(CacheEnv(), Reference(), ppo_model(cfg), cfg, tmp_path/'run')
    train, validation = load_bc_cache(runner, root)
    assert len(train)+len(validation) == 3
    assert sum(int(buffer.data['valid'][:len(buffer)].sum()) for buffer in (train, validation)) == 72
    runner.logger.close()


def test_eval_vla_microbatch_is_opt_in():
    import eval_vla
    assert eval_vla.parse_args(['--num-envs', '8']).microbatch_size == 0
    assert eval_vla.parse_args(['--num-envs', '8', '--microbatch-size', '4']).microbatch_size == 4
    with pytest.raises(SystemExit):
        eval_vla.parse_args(['--microbatch-size', '-1'])


def test_collection_reset_retry_resamples_seed_and_is_bounded():
    from rsl_rl.env.dish_env import DishChunkEnv, ResetSettlingError
    env = DishChunkEnv.__new__(DishChunkEnv)
    env.config, env.wave = {'reset_max_attempts': 3}, 1
    seeds = []
    def reset_once(count):
        seeds.append(env.wave)
        if len(seeds) < 3:
            raise ResetSettlingError('unstable')
        return count
    env._reset_once = reset_once
    assert env.reset(4) == 4 and seeds == [1, 2, 3]
    env._reset_once = lambda count: (_ for _ in ()).throw(ResetSettlingError('unstable'))
    with pytest.raises(ResetSettlingError):
        env.reset(4)
    env._reset_once = lambda count: (_ for _ in ()).throw(RuntimeError('unrelated'))
    with pytest.raises(RuntimeError, match='unrelated'):
        env.reset(4)
