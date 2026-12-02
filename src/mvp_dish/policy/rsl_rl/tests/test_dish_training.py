from pathlib import Path
import json
import sys
import numpy as np
import pytest
import torch
from rsl_rl.algorithms.q_chunking import chunk_return, masked_mse, tracking_weight
from rsl_rl.runners.dish_runner import DishRunner
from rsl_rl.storage.chunk_replay import ChunkReplay
from rsl_rl.utils.dish_utils import load_config, validate_config
from test_visual_motor_model import make_model


class FakeEnv:
    """Different terminal times exercise masks and causally integrate commanded actions."""
    num_envs, privileged_dim, episode_steps = 4, 7, 150
    def __init__(self):
        self.config = {'seed': 42}
        self.reset()

    def reset(self, count=None):
        self.running = np.arange(4) < (4 if count is None else count)
        self.steps = np.zeros(4, np.int64)
        self.x = np.zeros(4, np.float32)
        self.verdicts = [None]*4

    def observations(self):
        rows = []
        for i in range(4):
            state = np.zeros(14, np.float32)
            state[0] = self.x[i]
            row = {'state': state}
            for name in ('top', 'left', 'right'):
                row[f'{name}_camera-images-rgb'] = np.zeros((8, 8, 3), np.uint8)
            rows.append(row)
        return rows

    def privileged_state(self):
        state = np.zeros((4, 7), np.float32)
        state[:, 0] = self.x
        return state

    def step_chunk(self, actions, frame_callback=None):
        valid, success = np.zeros((4, 50), bool), np.zeros((4, 50), np.float32)
        thresholds = [3, 70, 103, 150]
        for j in range(50):
            active = self.running.copy()
            valid[:, j] = active
            self.x[active] += actions[active, j, 0] * .01
            self.steps[active] += 1
            for i in np.flatnonzero(active):
                if self.steps[i] == thresholds[i]:
                    self.running[i] = False
                    passed = i == 0
                    success[i, j] = int(passed)
                    self.verdicts[i] = {'status': 'pass' if passed else 'fail'}
        return dict(valid=valid, success=success, done=~self.running.copy())


class FakeReference:
    def __init__(self):
        self.closed = False
        self.requests = []
    def actions(self, observations):
        self.requests.append(len(observations))
        return np.full((len(observations), 50, 14), .1, np.float32)
    def close(self):
        self.closed = True


def debug_config():
    config = load_config(Path(__file__).resolve().parents[1] / 'config/qcfql_debug.yaml')
    config['env']['device'] = 'cpu'
    config['evaluation']['at_end'] = False
    config['model'].update(actor_hidden_dims=[16]*3, critic_hidden_dims=[16]*3, privileged_dim=7, flow_steps=2)
    return config


def test_masked_rewards_and_annealing():
    valid = torch.tensor([[1., 1., 0.]])
    tracking = torch.tensor([[-1., -2., -999.]])
    success = torch.tensor([[0., 1., 999.]])
    result = chunk_return(tracking, success, valid, .9, .5, 3)
    assert result.item() == pytest.approx(-.3 + .5 * .4)
    loss = masked_mse(torch.tensor([[[1.], [2.], [999.]]]), torch.zeros(1, 3, 1), valid)
    assert loss.item() == pytest.approx(2.5)
    cfg = {'initial_weight': .9, 'final_weight': 0., 'anneal_updates': 1000}
    assert tracking_weight(0, cfg) == .9
    assert tracking_weight(500, cfg) == pytest.approx(.45)
    assert tracking_weight(2000, cfg) == 0


def test_replay_wrap_and_schema():
    replay = ChunkReplay(3)
    replay.add(x=torch.arange(5)[:, None])
    assert len(replay) == 3
    assert sorted(replay.data['x'].flatten().tolist()) == [2, 3, 4]
    with pytest.raises(ValueError):
        replay.add(y=torch.zeros(1, 1))


def test_bc_then_online_early_done_and_resume(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    # Any attempted W&B import will fail, proving disabled mode needs no login.
    monkeypatch.setitem(sys.modules, 'wandb', None)
    config = debug_config()
    validate_config(config)
    env, reference, model = FakeEnv(), FakeReference(), make_model()
    runner = DishRunner(env, reference, model, config, tmp_path/'run')
    train, validation = runner.collect_bc()
    assert runner.completed_trajectories == 16
    # Each wave: slot lengths 3/70/103/150 => 1+2+3+3=9 usable chunks.
    assert len(train) + len(validation) == 36
    assert reference.requests == [4, 3, 2] * 4  # only active slots reach the VLA
    assert len(runner.replay) == 0
    # Complete the exact requested 100 BC updates without collecting again.
    runner.collect_bc = lambda: (train, validation)
    runner.warmup()
    assert runner.bc_updates == 100 and len(runner.replay) == 0
    final = runner.online()
    assert runner.train_step == config['training']['total_updates'] == 1000
    assert runner.env_steps > 1000  # environment controls are an independent counter
    data = runner.replay.data
    size = len(runner.replay)
    valid = data['valid'][:size]
    assert valid.any(-1).all()
    durations = valid.sum(-1)
    assert (durations == 3).any() and (durations == 20).any()
    # Verify that each saved next state was caused by its saved RL command.
    action = data['actions'][:size, :, 0] * config['actions']['scale'][0]
    expected = (action * valid).sum(-1) * .01
    actual = data['next_state'][:size, -14] - data['state'][:size, -14]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    success = data['success'][:size]
    assert (success.sum(-1) <= 1).all() and success.sum() > 0
    assert not success[~valid].any()
    checkpoint = torch.load(final, weights_only=False)
    assert not any(key.startswith('encoder.') for key in checkpoint['model'])
    assert 'replay' not in checkpoint
    exported = torch.load(runner.export_actor(), weights_only=False)
    assert set(exported) == {'config', 'actor', 'env_steps', 'bc_updates', 'train_step', 'step_unit'}
    assert not any(key.startswith(('critics.', 'encoder.')) for key in exported['actor'])
    assert sorted(path.name for path in (tmp_path/'run').glob('step_*.pt')) == [
        'step_0000000500.pt', 'step_0000001000.pt']
    runner.logger.close()
    clone = DishRunner(FakeEnv(), FakeReference(), make_model(), config, tmp_path/'resume')
    clone.resume(final)
    assert clone.env_steps == runner.env_steps
    assert clone.train_step == runner.train_step
    assert clone.bc_updates == 100 and clone.phase == 'rl'
    assert len(clone.replay) == 0
    for a, b in zip(clone.model.actor.parameters(), model.actor.parameters()):
        torch.testing.assert_close(a, b)
    clone.logger.close()


def test_update_budget_checkpoint_and_annealing_within_a_collection(tmp_path):
    config = debug_config()
    config['training']['total_updates'] = 7
    config['checkpoint']['every_updates'] = 3
    config['reward']['anneal_updates'] = 6
    runner = DishRunner(FakeEnv(), FakeReference(), make_model(), config, tmp_path/'short')
    runner.phase = 'rl'
    final = runner.online()
    assert runner.train_step == 7
    # All seven optimizer updates happened after the same 153-control collection.
    assert runner.env_steps == 153
    rows = [json.loads(line) for line in (tmp_path/'short/metrics.jsonl').read_text().splitlines()]
    updates = [row for row in rows if row['phase'] == 'rl']
    assert [row['train_step'] for row in updates] == list(range(1, 8))
    assert {row['env_steps'] for row in updates} == {153}
    assert [row['tracking_weight'] for row in updates] == pytest.approx([.75, .6, .45, .3, .15, 0, 0])
    for step in (3, 6):
        checkpoint = torch.load(tmp_path/f'short/step_{step:010d}.pt', weights_only=False)
        assert checkpoint['train_step'] == checkpoint['algorithm']['updates'] == step
        assert checkpoint['step_unit'] == 'policy_update'
    runner.logger.close()
    clone = DishRunner(FakeEnv(), FakeReference(), make_model(), config, tmp_path/'short_resume')
    clone.resume(tmp_path/'short/step_0000000003.pt')
    clone.online()
    assert clone.train_step == 7  # exactly four additional updates
    clone.logger.close()


def test_evaluation_layout_is_shared(tmp_path):
    from rsl_rl.utils.dish_utils import evaluation_output_dir
    automatic = evaluation_output_dir(tmp_path, 'automatic')
    manual = evaluation_output_dir(tmp_path, 'manual')
    for output in (automatic, manual):
        assert output.parent.parent == tmp_path/'evaluations'
        assert len(output.parent.name) == 8 and output.parent.name.isdigit()
        assert len(output.name) == 6 and output.name.isdigit()


def test_run_date_time_layout_and_training_step_logs(tmp_path, monkeypatch):
    from datetime import datetime
    from rsl_rl.utils import dish_utils
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 18, 20, 51, 3, 89846)
    monkeypatch.setattr(dish_utils, 'datetime', FixedDateTime)
    config = debug_config()
    config['checkpoint']['root'] = str(tmp_path)
    logger = dish_utils.RunLogger(config)
    assert logger.run_dir == tmp_path/config['task']/config['model_name']/'20261018/205103'
    logger.write({'loss/actor': 1.}, step=7, env_steps=153)
    logger.close()
    row = json.loads((logger.run_dir/'metrics.jsonl').read_text())
    assert row['train_step'] == 7 and row['env_steps'] == 153
    config['training']['total_env_steps'] = 1000
    with pytest.raises(ValueError, match='use training.total_updates'):
        validate_config(config)


def test_minimum_of_five_and_terminal_bootstrap(tmp_path):
    config = debug_config()
    from rsl_rl.algorithms.q_chunking import QChunking
    model = make_model()
    algorithm = QChunking(model, config['algorithm'])
    for index, critic in enumerate(algorithm.target_critics):
        for parameter in critic.parameters():
            parameter.data.zero_()
        list(critic.parameters())[-1].data.fill_(index + 2.)
    batch = dict(state=torch.zeros(2, 38), next_state=torch.zeros(2, 38),
        privileged=torch.zeros(2, 7), next_privileged=torch.zeros(2, 7),
        actions=torch.zeros(2, 50, 14), valid=torch.ones(2, 50),
        tracking=torch.zeros(2, 50), success=torch.zeros(2, 50),
        done=torch.tensor([False, True]))
    metrics = algorithm.update(batch, 0.)
    assert metrics['q/target'] == pytest.approx(config['algorithm']['gamma']**50, rel=1e-5)
