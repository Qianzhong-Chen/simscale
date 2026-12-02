from pathlib import Path
import json
import sys
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.algorithms.dish_ppo import DishPPO
from rsl_rl.models.visual_motor_ppo import VisualMotorPPOModel, VisualMotorPPOActor
from rsl_rl.runners.dish_ppo_runner import DishPPORunner
from rsl_rl.storage.rollout_storage import RolloutStorage
from rsl_rl.utils.dish_utils import load_config, validate_config
from test_dish_training import FakeEnv, FakeReference
from test_visual_motor_model import TinyVision


def ppo_config():
    config = load_config(Path(__file__).resolve().parents[1]/'config/debug.yaml')
    config['env']['device'] = 'cpu'
    config['warmup']['cache']['save'] = False
    config['model'].update(privileged_dim=7, actor_hidden_dims=[16]*3, critic_hidden_dims=[16]*3)
    config['algorithm']['ppo'].update(num_learning_epochs=2, num_mini_batches=2, schedule='fixed')
    config['training']['total_updates'] = 7
    config['checkpoint']['every_updates'] = 3
    config['evaluation']['at_end'] = False
    return config


def ppo_model(config=None):
    config = config or ppo_config()
    return VisualMotorPPOModel(**config['model'], vision_model=TinyVision())


def test_ppo_bc_then_exact_optimizer_budget_and_resume(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setitem(sys.modules, 'wandb', None)
    config = ppo_config()
    validate_config(config)
    model, env = ppo_model(config), FakeEnv()
    runner = DishPPORunner(env, FakeReference(), model, config, tmp_path/'ppo')
    original_critics = {name: value.clone() for name, value in model.critic.state_dict().items()}
    runner.warmup()
    assert runner.completed_trajectories == 16 and runner.bc_updates == 100
    assert runner.train_step == 0 and runner.algorithm.storage.step == 0
    for name, value in model.critic.state_dict().items():
        torch.testing.assert_close(value, original_critics[name])
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    final = runner.online()
    assert isinstance(runner.algorithm, PPO) and runner.train_step == 7
    assert runner.algorithm.storage.step == 0 and not runner.algorithm.storage.active.any()
    assert all(parameter.grad is not None for parameter in model.critic.parameters())
    assert not hasattr(model, 'flow_actor') and not hasattr(runner, 'replay')
    checkpoint = torch.load(final, weights_only=False)
    assert checkpoint['algorithm_name'] == 'ppo' and checkpoint['algorithm']['updates'] == 7
    assert not any(key.startswith('encoder.') for key in checkpoint['model'])
    assert not any(key in checkpoint for key in ('replay', 'rollout'))
    for step in (3, 6):
        saved = torch.load(tmp_path/f'ppo/step_{step:010d}.pt', weights_only=False)
        assert saved['train_step'] == saved['algorithm']['updates'] == step
    rows = [json.loads(row) for row in (tmp_path/'ppo/metrics.jsonl').read_text().splitlines()]
    updates = [row for row in rows if row['phase'] == 'rl']
    assert [row['train_step'] for row in updates] == list(range(1, 8))
    assert abs(updates[0]['policy/approx_kl']) < 1e-6
    assert all('loss/value_4' in row for row in updates)
    exported = torch.load(runner.export_actor(), weights_only=False)
    assert exported['algorithm_name'] == 'ppo'
    assert all(key.startswith('actor.') for key in exported['actor'])
    runner.logger.close()
    resumed = DishPPORunner(FakeEnv(), FakeReference(), ppo_model(config), config, tmp_path/'resumed')
    resumed.resume(tmp_path/'ppo/step_0000000003.pt')
    resumed.online()
    assert resumed.train_step == 7 and resumed.bc_updates == 100
    assert resumed.algorithm.storage.step == 0
    resumed.logger.close()


def test_rollout_masks_old_likelihoods_and_on_policy_version(tmp_path):
    torch.set_num_threads(2)
    config = ppo_config()
    runner = DishPPORunner(FakeEnv(), FakeReference(), ppo_model(config), config, tmp_path/'masked')
    runner.collect_rollout()
    storage = runner.algorithm.storage
    assert storage.active.sum() == 9  # only 4+3+2 active chunks, not 4*3
    assert storage.durations[0, 0, 0] == 3
    assert storage.durations[1, 1, 0] == 20
    assert storage.durations[2, 2, 0] == 3
    for batch in storage.mini_batch_generator(2, 1):
        runner.model.actor(batch.observations, stochastic_output=True)
        probability = runner.model.actor.get_output_log_prob(batch.actions)
        torch.testing.assert_close(probability, batch.old_actions_log_prob.squeeze(-1))
        assert batch.observations['action_mask'].any(-1).all()
        changed = batch.actions.clone()
        changed[~batch.observations['action_mask'].bool()] += 100
        torch.testing.assert_close(runner.model.actor.get_output_log_prob(changed), probability)
    runner.algorithm.updates += 1
    with pytest.raises(RuntimeError, match='mixed policy versions'):
        runner.algorithm.act(runner._observe())
    runner.logger.close()


def test_chunk_gae_uses_minimum_of_five_duration_and_terminal_mask():
    config = ppo_config()
    config['algorithm']['ppo'].update(gamma=.5, lam=1.)
    model = ppo_model(config)
    algo = DishPPO(model, config['algorithm'], 1, 2, 'cpu')
    obs = TensorDict({'policy': torch.zeros(1, model.state_dim), 'privileged': torch.zeros(1, 7),
                     'action_mask': torch.ones(1, 700)}, [1])
    for reward, done, duration, minimum in ((1., False, 2, 2.), (3., True, 1, 4.)):
        transition = RolloutStorage.Transition()
        transition.observations = obs.clone()
        transition.actions = torch.zeros(1, 700)
        transition.rewards = torch.tensor([reward])
        transition.dones = torch.tensor([done])
        transition.values = torch.arange(minimum, minimum+5)[None]
        transition.actions_log_prob = torch.zeros(1)
        transition.distribution_params = (torch.zeros(1, 700), torch.ones(1, 700))
        valid = torch.arange(50)[None] < duration
        algo.storage.add_chunk(transition, valid)
    algo.compute_returns(obs)
    # R0 = 1 + .5**2 * 3; terminal R1=3; every head learns the same return.
    torch.testing.assert_close(algo.storage.returns[0, 0], torch.full((5,), 1.75))
    torch.testing.assert_close(algo.storage.returns[1, 0], torch.full((5,), 3.))
    assert torch.isfinite(algo.storage.advantages).all()


def test_gaussian_latent_is_not_clipped_and_eval_needs_no_critics():
    config = ppo_config()
    model = ppo_model(config)
    with torch.no_grad():
        for parameter in model.actor.mlp.parameters():
            parameter.zero_()
        list(model.actor.mlp.parameters())[-1].fill_(2.)
    obs = TensorDict({'policy': torch.zeros(2, model.state_dim),
                     'action_mask': torch.ones(2, 700)}, [2])
    raw = model.actor(obs, stochastic_output=True)
    assert raw.min() > 1
    bounded = raw.tanh()
    assert bounded.max() < 1
    torch.testing.assert_close(torch.atanh(bounded), raw, atol=1e-5, rtol=1e-5)
    actor_config = {key: value for key, value in config['model'].items()
                    if key not in ('num_critics', 'critic_hidden_dims', 'privileged_dim')}
    actor = VisualMotorPPOActor(**actor_config, vision_model=TinyVision())
    actor.load_state_dict(model.actor_state_dict(), strict=False)
    assert not hasattr(actor, 'critic')
    assert actor.policy_chunk(torch.zeros(2, actor.state_dim)).shape == (2, 50, 14)


def test_kl_guard_discards_overly_changed_rollout_before_ratio_overflow(tmp_path):
    config = ppo_config()
    runner = DishPPORunner(FakeEnv(), FakeReference(), ppo_model(config), config, tmp_path/'kl_guard')
    runner.collect_rollout()
    with torch.no_grad():
        list(runner.model.actor.mlp.parameters())[-1].add_(100.)
    runner.algorithm.update(max_updates=7)
    assert runner.train_step == 0
    assert runner.algorithm.kl_stops == 1
    assert runner.algorithm.storage.step == 0 and not runner.algorithm.storage.active.any()
    # The next rollout starts with the current policy and consistent probabilities.
    runner.collect_rollout()
    for batch in runner.algorithm.storage.mini_batch_generator(1, 1):
        runner.model.actor(batch.observations, stochastic_output=True)
        torch.testing.assert_close(runner.model.actor.get_output_log_prob(batch.actions),
                                   batch.old_actions_log_prob.squeeze(-1))
    runner.logger.close()


def test_nonterminal_rollout_cutoff_bootstraps_minimum_value():
    config = ppo_config()
    config['algorithm']['ppo'].update(gamma=.5, lam=1.)
    model = ppo_model(config)
    with torch.no_grad():
        for index, head in enumerate(model.critic.heads):
            for parameter in head.parameters():
                parameter.zero_()
            list(head.parameters())[-1].fill_(10+index)
    algo = DishPPO(model, config['algorithm'], 1, 1, 'cpu')
    obs = TensorDict({'policy': torch.zeros(1, model.state_dim), 'privileged': torch.zeros(1, 7),
                     'action_mask': torch.ones(1, 700)}, [1])
    transition = RolloutStorage.Transition()
    transition.observations, transition.actions = obs, torch.zeros(1, 700)
    transition.rewards, transition.dones = torch.tensor([1.]), torch.tensor([False])
    transition.values = torch.arange(5.)[None]
    transition.actions_log_prob = torch.zeros(1)
    transition.distribution_params = (torch.zeros(1, 700), torch.ones(1, 700))
    algo.storage.add_chunk(transition, torch.arange(50)[None] < 2)
    algo.compute_returns(obs)
    # A collection cutoff is not a task termination: 1 + .5**2 * min(10..14).
    torch.testing.assert_close(algo.storage.returns[0, 0], torch.full((5,), 3.5))
    assert torch.isfinite(algo.storage.advantages).all()
