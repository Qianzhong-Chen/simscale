"""Cosine LR follows actual PPO steps, curriculum evidence and checkpoint resume."""
import copy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pytest
import torch
from alphanist.learning_rate import CurriculumCosineLR, make_learning_rate_schedule
from alphanist.runner import AlphaRunner
from test_core import TinyEnv, tiny_config


def cosine_config():
    cfg = tiny_config()
    cfg['algorithm'].update(learning_rate=1e-4,schedule='fixed')
    cfg['training'].update(max_learning_rate=1e-4,learning_rate_schedule=dict(
        kind='cosine',min_learning_rate=1e-5,decay_updates=10,
        restart_on_curriculum_progress=True,restart_min_episodes=16,
        restart_min_successes=2,restart_success_rate=.05,restart_confirmations=2))
    return cfg


def evidence(family,won=2,episodes=16):
    return {f'eval/balanced/success_rate/{family}':won/episodes,
            f'eval/balanced/episodes/{family}':episodes}


def test_cosine_peak_midpoint_floor_and_hold_until_curriculum_progress():
    schedule = CurriculumCosineLR(1e-4,1e-5,10)
    assert schedule.value(0) == pytest.approx(1e-4)
    assert schedule.value(5) == pytest.approx(5.5e-5)
    assert schedule.value(10) == pytest.approx(1e-5)
    assert schedule.value(1000) == pytest.approx(1e-5)
    assert schedule.restart('transport',1000)['family'] == 'transport'
    assert schedule.value(1000) == pytest.approx(1e-4)
    assert schedule.value(1005) == pytest.approx(5.5e-5)
    assert schedule.restart('placement',1006) is None
    assert schedule.restart('transport',1007) is None
    assert schedule.restart_count == 1


def test_restart_requires_distinct_consecutive_evaluations_and_enough_successes():
    schedule = CurriculumCosineLR(1e-4,1e-5,10)
    assert schedule.observe_evaluation(evidence('transport',won=1),10) is None
    assert schedule.observe_evaluation(evidence('transport'),20) is None
    assert schedule.observe_evaluation(evidence('transport'),20) is None
    assert schedule.observe_evaluation(evidence('transport',won=0),30) is None
    assert schedule.observe_evaluation(evidence('transport'),40) is None
    restart = schedule.observe_evaluation(evidence('transport'),50)
    assert restart['family'] == 'transport' and schedule.value(50) == pytest.approx(1e-4)
    assert schedule.observe_evaluation(evidence('transport'),60) is None
    assert schedule.observe_evaluation(evidence('transport'),70) is None
    assert schedule.restart_count == 1


def test_resume_preserves_cycle_and_pending_curriculum_confirmation():
    schedule = CurriculumCosineLR(1e-4,1e-5,10)
    schedule.restart('transport',100)
    schedule.observe_evaluation(evidence('near_grasp'),105)
    restored = CurriculumCosineLR(1e-4,1e-5,10)
    restored.load_state_dict(copy.deepcopy(schedule.state_dict()))
    assert restored.value(107) == schedule.value(107)
    assert restored.observe_evaluation(evidence('near_grasp'),110)['family'] == 'near_grasp'
    assert restored.restart_count == 2
    incompatible = CurriculumCosineLR(1e-4,1e-6,10)
    with pytest.raises(ValueError,match='settings differ'):
        incompatible.load_state_dict(schedule.state_dict())


def test_real_optimizer_steps_follow_cosine_and_resume_without_accidental_restart(tmp_path):
    cfg = cosine_config()
    runner = AlphaRunner(TinyEnv(),cfg,tmp_path/'first')
    runner.learning_rate_schedule.restart('transport',0)
    rates=[]
    runner.algorithm.optimizer.register_step_post_hook(lambda optimizer,*_:rates.append(optimizer.param_groups[0]['lr']))
    checkpoint = runner.run()
    assert rates == pytest.approx([runner.learning_rate_schedule.value(i) for i in range(5)])
    cfg['training']['total_updates'] = 7
    resumed = AlphaRunner(TinyEnv(),cfg,tmp_path/'resume')
    resumed_rates=[]
    resumed.algorithm.optimizer.register_step_post_hook(lambda optimizer,*_:resumed_rates.append(optimizer.param_groups[0]['lr']))
    resumed.run(checkpoint)
    assert resumed_rates == pytest.approx([runner.learning_rate_schedule.value(i) for i in (5,6)])
    assert resumed.learning_rate_schedule.family_index == 1
    assert resumed.learning_rate_schedule.restart_count == 1


def test_restart_evidence_is_saved_after_evaluation_at_retained_checkpoint(tmp_path,monkeypatch):
    import alphanist.periodic
    cfg = cosine_config()
    cfg['training']['total_updates'] = 4
    cfg['checkpoint']['every_updates'] = 4
    cfg['evaluation']['every_updates'] = 2
    def evaluate(config,checkpoint,run_dir,updates):
        return dict(optimizer_updates=updates,metrics=evidence('transport'),
                    output=str(tmp_path/'eval'),videos=[],seconds=.1)
    monkeypatch.setattr(alphanist.periodic,'evaluate_training_checkpoint',evaluate)
    runner = AlphaRunner(TinyEnv(),cfg,tmp_path/'run')
    runner.run()
    state = torch.load(runner.run_dir/'checkpoint_000000004.pt',weights_only=False)['learning_rate_schedule']
    assert state['family_index'] == 1 and state['cycle_start_updates'] == 4
    assert state['restart_count'] == 1 and state['last_evaluation_updates'] == 4


def test_cosine_rejects_competing_kl_adaptive_schedule():
    cfg = cosine_config(); cfg['algorithm']['schedule'] = 'adaptive'
    with pytest.raises(ValueError,match='KL adaptation'):
        make_learning_rate_schedule(cfg)
