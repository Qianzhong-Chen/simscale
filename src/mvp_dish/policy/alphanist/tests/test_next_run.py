"""Regression checks for noise stability, sampling coverage and periodic eval."""
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pytest
import torch
from alphanist.curriculum import FAMILIES, REACH_FAMILIES, LEGACY_FAMILIES, ResetBank, SuccessGuidedSampler
from alphanist.evaluation_plan import reset_plan, evaluation_metrics
from alphanist.model import BoundedGaussianDistribution
from alphanist.learning_rate import make_learning_rate_schedule
from alphanist.runner import AlphaRunner, make_algorithm
from alphanist.configuration import load_config
from test_core import TinyEnv, tiny_config


def test_mixture_reserves_each_family_even_with_unequal_bank_sizes():
    groups = torch.tensor([0]*50+[1,2,3])
    sampler = SuccessGuidedSampler(len(groups),uniform_mix=.2,groups=groups)
    sampler.update(torch.tensor([0,0]),torch.tensor([0,1]))
    probability = sampler.probabilities
    for group in range(4):
        assert probability[groups == group].sum() >= .05-1e-6
    assert probability[groups == 0].sum() <= .85+1e-6
    restored = SuccessGuidedSampler(len(groups),groups=groups)
    restored.load_state_dict(copy.deepcopy(sampler.state_dict()))
    assert torch.equal(sampler.sample(100),restored.sample(100))


def test_bounded_noise_survives_entropy_updates_and_matches_deterministic_mean():
    distribution = BoundedGaussianDistribution(7,.5,.1,1.,2.)
    optimizer = torch.optim.Adam(distribution.parameters(),lr=1.)
    optimizer.register_step_post_hook(distribution.project_parameters)
    for _ in range(30):
        distribution.update(torch.full((5,7),100.))
        optimizer.zero_grad()
        (-distribution.entropy.mean()).backward()
        optimizer.step()
    assert distribution.log_std_param.exp().max() <= 1.
    distribution.update(torch.full((5,7),100.))
    assert distribution.mean.abs().max() <= 2.
    torch.testing.assert_close(distribution.deterministic_output(torch.full((5,7),100.)),distribution.mean)
    assert (distribution.sample().tanh().abs() < .99).any()


def test_adaptive_learning_rate_is_capped_before_every_optimizer_step():
    cfg = tiny_config(); cfg['training']['max_learning_rate'] = cfg['algorithm']['learning_rate']
    cfg['algorithm']['schedule'] = 'adaptive'
    cfg['training'].pop('learning_rate_schedule',None)
    alg = make_algorithm(TinyEnv(),cfg)
    rates=[]
    alg.optimizer.register_step_post_hook(lambda optimizer,*_:rates.append(optimizer.param_groups[0]['lr']))
    obs = TinyEnv().get_observations()
    with torch.no_grad():
        for _ in range(cfg['training']['rollout_steps']):
            action = alg.act(obs)
            obs,reward,done,info = TinyEnv().step(action)
            alg.process_env_step(obs,reward,done,{})
        alg.compute_returns(obs)
    alg.update()
    assert rates and max(rates) <= cfg['training']['max_learning_rate']


@pytest.mark.parametrize('explicit_no_upload',[True,False])
def test_eval_occurs_on_exact_optimizer_steps_without_saving_every_eval(tmp_path,monkeypatch,explicit_no_upload):
    import alphanist.periodic
    calls=[]
    def evaluate(config,checkpoint,run_dir,updates):
        saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved['updates'] == updates
        calls.append(updates)
        return dict(optimizer_updates=updates,output=str(tmp_path/'eval'),
                    metrics={'eval/success_rate/ordinary':0.},
                    videos=[dict(distribution='ordinary',path=str(tmp_path/'local_video.mp4'))],seconds=.1)
    monkeypatch.setattr(alphanist.periodic,'evaluate_training_checkpoint',evaluate)
    cfg = tiny_config(); cfg['evaluation']['every_updates'] = 2
    assert cfg['evaluation']['periodic']['upload_videos'] is False
    if not explicit_no_upload:
        cfg['evaluation']['periodic'].pop('upload_videos')
    runner = AlphaRunner(TinyEnv(),cfg,tmp_path/'run')
    class Logger:
        summary = {}
        rows = []
        def log(self,data): self.rows.append(data)
        def finish(self,exit_code): self.exit_code = exit_code
    logger = runner.wandb = Logger()
    runner.run()
    assert calls == [2,4] and runner.updates == 5
    assert not (runner.run_dir/'_periodic_evaluation.pt').exists()
    assert (runner.run_dir/'checkpoint_000000003.pt').exists()
    assert not (runner.run_dir/'checkpoint_000000002.pt').exists()
    assert len((tmp_path/'evaluation_metrics.jsonl').read_text().splitlines()) == 2
    assert (tmp_path/'eval/summary.json').exists()
    assert not (runner.run_dir/'evaluation_metrics.jsonl').exists()
    assert logger.summary['latest_evaluation_output'] == str(tmp_path/'eval')
    assert [r['optimizer_updates'] for r in logger.rows if 'eval/success_rate/ordinary' in r] == [2,4]
    assert not any(key.startswith('eval/video/') for row in logger.rows for key in row)
    assert logger.exit_code == 0
    assert '_periodic_evaluation.pt' not in logger.summary['latest_checkpoint']


def test_failed_periodic_evaluation_keeps_resumable_weights(tmp_path,monkeypatch):
    import alphanist.periodic
    calls=[]
    def evaluate(config,checkpoint,run_dir,updates):
        calls.append(updates)
        if len(calls) == 1:
            raise RuntimeError('evaluation worker failed')
        return dict(optimizer_updates=updates,output=str(tmp_path/'eval'),
                    metrics={'eval/success_rate/ordinary':0.},videos=[],seconds=.1)
    monkeypatch.setattr(alphanist.periodic,'evaluate_training_checkpoint',evaluate)
    cfg = tiny_config(); cfg['evaluation']['every_updates'] = 2
    runner = AlphaRunner(TinyEnv(),cfg,tmp_path/'run')
    with pytest.raises(RuntimeError,match='evaluation worker failed'):
        runner.run()
    kept = runner.run_dir/'checkpoint_000000002.pt'
    assert not (runner.run_dir/'_periodic_evaluation.pt').exists()
    assert torch.load(kept,map_location='cpu',weights_only=False)['updates'] == 2
    resumed = AlphaRunner(TinyEnv(),cfg,tmp_path/'resumed')
    resumed.run(kept)
    assert calls == [2,4] and resumed.updates == 5



@pytest.mark.parametrize('failures,evaluated',[(1,True),(2,False)])
def test_eval_worker_failures_are_retried_once_then_skipped_without_stopping_training(tmp_path,monkeypatch,failures,evaluated):
    import alphanist.periodic
    from alphanist.console import WorkerError
    from alphanist.evaluation_plan import evaluation_output_directory
    attempts=[]
    def evaluate(config,checkpoint,run_dir,updates):
        attempts.append(updates)
        destination=evaluation_output_directory(config,config['evaluation'],checkpoint,updates=updates)
        destination.mkdir(parents=True)
        if attempts.count(updates) <= failures:
            raise WorkerError('Eval worker exited with code 1. PhysX out of memory')
        return dict(optimizer_updates=updates,output=str(destination),
                    metrics={'eval/success_rate/ordinary':0.},videos=[],seconds=.1)
    monkeypatch.setattr(alphanist.periodic,'evaluate_training_checkpoint',evaluate)
    cfg = tiny_config(); cfg['evaluation']['every_updates'] = 2
    cfg['evaluation']['periodic']['retry_seconds'] = 0
    cfg['evaluation']['output_root'] = str(tmp_path/'yamlab_output')
    # A date/clock run directory, as in production; otherwise each eval path is
    # stamped with the wall clock and attempts can straddle a second.
    runner = AlphaRunner(TinyEnv(),cfg,tmp_path/'20261024'/'120000')
    runner.run()
    assert runner.updates == 5 and attempts == [2,2,4,4]
    evaluations = evaluation_output_directory(cfg,cfg['evaluation'],runner.run_dir/'final.pt',updates=2).parent
    assert (evaluations/'update_000000002_failed1').is_dir()
    assert (evaluations/'update_000000002_failed2').is_dir() == (not evaluated)
    assert (evaluations/'update_000000002').is_dir() == evaluated
    assert not (runner.run_dir/'_periodic_evaluation.pt').exists()


def small_bank(family_names=LEGACY_FAMILIES,asset_names=('plate','bowl')):
    size = len(family_names)*len(asset_names)*3
    families = torch.arange(len(family_names)).repeat_interleave(len(asset_names)*3)
    assets = torch.arange(len(asset_names)).repeat(size//len(asset_names))
    state = torch.zeros(size,13); state[:,3] = 1
    return ResetBank(dict(format='alphanist_dish_reset_v1',
        metadata={'dish_ids':list(asset_names),'families':list(family_names)},
        tensors=dict(family=families,asset_index=assets,object_state=state,
                     joint_pos=torch.zeros(size,8),joint_vel=torch.zeros(size,8),joint_target=torch.zeros(size,8))))


def test_balanced_eval_covers_each_family_shape_and_ignores_training_sampler():
    bank = small_bank()
    plan = reset_plan(bank,'balanced_bank',32,100)
    groups = bank.tensors['family'][plan]*2+bank.tensors['asset_index'][plan]
    assert torch.bincount(groups).tolist() == [4]*8
    assert all(len(plan[groups == group].unique()) == 3 for group in range(8))
    assert torch.equal(plan,reset_plan(bank,'balanced_bank',32,100))
    assert not torch.equal(plan,reset_plan(bank,'balanced_bank',32,101))
    probability = torch.zeros(len(bank)); probability[3] = 1
    assert (reset_plan(bank,'curriculum',10,100,probability) == 3).all()
    with pytest.raises(ValueError,match='sampler state'):
        reset_plan(bank,'curriculum',10,100)


@pytest.mark.parametrize('family',['placement','transport','near_grasp'])
def test_family_video_starts_are_explicit_reproducible_and_cover_shapes(family):
    bank=small_bank()
    plan=reset_plan(bank,family,4,100)
    assert (bank.tensors['family'][plan] == bank.families.index(family)).all()
    assert torch.bincount(bank.tensors['asset_index'][plan]).tolist() == [2,2]
    assert len(plan.unique()) == 4
    assert torch.equal(plan,reset_plan(bank,family,4,100))


def test_eval_logs_zero_success_and_family_rates_from_balanced_starts():
    rows=[dict(distribution='balanced_bank',family=f,asset='plate',steps=12,success=False,checks={})
          for f in ['placement','transport','near_grasp','ordinary']]
    rows += [dict(distribution='curriculum',family='placement',asset='plate',steps=3,success=True,checks={})]
    rows += [dict(distribution='ordinary',family='ordinary',asset='plate',steps=9,success=True,checks={})]
    metrics = evaluation_metrics(rows)
    assert metrics['eval/success_rate/curriculum'] == 1
    assert metrics['eval/balanced/success_rate/placement'] == 0
    assert metrics['eval/balanced/success_rate/ordinary'] == 0
    assert metrics['eval/success_rate/ordinary'] == 1


def test_coverage_audit_exposes_duplicate_states():
    report = small_bank().coverage()
    assert report['entries'] == 24 and len(report['groups']) == 8
    assert all(group['entries'] == 3 and group['unique_states_rounded_1e4'] == 1 for group in report['groups'])


def test_reduced_eval_budget_still_supports_curriculum_lr_restart():
    config = load_config(Path(__file__).resolve().parents[1]/'config/train.yaml')
    settings = config['evaluation']['periodic']
    # Two waves of 48: balanced bank and ordinary.
    assert settings['trajectories']*len(settings['distributions']) == 96
    assert settings['num_envs'] >= settings['trajectories']
    bank = small_bank(REACH_FAMILIES,('plate',))
    plan = reset_plan(bank,'balanced_bank',settings['trajectories'],config['evaluation']['seed'])
    counts = torch.bincount(bank.tensors['family'][plan])
    assert len(counts) == 6 and int(counts.min()) >= 8
    schedule = make_learning_rate_schedule(config)
    evidence = {'eval/balanced/episodes/transport_vertical':int(counts[2]),
                'eval/balanced/success_rate/transport_vertical':2/int(counts[2])}
    assert schedule.observe_evaluation(evidence,5000) is None
    assert schedule.observe_evaluation(evidence,10000)['family'] == 'transport_vertical'


def test_normal_cli_launch_uses_all_current_fixes():
    import train_alphanist
    entry_config = train_alphanist.build_parser().parse_args([]).config
    config = load_config(entry_config)
    assert entry_config.name == 'train.yaml'
    assert config['algorithm']['learning_rate'] == 1e-4
    assert config['algorithm']['schedule'] == 'fixed'
    assert config['algorithm']['entropy_coef'] == 0
    assert config['training']['max_learning_rate'] == 1e-4
    assert config['curriculum']['uniform_mix'] == .2
    assert config['curriculum']['success_offset'] == .05
    assert config['model']['actor']['min_std'] == .1
    assert config['model']['actor']['max_std'] == 1.
    assert config['model']['actor']['mean_limit'] == 2.
    schedule = make_learning_rate_schedule(config)
    assert schedule.value(0) == pytest.approx(1e-4)
    assert schedule.value(25000) == pytest.approx(1e-5)
    summary = train_alphanist.training_settings_summary(config)
    assert 'LR=0.0001 (cosine' in summary and 'std=[0.1,1]' in summary and 'SGS mix=20%' in summary
    assert 'SGS offset=0.05' in summary
    assert config['curriculum']['families'] == list(REACH_FAMILIES)
    assert config['curriculum']['bank'].endswith('reset_bank_all_plates_bins_reach_coverage.pt')
    assert config['env']['outcome']['containment_geometry'] == 'mesh'
    # Underscored integers stay ints; 1e-5 (a string to PyYAML) becomes a float.
    assert config['training']['total_updates'] == 100_000 and isinstance(config['training']['total_updates'],int)
    assert config['env']['control_cost'] == 1e-5 and isinstance(config['env']['control_cost'],float)
    # The settings of run 20261022/013704 (reached 60k updates): no arm-settle, release, or placement
    # terms in success or reward, and ordinary episodes start with both arms at rest.
    assert config['model_name'] == 'alphanist_all_plates_bins_reach'
    outcome = config['env']['outcome']
    assert not {'arm_speed_limit','arm_joint_speed_limit','release_force','release_hold'} & set(outcome)
    assert not {'placement_action_cost','post_release_speed_cost','ordinary_arm_start'} & set(config['env'])
    assert config['training']['init_checkpoint'] is None
    assert config['evaluation']['periodic']['video_distributions'] == list(REACH_FAMILIES)
    assert config['evaluation']['periodic']['vary_video_seed'] is True
    assert '48 x balanced_bank,ordinary' in summary and '6 top-camera MP4s' in summary
