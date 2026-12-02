"""Learning gradients, curriculum accounting, terminal criteria, and resume tests."""
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import pytest
import torch
from tensordict import TensorDict
from alphanist.curriculum import LEGACY_FAMILIES, ResetBank, SuccessGuidedSampler
from alphanist.geometry import MeshFootprints
from alphanist.model import make_actor, make_models
from alphanist.outcome import DishOutcome
from alphanist.runner import AlphaRunner, make_algorithm
from alphanist.configuration import load_config


def test_sgs_frontier_and_duplicate_outcomes():
    sampler = SuccessGuidedSampler(3,history=3,floor=.001)
    sampler.update(torch.tensor([0,0,1,1,2,2]),torch.tensor([0,0,0,1,1,1]))
    expected = torch.tensor([.001,.501,.001]); expected /= expected.sum()
    torch.testing.assert_close(sampler.probabilities,expected)
    sampler.update(torch.tensor([1]*7),torch.tensor([0,0,0,0,1,1,0]))
    assert sampler.count[1] == 3 and sampler.success_sum[1] == 2
    sampler.update(torch.tensor([1,1]),torch.tensor([0,0]))
    assert sampler.success_sum[1] == 0


@pytest.mark.parametrize('success_offset',[0.,.05])
def test_sampler_resume_preserves_sampling_sequence(success_offset):
    sampler = SuccessGuidedSampler(4,history=3,seed=12,success_offset=success_offset)
    sampler.update(torch.tensor([2,2]),torch.tensor([0,1]))
    saved = copy.deepcopy(sampler.state_dict())
    other = SuccessGuidedSampler(4,history=3,seed=99,success_offset=.1)
    other.load_state_dict(saved)
    assert other.success_offset == success_offset
    torch.testing.assert_close(sampler.probabilities,other.probabilities,rtol=0,atol=0)
    assert torch.equal(sampler.sample(50),other.sample(50))


def test_success_offset_keeps_zero_success_starts_above_mastered_starts():
    sampler = SuccessGuidedSampler(3,history=2,success_offset=.05)
    sampler.update(torch.tensor([0,0,1,1,2,2]),torch.tensor([0,0,0,1,1,1]))
    probability = sampler.probabilities
    assert probability[1] > probability[0] > probability[2]
    assert probability[0] > .25 and torch.isfinite(probability).all()
    assert probability.sum() == pytest.approx(1.)


def test_success_offset_focuses_remaining_unsolved_family_and_retains_balanced_mix():
    sampler = SuccessGuidedSampler(4,history=2,uniform_mix=.2,success_offset=.05)
    sampler.update(torch.arange(4).repeat_interleave(2),torch.tensor([1,1,1,1,1,1,0,0]))
    assert sampler.probabilities[3] > .84
    assert (sampler.probabilities[:3] >= .05).all()
    baseline = SuccessGuidedSampler(4,history=2,uniform_mix=.2)
    baseline.update(torch.arange(4).repeat_interleave(2),torch.tensor([1,1,1,1,1,1,0,0]))
    torch.testing.assert_close(baseline.probabilities,torch.full((4,),.25))


def test_legacy_sampler_state_restores_original_kernel_despite_new_config_offset():
    sampler = SuccessGuidedSampler(4,history=3,seed=12)
    sampler.update(torch.tensor([0,0,1,1,2,2]),torch.tensor([0,0,0,1,1,1]))
    legacy = copy.deepcopy(sampler.state_dict())
    legacy.pop('success_offset')
    restored = SuccessGuidedSampler(4,history=3,success_offset=.05)
    restored.load_state_dict(legacy)
    assert restored.success_offset == 0.
    torch.testing.assert_close(restored.probabilities,sampler.probabilities,rtol=0,atol=0)
    assert torch.equal(restored.sample(50),sampler.sample(50))


@pytest.mark.parametrize('success_offset',[-.05,float('nan'),float('inf')])
def test_invalid_success_offset_rejected(success_offset):
    with pytest.raises(ValueError,match='success_offset'):
        SuccessGuidedSampler(4,success_offset=success_offset)


def test_incomplete_reset_bank_rejected():
    tensors = dict(asset_index=torch.tensor([0]),family=torch.tensor([3]),
        joint_pos=torch.zeros(1,8),joint_vel=torch.zeros(1,8),joint_target=torch.zeros(1,8),
        object_state=torch.zeros(1,13))
    tensors['object_state'][:,3] = 1
    with pytest.raises(ValueError,match='lacks validated curriculum'):
        ResetBank(dict(format='alphanist_dish_reset_v1',metadata={'dish_ids':['plate']},tensors=tensors))


def test_outcome_needs_all_final_conditions_and_dwell():
    n = 7
    outcome = DishOutcome(n,1.,'cpu')
    state = torch.zeros(n,13); state[:,3] = 1; state[:,2] = .8
    state[1,0] = .4
    state[4,3] = 0; state[4,4] = 1
    state[5,7] = .2
    vertices = [[x,y,z] for x in (-.03,.03) for y in (-.03,.03) for z in (0.,.02)]
    footprints = MeshFootprints([vertices])
    bin_pos = torch.tensor([[0.,0.,.7517]]).expand(n,-1)
    bin_bounds = torch.tensor([[-.2,-.2,0.],[.2,.2,.15]])
    grippers = torch.tensor([[[.5,.5,1.],[.5,-.5,1.]]]).expand(n,-1,-1).clone()
    grippers[2,0] = state[2,:3]
    support = torch.ones(n); support[3] = 0
    for step in range(3):
        state[6,0] = .01*step
        success,checks = outcome.update(state,footprints.world_bounds(state,torch.zeros(n,dtype=torch.long)),
                                       bin_pos,bin_bounds,grippers,support)
        if step < 2:
            assert not success.any()
    assert success.tolist() == [True,False,False,False,False,False,False]
    outcome.reset(torch.tensor([0]))
    assert outcome.count[0] == 0
    assert outcome.count[1] == 3


class TinyEnv:
    num_envs,device,num_actions,num_points = 4,'cpu',7,8
    bank,sampler = None,None

    def get_observations(self):
        return TensorDict(dict(point_cloud=torch.randn(4,8,3),proprio=torch.randn(4,30)),[4])

    def reset(self):
        pass

    def step(self,action):
        done = torch.ones(4,dtype=torch.bool)
        return self.get_observations(),torch.ones(4),done,dict(family=torch.arange(4),success=done)


def tiny_config():
    cfg = load_config(Path(__file__).resolve().parents[1]/'config/debug.yaml')
    # Most accounting/resume regressions deliberately use the original encoding.
    cfg['curriculum']['families'] = list(LEGACY_FAMILIES)
    cfg['model']['actor'].update(cloud_hidden=16,cloud_embedding=8,proprio_embedding=10,width=16,blocks=1)
    cfg['model']['critic'].update(cloud_hidden=24,cloud_embedding=12,proprio_embedding=16,width=32,blocks=2)
    cfg['training'].update(total_updates=5,rollout_steps=4)
    cfg['checkpoint']['every_updates'] = 3
    return cfg


@pytest.mark.parametrize('weight_init',['xavier_uniform','kaiming_uniform'])
def test_ppo_updates_both_independent_encoders(weight_init):
    env = TinyEnv(); cfg = tiny_config()
    for role in ('actor','critic'):
        cfg['model'][role]['weight_init'] = weight_init
    alg = make_algorithm(env,cfg)
    torch.testing.assert_close(alg.actor.distribution.log_std_param.exp(),
        torch.full((7,),cfg['model']['actor']['init_std']))
    assert alg.actor.mlp[0].out_features == 16 and alg.critic.mlp[0].out_features == 32
    assert alg.actor.cloud_encoder[1].out_features == 16 and alg.critic.cloud_encoder[1].out_features == 24
    assert not ({id(v) for v in alg.actor.parameters()} & {id(v) for v in alg.critic.parameters()})
    before = [m.cloud_encoder[1].weight.detach().clone() for m in (alg.actor,alg.critic)]
    observed_gradients = [[],[]]
    for index,model in enumerate((alg.actor,alg.critic)):
        model.cloud_encoder[1].weight.register_hook(lambda g,i=index: observed_gradients[i].append(float(g.abs().sum())))
    with torch.no_grad():
        obs = env.get_observations()
        for _ in range(4):
            action = alg.act(obs)
            obs,reward,done,info = env.step(action)
            alg.process_env_step(obs,reward,done,{})
        alg.compute_returns(obs)
    losses = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    for index,(original,model) in enumerate(zip(before,(alg.actor,alg.critic))):
        assert not torch.equal(original,model.cloud_encoder[1].weight)
        assert max(observed_gradients[index]) > 0


def test_optimizer_budget_checkpoint_and_resume(tmp_path):
    cfg = tiny_config()
    runner = AlphaRunner(TinyEnv(),cfg,tmp_path/'first')
    final = runner.run()
    assert runner.updates == 5
    assert (tmp_path/'first/checkpoint_000000003.pt').is_file()
    saved = torch.load(final,weights_only=False)
    assert saved['updates'] == 5 and saved['transitions'] == 32
    cfg['training']['total_updates'] = 7
    resumed = AlphaRunner(TinyEnv(),cfg,tmp_path/'resumed')
    resumed.run(final)
    assert resumed.updates == 7
    assert (tmp_path/'resumed/checkpoint_000000006.pt').is_file()


def test_actor_checkpoint_loads_legacy_shared_config():
    """Old actor exports can be evaluated after separating actor/critic settings."""
    config = tiny_config()['model']
    legacy = dict(config['actor'])
    legacy['actor_output_gain'] = legacy.pop('output_gain')
    legacy['critic_output_gain'] = 1.0
    obs = TinyEnv().get_observations()
    actor = make_actor(obs,legacy).eval()
    actor.update_normalization(obs)
    with torch.no_grad():
        actor.distribution.log_std_param.fill_(-1.)
        expected = actor(obs)
    checkpoint = dict(config=legacy,actor_state_dict=copy.deepcopy(actor.state_dict()))
    # Evaluation uses the same actor-only factory for both checkpoint schemas.
    for model_config in (checkpoint['config'],config):
        restored = make_actor(obs,model_config).eval()
        restored.load_state_dict(checkpoint['actor_state_dict'])
        torch.testing.assert_close(restored(obs),expected)
        torch.testing.assert_close(restored.distribution.log_std_param,actor.distribution.log_std_param)


def test_wandb_metrics_and_resume_identity(tmp_path,monkeypatch):
    """Use real PPO/episode accounting with a fake network logger."""
    import types
    runs, calls = [],[]

    class FakeRun:
        id,entity,project,url = 'test_run','test_entity','test_project','https://example.invalid/run'

        def __init__(self):
            self.summary,self.metrics,self.definitions = {},[],[]

        def define_metric(self,*args,**kwargs):
            self.definitions.append((args,kwargs))

        def log(self,data):
            self.metrics.append(data)

        def finish(self,exit_code):
            self.exit_code = exit_code

    def init(**kwargs):
        calls.append(kwargs)
        run = FakeRun()
        runs.append(run)
        return run

    monkeypatch.setitem(sys.modules,'wandb',types.SimpleNamespace(init=init))
    cfg = tiny_config()
    cfg['wandb'].update(mode='online',entity='test_entity',project='test_project')
    runner = AlphaRunner(TinyEnv(),cfg,tmp_path/'first')
    final = runner.run()
    assert runs[0].exit_code == 0
    assert [row['optimizer_updates'] for row in runs[0].metrics] == [3,5]
    assert runs[0].metrics[0]['train/success_rate'] == 1
    assert runs[0].metrics[0]['episode/return_mean'] == 1
    assert runs[0].metrics[0]['episode/length_controls_mean'] == 1
    assert runs[0].metrics[-1]['train/episodes_total'] == 32
    assert runs[0].metrics[-1]['train/successes_total'] == 32
    assert all(f'curriculum/success_rate/{family}' in runs[0].metrics[0]
               for family in ('placement','transport','near_grasp','ordinary'))
    assert any(kwargs.get('step_metric') == 'optimizer_updates' for _,kwargs in runs[0].definitions)
    assert 'loss/value' in runs[0].metrics[0] and 'loss/actor_surrogate' in runs[0].metrics[0]
    assert json.loads((tmp_path/'first/wandb.json').read_text())['id'] == 'test_run'
    cfg['training']['total_updates'] = 7
    resumed = AlphaRunner(TinyEnv(),cfg,tmp_path/'resumed')
    resumed.run(final)
    assert calls[-1]['id'] == 'test_run' and calls[-1]['resume'] == 'allow'
    assert runs[-1].metrics[-1]['optimizer_updates'] == 7
    assert runs[-1].metrics[-1]['train/episodes_total'] == 64
