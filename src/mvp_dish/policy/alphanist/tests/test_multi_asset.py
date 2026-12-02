"""CPU checks for assignment, layouts, arm dispatch and conditioned curriculum."""
import copy
import json
from pathlib import Path
import sys
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pytest
import torch
import yaml
from alphanist.active_arm import ActiveArm
from alphanist.configuration import load_config,resolve_numbers
from alphanist.curriculum import ResetBank,REACH_FAMILIES
from alphanist.evaluation_plan import reset_plan
from alphanist.geometry import usd_geometry,geometry_random_seed
from alphanist.layout import nearest_arm,sample_layouts
from alphanist.paired_sampler import PairedSuccessGuidedSampler
from alphanist.runner import AlphaRunner
from test_core import TinyEnv,tiny_config


@pytest.mark.parametrize('literal,expected,kind',[
    ('1*10^5',100000,int),('2.5*10^4',25000,int),('1*10^-5',.00001,float),
    ('2.097152*10^6',2097152,int),('1e-4',.0001,float)])
def test_readable_numeric_literals_keep_required_types(literal,expected,kind):
    result=resolve_numbers(literal)
    assert result==expected and isinstance(result,kind)


def test_numeric_parser_does_not_execute_expressions():
    value="__import__('os').system('false')"
    assert resolve_numbers(value)==value
    assert resolve_numbers('1*10^4 + 1')=='1*10^4 + 1'
    with pytest.raises(ValueError,match='exponent'):
        resolve_numbers('1*10^1000')


def test_production_assignment_contains_every_plate_and_bin_and_freezes_resolution(tmp_path):
    config=load_config(Path(__file__).resolve().parents[1]/'config/train.yaml')
    assets=config['env']['_assets']
    assert len(assets['plates'])==51 and len(assets['bins'])==9 and len(assets['pairs'])==102
    assert len(assets['held_out_pairs'])==356
    assert torch.bincount(torch.tensor(assets['pairs'])[:,0]).tolist()==[2]*51
    assert torch.bincount(torch.tensor(assets['pairs'])[:,1]).max()<=12
    assert all(row['class']=='dishes' for row in assets['plates'])
    assert len({pair[0] for pair in assets['pairs']})==51 and len({pair[1] for pair in assets['pairs']})==9
    assert assets['excluded_flat_pairs']==[['white_square_platter','bin_01_0197f4c2']]
    assert config['curriculum']['families']==list(REACH_FAMILIES)
    assert config['training']['total_updates']==100000 and config['algorithm']['learning_rate']==1e-4
    config['env']['assets_assignment']='/not/needed/after/launch.json'
    snapshot=tmp_path/'snapshot.yaml';snapshot.write_text(yaml.safe_dump(config))
    assert load_config(snapshot)['env']['_assets']==assets


def test_randomized_layouts_are_separated_reachable_and_use_nearest_requested_arm():
    config=load_config(Path(__file__).resolve().parents[1]/'config/train.yaml')['env']
    assets=config['_assets'];pairs=torch.tensor(assets['pairs']).repeat(2,1)
    plates=torch.tensor([row['bounds_m'] for row in assets['plates']])[pairs[:,0]]
    bins=torch.tensor([row['bounds_m'] for row in assets['bins']])[pairs[:,1]]
    arms=torch.tensor([[.2525,.305,.76],[.2525,-.305,.76]])
    requested=torch.arange(len(pairs))//len(assets['pairs'])
    layout=dict(config['randomization'],table_z=config['table_z'])
    plate,bin_pos,selected=sample_layouts(plates,bins,layout,arms,
        generator=torch.Generator().manual_seed(42),arm_indices=requested)
    assert torch.equal(selected,requested) and torch.equal(selected,nearest_arm(plate,arms))
    half=(plates[:,1,:2]-plates[:,0,:2]+bins[:,1,:2]-bins[:,0,:2])/2
    assert ((plate[:,:2]-bin_pos[:,:2]).abs()>half+layout['clearance']).any(-1).all()
    assert ((bin_pos[:,:2]-arms[selected,:2]).norm(dim=-1)<=layout['max_arm_reach_xy']).all()
    assert float(bin_pos[:,0].max()-bin_pos[:,0].min())>.08
    assert plate[:,1].min()<-.3 and plate[:,1].max()>.3


def paired_bank():
    rows=[(pair,family,arm) for pair in range(2) for family in range(6) for arm in range(2) for _ in range(2)]
    pair,family,arm=torch.tensor(rows).unbind(-1)
    count=len(rows)
    state=torch.zeros(count,13);state[:,3]=1
    pickup=torch.zeros(count,3);pickup[:,1]=torch.where(arm==0,.34,-.34)
    tensors=dict(pair_index=pair,asset_index=pair.clone(),bin_index=pair.clone(),family=family,
        arm_index=arm,joint_pos=torch.zeros(count,8),joint_vel=torch.zeros(count,8),
        joint_target=torch.zeros(count,8),object_state=state,bin_state=state.clone(),pickup_position=pickup)
    metadata=dict(dish_ids=['a','b'],bin_ids=['x','y'],pairs=[[0,0],[1,1]],families=list(REACH_FAMILIES),
        nearest_pickup_arm=True,arm_positions=[[.25,.3,.76],[.25,-.3,.76]])
    return ResetBank(dict(format='alphanist_dish_reset_v2',metadata=metadata,tensors=tensors))


def test_multi_asset_bank_validates_identity_nearest_arm_and_coverage(tmp_path):
    bank=paired_bank();path=tmp_path/'bank.pt';bank.save(path)
    loaded=ResetBank.load(path)
    assert loaded.format=='alphanist_dish_reset_v2' and len(loaded.coverage()['groups'])==24
    state=torch.load(path,weights_only=False)
    state['tensors']['bin_index'][0]=1
    with pytest.raises(ValueError,match='assigned plate/bin'):
        ResetBank(state)
    state=torch.load(path,weights_only=False);state['tensors']['arm_index'][0]=1
    with pytest.raises(ValueError,match='nearest arm'):
        ResetBank(state)


def test_conditional_sgs_never_restores_another_geometry_and_retains_stage_floor():
    bank=paired_bank()
    sampler=PairedSuccessGuidedSampler(bank,torch.tensor([0,0,0,1]),history=3,success_offset=.05,uniform_mix=.2)
    sampler.update(torch.arange(len(bank)),bank.tensors['family']!=5)
    q=sampler.conditional_probabilities
    for pair in range(2):
        mask=bank.tensors['pair_index']==pair
        assert q[mask].sum()==pytest.approx(1.)
        for family in range(6):
            mass=q[mask&(bank.tensors['family']==family)].sum()
            assert mass>=.2/6-1e-6
            if family==5: assert mass>.82
    assert sampler.probabilities.sum()==pytest.approx(1.)
    assert sampler.probabilities[bank.tensors['pair_index']==0].sum()==pytest.approx(.75)
    slots=torch.tensor([0,1]*100)
    entries=sampler.sample_for_pairs(slots)
    assert torch.equal(bank.tensors['pair_index'][entries],slots)
    restored=PairedSuccessGuidedSampler(bank,torch.tensor([0,0,0,1]),history=3)
    restored.load_state_dict(copy.deepcopy(sampler.state_dict()))
    assert torch.equal(sampler.sample_for_pairs(slots),restored.sample_for_pairs(slots))


def test_six_stage_balanced_eval_matches_slots_and_has_eight_episodes_per_family():
    bank=paired_bank();slots=torch.tensor([0,1]*24)
    plan=reset_plan(bank,'balanced_bank',48,123,slot_pair_indices=slots)
    assert torch.equal(bank.tensors['pair_index'][plan],slots)
    assert torch.bincount(bank.tensors['family'][plan]).tolist()==[8]*6
    reach=reset_plan(bank,'reach',48,123,slot_pair_indices=slots)
    assert (bank.tensors['family'][reach]==4).all()


def test_procedural_ordinary_has_sampling_identity_without_cached_simulator_states():
    source=paired_bank()
    keep=source.tensors['family']!=5
    metadata=dict(source.metadata,procedural_families=['ordinary'])
    bank=ResetBank(dict(format=source.format,metadata=metadata,
        tensors={key:value[keep] for key,value in source.tensors.items()}))
    sampler=PairedSuccessGuidedSampler(bank,torch.tensor([0,1]),uniform=True,success_estimator='hierarchical')
    assert len(bank)==40 and len(sampler.pair)==44
    for pair in range(2):
        for family in range(6):
            selected=(sampler.pair==pair)&(sampler.entry_labels['family']==family)
            assert sampler.conditional_probabilities[selected].sum()==pytest.approx(1/6)
    plan=reset_plan(bank,'balanced_bank',48,123,slot_pair_indices=torch.tensor([0,1]*24),
                    entry_labels=sampler.entry_labels)
    assert torch.bincount(sampler.entry_labels['family'][plan]).tolist()==[8]*6
    assert int((plan>=len(bank)).sum())==8
    sampler.update(plan,torch.ones(48,dtype=torch.bool))
    assert int(sampler.count[len(bank):].sum())==8


def test_hierarchical_sgs_shares_plate_stage_evidence_until_pair_has_enough_episodes():
    source=paired_bank()
    metadata=dict(source.metadata,dish_ids=['a'],pairs=[[0,0],[0,1]])
    values={key:value.clone() for key,value in source.tensors.items()}
    values['asset_index'].zero_()
    bank=ResetBank(dict(format=source.format,metadata=metadata,tensors=values))
    sampler=PairedSuccessGuidedSampler(bank,torch.tensor([0,1]),history=100,
        success_estimator='hierarchical',pair_refine_min_episodes=8,success_offset=.05)
    first=((sampler.pair==0)&(sampler.entry_labels['family']==0)).nonzero()[0,0]
    sampler.update(first.repeat(7),torch.ones(7,dtype=torch.bool))
    q=sampler.conditional_probabilities
    for family in range(6):
        a=q[(sampler.pair==0)&(sampler.entry_labels['family']==family)].sum()
        b=q[(sampler.pair==1)&(sampler.entry_labels['family']==family)].sum()
        assert a==pytest.approx(float(b))
    second=((sampler.pair==1)&(sampler.entry_labels['family']==0)).nonzero()[0,0]
    sampler.update(second.repeat(12),torch.zeros(12,dtype=torch.bool))
    restored=PairedSuccessGuidedSampler(bank,torch.tensor([0,1]),history=100)
    restored.load_state_dict(copy.deepcopy(sampler.state_dict()))
    torch.testing.assert_close(sampler.probabilities,restored.probabilities)


def test_virtual_reset_resamples_layout_and_cached_reset_restores_physical_snapshot():
    from alphanist.multi_env import MultiAssetDishEnv
    source=paired_bank();keep=source.tensors['family']!=5
    bank=ResetBank(dict(format=source.format,metadata=dict(source.metadata,procedural_families=['ordinary']),
        tensors={key:value[keep] for key,value in source.tensors.items()}))
    env=MultiAssetDishEnv.__new__(MultiAssetDishEnv)
    env.device='cpu';env.num_envs=2;env.env_ids=torch.arange(2);env.pair_index=torch.arange(2)
    env.asset_index=torch.arange(2);env.arm_index=torch.zeros(2,dtype=torch.long);env.other_index=1-env.arm_index
    env.families=REACH_FAMILIES;env.bank=bank;env.arm_start_pool=None
    env.sampler=PairedSuccessGuidedSampler(bank,env.pair_index,success_estimator='hierarchical')
    env.force_ordinary=False;env.origins=torch.zeros(2,3);env.bank_entries=torch.full((2,),-1,dtype=torch.long)
    env.arm_positions=torch.tensor([[.2525,.305,.76],[.2525,-.305,.76]])
    env.bounds=torch.tensor([[[-.07,-.07,0],[.07,.07,.03]]]*2)
    env.bin_bounds=torch.tensor([[[-.18,-.14,0],[.18,.14,.12]]]*2)
    env.config={'table_z':.7517,'randomization':dict(plate_xy=[[.44,-.41],[.54,.41]],
        bin_xy=[[.54,-.12],[.65,.12]],clearance=.025,max_arm_reach_xy=.48,max_attempts=256)}
    class Arm:
        data=types.SimpleNamespace(default_joint_pos=torch.zeros(2,8))
        def write_joint_state_to_sim(self,*args,**kwargs):pass
        def set_joint_position_target(self,*args,**kwargs):pass
        def reset(self,*args):pass
    env.arm=Arm();env.other_arm=Arm()
    env.bin=types.SimpleNamespace(write_root_state_to_sim=lambda *a,**kw:None,reset=lambda *a:None)
    env.support_sensor=types.SimpleNamespace(reset=lambda *a:None)
    env.outcome=types.SimpleNamespace(reset=lambda *a:None)
    env.joint_target=torch.zeros(2,8);env.pickup_position=torch.zeros(2,3)
    env.episode_length_buf=torch.zeros(2,dtype=torch.long);env.last_action=torch.zeros(2,7)
    env.finished=torch.zeros(2,dtype=torch.bool)
    state=torch.zeros(2,13)
    env._write_objects=lambda ids,value:state.__setitem__(ids,value)
    identities=torch.tensor([40,43])
    env.reset(bank_entries=identities);first=state.clone()
    env.reset(bank_entries=identities)
    assert not torch.equal(state,first)
    assert torch.equal(env.bank_entries,identities) and env.reset_families().tolist()==[5,5]
    assert env.arm_index.tolist()==[0,1]
    cached=torch.tensor([0,20]);env.reset(bank_entries=cached)
    torch.testing.assert_close(state,bank.tensors['object_state'][cached])
    assert env.reset_families().tolist()==[0,0]


def test_active_arm_dispatch_changes_only_the_selected_arm_and_partial_slots():
    class Arm:
        joint_names=['joint'];body_names=['body'];is_fixed_base=True
        def __init__(self,value):self.data=types.SimpleNamespace(joint_pos=torch.full((4,1),value))
        def write_joint_state_to_sim(self,q,qd,env_ids):self.data.joint_pos[env_ids]=q
        def set_joint_position_target(self,target,env_ids):self.data.joint_pos[env_ids]=target
        def reset(self,ids):pass
    left,right=Arm(0.),Arm(10.)
    selected=torch.tensor([0,1,0,1]);arm=ActiveArm(left,right,selected)
    assert arm.data.joint_pos.flatten().tolist()==[0.,10.,0.,10.]
    arm.set_joint_position_target(torch.tensor([[2.],[3.]]),env_ids=torch.tensor([1,2]))
    assert left.data.joint_pos.flatten().tolist()==[0.,0.,3.,0.]
    assert right.data.joint_pos.flatten().tolist()==[10.,2.,10.,10.]
    selected[1]=0
    assert arm.data.joint_pos[1].item()==0.


def test_surface_cache_preserves_point_order_and_does_not_advance_training_rng(tmp_path,monkeypatch):
    import alphanist.geometry as module
    asset=tmp_path/'asset.usd';asset.write_text('first geometry')
    calls=[]
    def sample(*args):
        calls.append(1)
        return np.random.rand(4,3).astype(np.float32),torch.rand(5,3)
    monkeypatch.setattr(module,'_usd_geometry',sample)
    spec={'id':'plate','usd':str(asset)}
    torch.manual_seed(14);before=torch.get_rng_state().clone()
    first=usd_geometry(spec,5,'cpu',tmp_path/'cache')
    assert torch.equal(torch.get_rng_state(),before)
    torch.manual_seed(94)
    second=usd_geometry(spec,5,'cpu',tmp_path/'cache')
    assert len(calls)==1
    torch.testing.assert_close(first[1],second[1],rtol=0,atol=0)
    asset.write_text('changed geometry')
    usd_geometry(spec,5,'cpu',tmp_path/'cache')
    assert len(calls)==2


def test_weight_initialization_keeps_new_optimizer_and_counters(tmp_path):
    config=tiny_config();source=AlphaRunner(TinyEnv(),config,tmp_path/'source')
    source.updates=20000
    with torch.no_grad():source.algorithm.actor.cloud_encoder[1].weight.fill_(.123)
    path=source.save('checkpoint.pt');source.metrics.close()
    config['training'].update(init_checkpoint=str(path),total_updates=0)
    target=AlphaRunner(TinyEnv(),config,tmp_path/'target');target.run()
    assert target.updates==0 and target.transitions==0 and not target.algorithm.optimizer.state
    torch.testing.assert_close(target.algorithm.actor.cloud_encoder[1].weight,
                               source.algorithm.actor.cloud_encoder[1].weight)
    assert json.loads((target.run_dir/'initialization.json').read_text())['source_updates']==20000


def test_robot_surface_seed_is_independent_of_policy_seed_and_restores_rng():
    torch.manual_seed(14)
    original=torch.get_rng_state().clone()
    with geometry_random_seed(73,'cpu'):
        first=torch.rand(32,3)
    assert torch.equal(torch.get_rng_state(),original)
    torch.manual_seed(94)
    with geometry_random_seed(73,'cpu'):
        second=torch.rand(32,3)
    torch.testing.assert_close(first,second,rtol=0,atol=0)
