"""Bank quotas, stage storage and resumable generation with a CPU state fixture."""
from pathlib import Path
import sys
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pytest
import torch
from alphanist.curriculum import ResetBank,REACH_FAMILIES
from alphanist.prepare_multi import prepare_multi_bank,preparation_signature


class StateEnv:
    device='cpu';num_envs=4;families=REACH_FAMILIES
    def __init__(self):
        self.env_ids=torch.arange(4);self.pairs=torch.tensor([[0,0],[1,1]])
        self.pair_index=self.env_ids%2;self.asset_index=self.pair_index.clone();self.bin_index=self.pair_index.clone()
        self.arm_index=torch.zeros(4,dtype=torch.long)
        self.arm_positions=torch.tensor([[.25,.3,.76],[.25,-.3,.76]])
        self.origins=torch.zeros(4,3)
        self.bounds=torch.tensor([[[-.07,-.07,0.],[.07,.07,.03]]]*2)
        self.bin_bounds=torch.tensor([[[-.18,-.14,0.],[.18,.14,.12]]]*4)
        self.bin=types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.tensor([[.6,0.,.75]]*4)))
        self.assets=[{'id':'a'},{'id':'b'}];self.bin_assets=[{'id':'x'},{'id':'y'}]
        self.config={'table_z':.75,'settle_steps':1,'_assets':{'pairs':[[0,0],[1,1]],'sha256':'fixture'},
                     'dish_ids':['a','b'],'bin_ids':['x','y']}
        self.state=torch.zeros(4,13);self.state[:,3]=1
        self.pad=torch.zeros(4,3);self.holding=False
    def reset(self,ordinary=False,arm_indices=None,layout_overrides=None):
        self.arm_index=arm_indices.clone()
        self.state[:,:3]=torch.tensor([.49,.34,.753]);self.state[:,1]*=1-2*self.arm_index
        self.pickup=self.state[:,:3].clone();self.pad=self.state[:,:3].clone();self.holding=False
    def physics_step(self):pass
    def object_state(self):return self.state
    def snapshot(self,family):
        bins=torch.zeros(4,13);bins[:,3]=1;bins[:,:3]=self.bin.data.root_pos_w
        return dict(pair_index=self.pair_index.clone(),asset_index=self.asset_index.clone(),
            bin_index=self.bin_index.clone(),arm_index=self.arm_index.clone(),family=torch.full((4,),family),
            joint_pos=torch.zeros(4,8),joint_vel=torch.zeros(4,8),joint_target=torch.zeros(4,8),
            object_state=self.state.clone(),bin_state=bins,pickup_position=self.pickup.clone())


def preparation(tmp_path,monkeypatch):
    import alphanist.prepare_multi as module
    env=StateEnv()
    cfg=dict(bank=str(tmp_path/'bank.pt'),entries_per_pair_arm=1,max_generation_attempts=1,validate_release=False,
        grasp_offset_scales=[1.],grasp_offset_xy=[-.055,.055],grasp_offset_jitter=.018,
        grasp_height_fraction=.82,grasp_pad_z_offset=-.008,reach_height=.13,reach_position_tolerance=.04,
        held_validation_seconds=.4,max_held_drift=.018,pre_lift_table_tolerance=.015,lift_height=.24,align_seconds=.04)
    config={'env':env.config,'curriculum':cfg}
    def move(env,target,finger,*args,**kwargs):
        if env.holding:env.state[:,:3]+=target-env.pad
        env.pad=target.clone()
        if finger==0.:env.holding=True
    monkeypatch.setattr(module,'move',move)
    monkeypatch.setattr(module,'pad_centers',lambda env:env.pad[:,None].expand(-1,2,-1))
    monkeypatch.setattr(module,'held_mask',lambda env,*args:torch.ones(4,dtype=torch.bool))
    monkeypatch.setattr(module,'pre_lift_mask',lambda env,*args:torch.ones(4,dtype=torch.bool))
    monkeypatch.setattr(module,'validate_restored_grasps',lambda env,*args,**kwargs:torch.ones(4,dtype=torch.bool))
    return env,config,module


def test_generator_stores_each_stage_pair_and_arm_once_without_python_row_tensor_explosion(tmp_path,monkeypatch):
    env,config,module=preparation(tmp_path,monkeypatch)
    prepare_multi_bank(env,config)
    bank=ResetBank.load(config['curriculum']['bank'])
    assert len(bank)==24 and len(bank.coverage()['groups'])==24
    assert torch.bincount(bank.tensors['family']).tolist()==[4]*6
    reach=bank.tensors['family']==4
    assert bank.tensors['object_state'][reach,2].max()<.8  # open-gripper reach keeps the plate on the table
    assert not Path(config['curriculum']['bank']).with_suffix('.generation.pt').exists()


def test_incomplete_preparation_resumes_with_another_attempt_budget(tmp_path,monkeypatch):
    env,config,module=preparation(tmp_path,monkeypatch)
    def fail_one(env,*args,**kwargs):
        return ~((env.pair_index==1)&(env.arm_index==1))
    monkeypatch.setattr(module,'validate_restored_grasps',fail_one)
    with pytest.raises(RuntimeError,match='progress saved'):
        prepare_multi_bank(env,config)
    path=Path(config['curriculum']['bank'])
    assert not path.exists() and path.with_suffix('.generation.pt').exists()
    saved=torch.load(path.with_suffix('.generation.pt'),weights_only=False)
    assert saved['attempt']==1 and int((saved['counts']==1).sum())==3
    monkeypatch.setattr(module,'validate_restored_grasps',lambda env,*args,**kwargs:torch.ones(4,dtype=torch.bool))
    prepare_multi_bank(env,config)
    assert len(ResetBank.load(path))==24


def test_generator_omits_ordinary_snapshots_but_preserves_all_other_stage_quotas(tmp_path,monkeypatch):
    env,config,module=preparation(tmp_path,monkeypatch)
    config['curriculum']['procedural_families']=['ordinary']
    prepare_multi_bank(env,config)
    bank=ResetBank.load(config['curriculum']['bank'])
    assert len(bank)==20 and torch.bincount(bank.tensors['family']).tolist()==[4]*5
    assert bank.metadata['procedural_families']==['ordinary']


def test_proposal_tuning_resumes_existing_proofs_but_validation_changes_are_rejected(tmp_path,monkeypatch):
    env,config,module=preparation(tmp_path,monkeypatch)
    monkeypatch.setattr(module,'validate_restored_grasps',lambda env,*a,**kw:~((env.pair_index==1)&(env.arm_index==1)))
    with pytest.raises(RuntimeError,match='progress saved'):
        prepare_multi_bank(env,config)
    path=Path(config['curriculum']['bank'])
    original=torch.load(path.with_suffix('.generation.pt'),weights_only=False)
    config['curriculum']['max_held_drift']=.02
    with pytest.raises(ValueError,match='partial bank settings differ'):
        prepare_multi_bank(env,config)
    config['curriculum']['max_held_drift']=.018
    config['curriculum'].update(placement_clearance=.13,placement_clearances=[.13,.20],
        grasp_pad_z_offsets=[-.008,-.002],bank_layout_max_arm_reach_xy=.42)
    assert preparation_signature(config)==original['signature']
    monkeypatch.setattr(module,'validate_restored_grasps',lambda env,*a,**kw:torch.ones(4,dtype=torch.bool))
    prepare_multi_bank(env,config)
    bank=ResetBank.load(path)
    for key,value in original['accepted'].items():
        torch.testing.assert_close(bank.tensors[key][:18],value[:18])
    assert len(bank.metadata['proposal_history'])==2


def test_focused_resume_can_complete_missing_pair_without_spawning_finished_geometries(tmp_path,monkeypatch):
    env,config,module=preparation(tmp_path,monkeypatch)
    monkeypatch.setattr(module,'validate_restored_grasps',lambda env,*a,**kw:~((env.pair_index==1)&(env.arm_index==1)))
    with pytest.raises(RuntimeError,match='progress saved'):
        prepare_multi_bank(env,config)
    env.pair_index.fill_(1);env.asset_index.fill_(1);env.bin_index.fill_(1)
    config['env']['num_envs']=4;config['env']['slot_pair_indices']=[1]*4
    monkeypatch.setattr(module,'validate_restored_grasps',lambda env,*a,**kw:torch.ones(4,dtype=torch.bool))
    prepare_multi_bank(env,config)
    bank=ResetBank.load(config['curriculum']['bank'])
    assert len(bank)==24 and len(bank.tensors['pair_index'].unique())==2
