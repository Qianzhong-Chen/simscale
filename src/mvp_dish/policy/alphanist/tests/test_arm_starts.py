"""CPU checks for ordinary starts that move a few arm joints away from rest."""
import json
import math
from pathlib import Path
import sys
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pytest
import torch
from tensordict import TensorDict
from alphanist.arm_starts import (ArmStartPool,arm_start_mask,arm_start_settings,grid_poses,object_boxes,
                                  start_pose_violations,write_arm_start_pool)
from alphanist.configuration import load_config
from alphanist.curriculum import ResetBank,REACH_FAMILIES
from alphanist.evaluation_plan import DISTRIBUTIONS,reset_plan
from alphanist.paired_sampler import PairedSuccessGuidedSampler
from test_multi_asset import paired_bank

JOINTS = [f'joint{i}' for i in range(1,7)]+['left_finger','right_finger']
SETTINGS = dict(pool='/tmp/unused_pool.pt',rest_fraction=.2,object_clearance=.015,joints_per_arm=2,grid=5,ranges_deg=dict(
    joint1=[-30,30],joint2=[0,40],joint3=[0,40],joint4=[-45,45],joint5=[-45,45],joint6=[-60,60]))
TABLE = .7517


def rest_pose(count):
    rest = torch.zeros(count,8);rest[:,6:] = -.0475
    return rest


def test_grid_starts_at_rest_then_moves_exactly_two_joints_within_their_ranges():
    settings = arm_start_settings(SETTINGS,JOINTS)
    poses = grid_poses(rest_pose(1)[0],settings)
    assert torch.equal(poses[0],rest_pose(1)[0])
    moved = poses[1:]!=rest_pose(1)
    assert (moved.sum(-1)==2).all() and not moved[:,6:].any()
    # joint2/joint3 lose their zero grid value, the other four keep four nonzero values each.
    sizes = [4,4,4,4,4,4]
    assert len(poses)-1 == sum(a*b for i,a in enumerate(sizes) for b in sizes[i+1:])
    low,high = settings['ranges'].unbind(-1)
    assert ((poses[:,:6]>=low-1e-6)&(poses[:,:6]<=high+1e-6)).all()
    assert len(torch.unique(poses,dim=0)) == len(poses)
    # Radian grids put the middle of a symmetric range a hair off zero; it still counts as rest.
    wide = arm_start_settings(dict(SETTINGS,grid=31,ranges_deg=dict(joint1=[-60,60],joint4=[-70,70])),JOINTS)
    assert len(grid_poses(rest_pose(1)[0],wide)) == 1+30*30
    torch.testing.assert_close(settings['ranges'][1],torch.tensor([0.,40*math.pi/180]))


def test_training_keeps_rest_share_while_evaluation_forces_rest_or_movement():
    settings = arm_start_settings(SETTINGS,JOINTS)
    generator = torch.Generator().manual_seed(1)
    move = arm_start_mask(10000,settings,None,generator=generator)
    assert abs(1-move.float().mean().item()-.2) < .02
    assert arm_start_mask(5,settings,True).all() and not arm_start_mask(5,settings,False).any()
    assert not arm_start_mask(5,None,None).any()
    with pytest.raises(ValueError,match='ordinary_arm_start'):
        arm_start_mask(5,None,True)


@pytest.mark.parametrize('change,message',[
    (dict(ranges_deg=dict(joint7=[0,1])),'joint1..joint6'),
    (dict(ranges_deg=dict(joint1=[10,-10])),'low, high'),
    (dict(joints_per_arm=7),'joints_per_arm'),
    (dict(rest_fraction=1.5),'rest_fraction'),
    (dict(grid=1),'grid')])
def test_invalid_arm_start_settings_are_rejected(change,message):
    with pytest.raises(ValueError,match=message):
        arm_start_settings(dict(SETTINGS,**change),JOINTS)
    assert arm_start_settings(None,JOINTS) is None


def test_static_rules_only_forbid_getting_worse_than_rest():
    # Two links of the left arm: a base resting near the table and a raised gripper.
    rest = torch.tensor([[[.25,.30,.758],[.25,.32,.80]],[[.45,.30,.87],[.47,.32,.90]]])
    rules = dict(table_z=TABLE,side=1,margins=dict(table=.01,center=.03,self=.015,tolerance=.005))
    poses = rest[None].repeat(4,1,1,1)
    poses[1,1,:,2] = .76                             # gripper into the table
    poses[2,1,:,1] = .01                             # gripper crosses to the center line
    poses[3,1] = rest[0]+torch.tensor([.0,.0,.01])   # gripper onto the base link, above the table
    violations = start_pose_violations(poses,rest,**rules)
    assert violations['table'].tolist()==[False,True,False,False]
    assert violations['center'].tolist()==[False,False,True,False]
    assert violations['self_contact'].tolist()==[False,False,False,True]


def make_pool(path,rest_points=((.25,.30,1.5),(.25,-.30,1.5)),valid=None):
    """Rest, a far-away pose A (j1, j2) and a pose B (j4, j5) that sits inside every possible bin."""
    settings = arm_start_settings(dict(SETTINGS,pool=str(path)),JOINTS)
    joint_pos = rest_pose(3)
    joint_pos[1,[0,1]] = torch.tensor([.1,.2]);joint_pos[2,[3,4]] = torch.tensor([.3,-.3])
    points = torch.zeros(2,3,2,3)
    for side in range(2):
        points[side,0] = torch.tensor(rest_points[side])
        points[side,1] = torch.tensor([.25,.30-.6*side,1.6])
        points[side,2] = torch.tensor([.60,0.,TABLE+.05])
    valid = torch.ones(2,3,dtype=torch.bool) if valid is None else valid
    write_arm_start_pool(path,settings,joint_names=JOINTS,robot_sha256='robot',joint_pos=joint_pos,valid=valid,
                         points=points,links=['link_6'],report={})
    return settings,joint_pos


def test_pool_draws_only_checked_moved_poses_and_rejects_a_mismatched_config(tmp_path):
    settings,joint_pos = make_pool(tmp_path/'pool.pt',valid=torch.tensor([[True,True,False],[True,False,True]]))
    pool = ArmStartPool(settings,JOINTS,'robot')
    sides = torch.tensor([0,1]*200);move = torch.arange(400)%3 != 0
    index = pool.draw(sides,move)
    assert (index[~move]==0).all() and (index[move&(sides==0)]==1).all() and (index[move&(sides==1)]==2).all()
    with pytest.raises(FileExistsError):
        make_pool(tmp_path/'pool.pt')
    for change,robot in ((dict(grid=7),'robot'),({},'other robot')):
        with pytest.raises(ValueError,match='does not match'):
            ArmStartPool(arm_start_settings(dict(SETTINGS,pool=str(tmp_path/'pool.pt'),**change),JOINTS),JOINTS,robot)
    low,high = object_boxes(torch.tensor([[.49,.3,.78]]),torch.tensor([[[-.1,-.1,-.03],[.1,.1,.02]]]),
                            torch.tensor([[.6,0.,TABLE]]),torch.tensor([[[-.18,-.14,0.],[.18,.14,.12]]]),.015)
    assert pool.touches(torch.tensor([2]),torch.tensor([1]),low,high).item()
    assert not pool.touches(torch.tensor([1]),torch.tensor([0]),low,high).item()


def fake_multi_env(pool):
    from alphanist.multi_env import MultiAssetDishEnv
    source = paired_bank();keep = source.tensors['family']!=5
    bank = ResetBank(dict(format=source.format,metadata=dict(source.metadata,procedural_families=['ordinary']),
        tensors={key:value[keep] for key,value in source.tensors.items()}))
    env = MultiAssetDishEnv.__new__(MultiAssetDishEnv)
    env.device = 'cpu';env.num_envs = 2;env.env_ids = torch.arange(2);env.pair_index = torch.arange(2)
    env.asset_index = torch.arange(2);env.arm_index = torch.zeros(2,dtype=torch.long);env.other_index = 1-env.arm_index
    env.families = REACH_FAMILIES;env.bank = bank
    env.sampler = PairedSuccessGuidedSampler(bank,env.pair_index,success_estimator='hierarchical')
    env.force_ordinary = False;env.origins = torch.zeros(2,3);env.bank_entries = torch.full((2,),-1,dtype=torch.long)
    env.arm_positions = torch.tensor([[.2525,.305,.76],[.2525,-.305,.76]])
    env.bounds = torch.tensor([[[-.07,-.07,0],[.07,.07,.03]]]*2)
    env.bin_bounds = torch.tensor([[[-.18,-.14,0],[.18,.14,.12]]]*2)
    env.config = {'table_z':.7517,'randomization':dict(plate_xy=[[.44,-.41],[.54,.41]],
        bin_xy=[[.54,-.12],[.65,.12]],clearance=.025,max_arm_reach_xy=.48,max_attempts=256)}
    env.arm_start_pool = pool

    class Arm:
        def __init__(self):
            self.data = types.SimpleNamespace(default_joint_pos=rest_pose(2))
            self.written = None
        def write_joint_state_to_sim(self,q,qd,env_ids):self.written = q.clone()
        def set_joint_position_target(self,target,env_ids):self.target = target.clone()
        def reset(self,*args):pass
    env.arm = Arm();env.other_arm = Arm()
    env.bin_state = torch.zeros(2,13)
    env.bin = types.SimpleNamespace(write_root_state_to_sim=lambda value,env_ids:env.bin_state.__setitem__(env_ids,value),
                                    reset=lambda *a:None)
    env.support_sensor = types.SimpleNamespace(reset=lambda *a:None)
    env.outcome = types.SimpleNamespace(reset=lambda *a:None)
    env.joint_target = torch.zeros(2,8);env.pickup_position = torch.zeros(2,3)
    env.episode_length_buf = torch.zeros(2,dtype=torch.long);env.last_action = torch.zeros(2,7)
    env.finished = torch.zeros(2,dtype=torch.bool)
    env._write_objects = lambda ids,value:None
    return env


def test_moved_starts_redraw_until_clear_of_the_bin_and_cached_stages_keep_rest_idle_arm(tmp_path):
    settings,joint_pos = make_pool(tmp_path/'pool.pt')
    env = fake_multi_env(ArmStartPool(dict(settings,rest_fraction=0.),JOINTS,'robot'))
    for _ in range(20):
        env.reset(ordinary=True)
        # Pose B always sits inside the bin, so both arms must end on pose A.
        assert torch.equal(env.arm.written,joint_pos[[1,1]]) and torch.equal(env.other_arm.written,joint_pos[[1,1]])
    assert torch.equal(env.arm.target,env.arm.written) and torch.equal(env.joint_target,env.arm.written)
    env.reset(ordinary=True,perturb_arms=False)
    assert torch.equal(env.arm.written,rest_pose(2)) and torch.equal(env.other_arm.written,rest_pose(2))
    # Virtual ordinary identities from the sampler take the training path.
    env.reset(bank_entries=torch.tensor([40,43]))
    assert torch.equal(env.other_arm.written,joint_pos[[1,1]])
    env.reset(bank_entries=torch.tensor([0,20]))
    assert torch.equal(env.other_arm.written,rest_pose(2))
    disabled = fake_multi_env(None)
    disabled.reset(ordinary=True)
    assert torch.equal(disabled.arm.written,rest_pose(2)) and torch.equal(disabled.other_arm.written,rest_pose(2))


def test_rest_starts_that_touch_the_bin_get_a_new_layout(tmp_path):
    # The left gripper at rest reaches x=.80, inside any bin centered at x >= .605 (clearance included).
    settings,_ = make_pool(tmp_path/'pool.pt',rest_points=((.80,0.,TABLE+.05),(.25,-.30,1.5)))
    env = fake_multi_env(ArmStartPool(settings,JOINTS,'robot'))
    for _ in range(20):
        env.reset(ordinary=True,perturb_arms=False)
        assert (env.bin_state[:,0] < .605).all()
        assert torch.equal(env.arm.written,rest_pose(2))


def test_perturbed_ordinary_is_a_new_distribution_without_reseeding_existing_ones():
    assert DISTRIBUTIONS[-1]=='ordinary_perturbed'
    assert DISTRIBUTIONS[:-1]==('curriculum','balanced_bank','ordinary','placement','transport','near_grasp',
                                'transport_horizontal','transport_vertical','reach')
    assert reset_plan(paired_bank(),'ordinary_perturbed',4,0) is None


def test_evaluation_rests_ordinary_and_perturbs_with_request_ranges_for_older_checkpoints(tmp_path,monkeypatch):
    import alphanist.evaluation as module
    import alphanist.multi_env
    created,calls = [],[]

    class FakeEnv:
        device,num_actions,max_episode_length,dt = 'cpu',7,750,.04
        sampler = None
        def __init__(self,config,curriculum,**kwargs):
            created.append(config)
            self.num_envs = config['num_envs'];self.assets = config['dish_ids'];self.bank = None
            self.pair_index = torch.as_tensor(config['slot_pair_indices'])
            self.asset_index = torch.zeros(self.num_envs,dtype=torch.long);self.bin_index = torch.zeros_like(self.asset_index)
            self.arm_index = torch.zeros_like(self.asset_index);self.bank_entries = torch.full_like(self.asset_index,-1)
            self.finished = torch.zeros(self.num_envs,dtype=torch.bool)
            self.episode_length_buf = torch.zeros(self.num_envs,dtype=torch.long)
        def get_observations(self):
            return TensorDict({'point_cloud':torch.zeros(self.num_envs,8,3),'proprio':torch.zeros(self.num_envs,30)},[self.num_envs])
        def reset(self,*,ordinary=False,asset_indices=None,perturb_arms=None):
            calls.append((ordinary,perturb_arms));self.finished.zero_();self.episode_length_buf.zero_()
        def step(self,actions):
            self.episode_length_buf += ~self.finished
            success = torch.ones(self.num_envs,dtype=torch.bool);self.finished |= success
            return self.get_observations(),success.float(),success,{'success':success,'checks':{'inside':success},
                'post_release':success,'arm_speed':torch.full((self.num_envs,),.3),'post_release_cost':torch.zeros(self.num_envs),
                'placement':success}

    class FakeActor(torch.nn.Module):
        def forward(self,obs,**kwargs):return torch.zeros(obs.batch_size[0],7)
    monkeypatch.setattr(alphanist.multi_env,'MultiAssetDishEnv',FakeEnv)
    monkeypatch.setattr(module,'make_actor',lambda *args:FakeActor())
    request = load_config(Path(__file__).resolve().parents[1]/'config/debug.yaml')
    request['env']['ordinary_arm_start'] = SETTINGS
    request['evaluation'].update(num_envs=2,trajectories=2,record_video=False,
        distributions=['ordinary','ordinary_perturbed'],output_root=str(tmp_path/'yamlab_output/mvp_dish/rl'))
    saved = load_config(Path(__file__).resolve().parents[1]/'config/debug.yaml')
    saved['env'].pop('ordinary_arm_start',None)
    checkpoint = tmp_path/'rl_ckpt/20261022/010203/policy.pt';checkpoint.parent.mkdir(parents=True)
    torch.save({'format':'alphanist_dish_actor_v1','config':saved,'actor_state_dict':{}},checkpoint)
    output = module.evaluate(request,checkpoint)
    assert created[0]['ordinary_arm_start'] == SETTINGS
    assert calls == [(True,False),(True,True)]
    report = json.loads((output/'results.json').read_text())
    assert {r['distribution'] for r in report['trajectories']} == {'ordinary','ordinary_perturbed'}
    assert all(r['family']=='ordinary' and r['reset_entry'] is None for r in report['trajectories'])
    assert report['metrics']['eval/success_rate/ordinary_perturbed'] == 1.
    assert all(r['post_release_arm_speed'] == pytest.approx(.3) for r in report['trajectories'])
    assert report['metrics']['eval/post_release_arm_speed/ordinary'] == pytest.approx(.3)
    assert all(r['placement_arm_speed'] == pytest.approx(.3) for r in report['trajectories'])
