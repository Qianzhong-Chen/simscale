"""Success also requires a settled active arm (net joint motion over the dwell) and no gripper contact with the plate."""
from pathlib import Path
import sys
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pytest
import torch
from alphanist.geometry import MeshFootprints
from alphanist.outcome import DishOutcome

DT = .04
LIMITS = dict(dwell_seconds=2.,arm_speed_limit=.10,arm_joint_speed_limit=.07,release_force=.05)


def resting_plate(n):
    """A plate resting in the bin with both wrists far away, as in the core outcome test."""
    state = torch.zeros(n,13);state[:,3] = 1;state[:,2] = .8
    vertices = [[x,y,z] for x in (-.03,.03) for y in (-.03,.03) for z in (0.,.02)]
    bounds = MeshFootprints([vertices]).world_bounds(state,torch.zeros(n,dtype=torch.long))
    bin_pos = torch.tensor([[0.,0.,.7517]]).expand(n,-1)
    bin_bounds = torch.tensor([[-.2,-.2,0.],[.2,.2,.15]])
    grippers = torch.tensor([[[.5,.5,1.],[.5,-.5,1.]]]).expand(n,-1,-1)
    return state,bounds,bin_pos,bin_bounds,grippers,torch.ones(n)


def run_dwell(outcome,n,joint_pos,grip_force):
    plate = resting_plate(n)
    for step in range(outcome.window):
        success,checks = outcome.update(*plate,arm_joint_pos=joint_pos(step),grip_force=grip_force)
    return success,checks


def test_settled_arm_uses_net_joint_motion_over_the_dwell_with_norm_and_per_joint_limits():
    outcome = DishOutcome(6,DT,'cpu',**LIMITS)
    def joint_pos(step):
        q = torch.zeros(6,6);t = step*DT
        q[1,0] = .12*t                # steady 0.12 rad/s on one joint: over the norm limit
        q[2,0] = .012*(step%2)        # +-0.3 rad/s jitter with no net motion: exploration noise
        q[3,0] = .08*t                # 0.08 rad/s norm, but one joint over its 0.07 limit
        q[4,:3] = .05*t               # three joints at 0.05: norm 0.087 and each joint under 0.07
        return q
    grip = torch.zeros(6);grip[5] = 1.   # still arm, but the fingers still press on the plate
    success,checks = run_dwell(outcome,6,joint_pos,grip)
    assert checks['settled'].tolist() == [True,False,True,False,True,True]
    assert checks['released'].tolist() == [True,True,True,True,True,False]
    assert success.tolist() == [True,False,True,False,True,False]


def test_settle_needs_a_full_dwell_of_history_after_reset():
    outcome = DishOutcome(1,DT,'cpu',**LIMITS)
    plate = resting_plate(1);still = torch.zeros(1,6)
    for _ in range(outcome.window):
        success,_ = outcome.update(*plate,arm_joint_pos=still,grip_force=torch.zeros(1))
    assert success.all()
    outcome.reset(torch.tensor([0]))
    # A different arm pose after reset is not motion: history restarts with the new episode.
    for _ in range(outcome.window-1):
        success,_ = outcome.update(*plate,arm_joint_pos=still+1,grip_force=torch.zeros(1))
        assert not success.any()
    success,checks = outcome.update(*plate,arm_joint_pos=still+1,grip_force=torch.zeros(1))
    assert success.all() and checks['settled'].all()


def test_configured_settle_or_release_requires_their_measurements():
    plate = resting_plate(1)
    with pytest.raises(ValueError,match='arm_joint_pos'):
        DishOutcome(1,DT,'cpu',arm_speed_limit=.1).update(*plate,grip_force=torch.zeros(1))
    with pytest.raises(ValueError,match='grip_force'):
        DishOutcome(1,DT,'cpu',release_force=.05).update(*plate,arm_joint_pos=torch.zeros(1,6))
    with pytest.raises(ValueError,match='positive'):
        DishOutcome(1,DT,'cpu',arm_joint_speed_limit=0.)


def test_outcomes_without_settle_or_release_limits_keep_their_original_checks():
    outcome = DishOutcome(1,DT,'cpu')
    plate = resting_plate(1)
    for _ in range(outcome.window):
        success,checks = outcome.update(*plate)
    assert success.all() and checks['settled'].all() and checks['released'].all()


def test_multi_asset_outcome_passes_active_arm_joints_and_finger_contact_from_both_arms():
    from alphanist.multi_env import MultiAssetDishEnv
    env = MultiAssetDishEnv.__new__(MultiAssetDishEnv)
    seen = {}
    env.outcome = types.SimpleNamespace(update=lambda *args,**kwargs:seen.update(kwargs) or (None,None))
    env.arm_joint_ids = [0,1,2,3,4,5]
    joint_pos = torch.arange(16.).reshape(2,8)
    body_pose = torch.zeros(2,3,7)
    env.arm = types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=joint_pos,body_pose_w=body_pose))
    env.other_arm = env.arm;env.eef_id = 2
    env.object_state = lambda: torch.zeros(2,13)
    env.footprints = types.SimpleNamespace(world_bounds=lambda state,index:None);env.asset_index = None
    env.bin = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.zeros(2,3)));env.bin_bounds = None
    support = torch.zeros(2,1,1,3)
    env.support_sensor = types.SimpleNamespace(data=types.SimpleNamespace(force_matrix_w=support))
    fingers = torch.zeros(2,1,4,3);fingers[1,0,3] = torch.tensor([0.,3.,4.])   # the idle arm's finger pushes the plate
    env.grip_sensor = types.SimpleNamespace(data=types.SimpleNamespace(force_matrix_w=fingers))
    env.check_outcome()
    torch.testing.assert_close(seen['arm_joint_pos'],joint_pos[:,:6])
    torch.testing.assert_close(seen['grip_force'],torch.tensor([0.,5.]))
    env.grip_sensor = None
    env.check_outcome()
    assert seen['grip_force'] is None


def test_single_asset_env_rejects_release_force_before_starting_the_simulator():
    from alphanist.env import AlphaDishEnv
    with pytest.raises(ValueError,match='release_force requires the multi-asset environment'):
        AlphaDishEnv(dict(device='cpu',outcome=dict(release_force=.05)))


HOLD = dict(dwell_seconds=2.,release_force=.05,release_hold=.02)


def test_arm_joints_must_hold_their_release_pose_once_the_fingers_let_go():
    outcome = DishOutcome(4,DT,'cpu',**HOLD)
    plate = resting_plate(4)
    held,steps = 10,outcome.window+5
    for step in range(held+steps):
        q = torch.zeros(4,6)
        if step < held:
            q[2] = .05*step               # moves freely while it still holds the plate
        else:
            q[2] = .05*(held-1)
            t = step-held
            q[1,3] = .03*min(t,10)/10 if t < 20 else 0.   # drifts 0.03 rad past release, then returns
            q[3] = .015*(t%2)                              # jitter inside the 0.02 rad tolerance
        grip = torch.full((4,),16.) if step < held else torch.zeros(4)
        success,checks = outcome.update(*plate,arm_joint_pos=q,grip_force=grip)
        assert not success[1]
    assert success.tolist() == [True,False,True,True]
    assert outcome.arm_moved.tolist() == [False,True,False,False]


def test_release_hold_starts_only_after_the_fingers_held_the_plate():
    outcome = DishOutcome(1,DT,'cpu',**HOLD)
    plate = resting_plate(1)
    # The contact reading is zero before the first grip, so that is not a release.
    for step in range(outcome.window+5):
        q = torch.full((1,6),.05*step)
        success,checks = outcome.update(*plate,arm_joint_pos=q,grip_force=torch.zeros(1))
    assert not success.any() and not checks['settled'].any() and not outcome.arm_moved.any()


def test_reset_clears_the_release_pose_and_a_broken_hold():
    outcome = DishOutcome(1,DT,'cpu',**HOLD)
    plate = resting_plate(1)
    outcome.update(*plate,arm_joint_pos=torch.zeros(1,6),grip_force=torch.full((1,),16.))
    outcome.update(*plate,arm_joint_pos=torch.zeros(1,6),grip_force=torch.zeros(1))
    outcome.update(*plate,arm_joint_pos=torch.ones(1,6),grip_force=torch.zeros(1))
    assert outcome.arm_moved.all()
    outcome.reset(torch.tensor([0]))
    assert not outcome.arm_moved.any()
    outcome.update(*plate,arm_joint_pos=torch.ones(1,6),grip_force=torch.full((1,),16.))
    for _ in range(outcome.window):
        success,_ = outcome.update(*plate,arm_joint_pos=torch.ones(1,6),grip_force=torch.zeros(1))
    assert success.all()


def test_release_hold_requires_the_contact_sensor_and_a_positive_tolerance():
    with pytest.raises(ValueError,match='release_force'):
        DishOutcome(1,DT,'cpu',release_hold=.02)
    with pytest.raises(ValueError,match='positive'):
        DishOutcome(1,DT,'cpu',release_force=.05,release_hold=0.)
