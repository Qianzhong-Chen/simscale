"""A speed penalty for the active arm once the plate rests in the bin, and its training/eval metrics."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pytest
import torch
from alphanist.env import step_cost
from alphanist.evaluation_plan import evaluation_metrics
from alphanist.runner import AlphaRunner
from test_core import TinyEnv,tiny_config


def test_placement_stage_pays_for_arm_actions_and_a_resting_plate_adds_the_speed_penalty():
    command = torch.tensor([[.5,0,0,0,0,0,1.]]*3)   # the gripper action (last) is never charged
    torque = torch.zeros(3,6)
    speed = torch.tensor([[1.,0,0,0,0,0],[1.,1,0,0,0,0],[2.,0,0,0,0,0]])
    placing = torch.tensor([False,True,True]);placed = torch.tensor([False,False,True])
    weights = dict(control_cost=1e-5,placement_action_cost=3e-3,post_release_speed_cost=1e-3)
    control,action,swing = step_cost(command,speed,torque,placing,placed,weights)
    torch.testing.assert_close(action,torch.tensor([0.,.25*3e-3,.25*3e-3]))
    torch.testing.assert_close(swing,torch.tensor([0.,0.,4e-3]))
    torch.testing.assert_close(control,torch.tensor([2.25e-5,3.25e-5,5.25e-5]))
    # Configs written before these penalties existed keep their original reward.
    _,action,swing = step_cost(command,speed,torque,placing,placed,dict(control_cost=1e-5))
    assert not action.any() and not swing.any()


class PlacingEnv(TinyEnv):
    """Three of four slots hold their plate over the bin, two of them resting on it, while the arm moves at 0.5 rad/s."""

    def step(self,action):
        obs,reward,done,info = super().step(action)
        placing = torch.tensor([True,True,True,False]);placed = torch.tensor([True,True,False,False])
        info.update(placement=placing,placement_action_cost=placing*.02,
                    post_release=placed,arm_speed=torch.full((4,),.5),post_release_cost=placed*.01)
        return obs,reward,done,info


def test_training_metrics_report_arm_speed_and_penalty_after_placement(tmp_path):
    cfg = tiny_config();cfg['training']['total_updates'] = 1
    runner = AlphaRunner(PlacingEnv(),cfg,tmp_path/'run')
    runner.run()
    row = json.loads((runner.run_dir/'metrics.jsonl').read_text().splitlines()[0])
    assert row['post_release_arm_speed'] == pytest.approx(.5)
    # Every step ends every episode in this fake: two placed slots cost 0.01 each per four episodes.
    assert row['post_release_cost_per_episode'] == pytest.approx(.005)
    assert row['placement_arm_speed'] == pytest.approx(.5)
    assert row['placement_action_cost_per_episode'] == pytest.approx(.015)
    plain = AlphaRunner(TinyEnv(),cfg,tmp_path/'plain');plain.run()
    row = json.loads((plain.run_dir/'metrics.jsonl').read_text().splitlines()[0])
    assert row['post_release_arm_speed'] is None and row['post_release_cost_per_episode'] == 0
    assert row['placement_arm_speed'] is None and row['placement_action_cost_per_episode'] == 0


def test_eval_metrics_average_post_release_arm_speed_over_episodes_that_placed():
    rows = [dict(distribution='ordinary',success=True,steps=10,asset='a',post_release_arm_speed=.2,placement_arm_speed=.6),
            dict(distribution='ordinary',success=True,steps=10,asset='a',post_release_arm_speed=.4,placement_arm_speed=.8),
            dict(distribution='ordinary',success=False,steps=20,asset='a',post_release_arm_speed=None,placement_arm_speed=None)]
    metrics = evaluation_metrics(rows)
    assert metrics['eval/post_release_arm_speed/ordinary'] == pytest.approx(.3)
    assert metrics['eval/placement_arm_speed/ordinary'] == pytest.approx(.7)
    assert 'eval/post_release_arm_speed/ordinary' not in evaluation_metrics([rows[2]])
