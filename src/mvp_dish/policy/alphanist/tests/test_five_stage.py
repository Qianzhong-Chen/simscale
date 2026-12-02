"""Five-stage bank encoding, sampling, evaluation and PPO metric accounting."""
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pytest
import torch
from alphanist.curriculum import FAMILIES, LEGACY_FAMILIES, ResetBank, SuccessGuidedSampler
from alphanist.evaluation_plan import reset_plan, evaluation_metrics
from alphanist.learning_rate import CurriculumCosineLR
from alphanist.runner import AlphaRunner
from alphanist.prepare import validate_restored_grasps
from test_core import TinyEnv, tiny_config
from test_next_run import small_bank


def test_five_stage_bank_round_trip_and_coverage(tmp_path):
    bank = small_bank(FAMILIES)
    path = tmp_path/'bank.pt'
    bank.save(path)
    restored = ResetBank.load(path)
    assert restored.families == FAMILIES and len(restored) == 30
    assert len(restored.coverage()['groups']) == 10
    state = dict(format='alphanist_dish_reset_v1',metadata=bank.metadata,
                 tensors={k:v[bank.tensors['family'] != 2] for k,v in bank.tensors.items()})
    with pytest.raises(ValueError,match='lacks validated curriculum'):
        ResetBank(state)


@pytest.mark.parametrize('family',FAMILIES[:-1])
def test_explicit_family_eval_uses_bank_encoding_and_balances_shapes(family):
    bank = small_bank(FAMILIES)
    plan = reset_plan(bank,family,4,100)
    assert (bank.tensors['family'][plan] == bank.families.index(family)).all()
    assert torch.bincount(bank.tensors['asset_index'][plan]).tolist() == [2,2]
    assert len(plan.unique()) == 4
    assert torch.equal(plan,reset_plan(bank,family,4,100))


def test_legacy_transport_alias_preserves_old_bank_meaning_without_inventing_vertical_states():
    bank = small_bank()
    assert bank.families == LEGACY_FAMILIES
    torch.testing.assert_close(reset_plan(bank,'transport_horizontal',4,100),
                               reset_plan(bank,'transport',4,100))
    with pytest.raises(ValueError,match='no entries for transport_vertical'):
        reset_plan(bank,'transport_vertical',4,100)
    current = small_bank(FAMILIES)
    torch.testing.assert_close(reset_plan(current,'transport',4,100),
                               reset_plan(current,'transport_horizontal',4,100))


def test_sampling_reserves_four_percent_per_family_when_only_ordinary_is_unsolved():
    bank = small_bank(FAMILIES)
    groups = bank.tensors['family']*2+bank.tensors['asset_index']
    sampler = SuccessGuidedSampler(len(bank),history=2,uniform_mix=.2,groups=groups,success_offset=.05)
    sampler.update(torch.arange(len(bank)),bank.tensors['family'] != FAMILIES.index('ordinary'))
    masses = torch.zeros(5).scatter_add_(0,bank.tensors['family'],sampler.probabilities)
    assert (masses >= .04-1e-6).all()
    assert .83 < masses[-1] < .84
    assert masses.sum() == pytest.approx(1.)


def test_cosine_restart_and_resume_distinguish_horizontal_from_vertical():
    schedule = CurriculumCosineLR(1e-4,1e-5,100,families=FAMILIES,restart_min_episodes=9)
    schedule.restart('transport_horizontal',100)
    evidence = {'eval/balanced/episodes/transport_vertical':9,
                'eval/balanced/success_rate/transport_vertical':2/9}
    assert schedule.observe_evaluation(evidence,5000) is None
    restored = CurriculumCosineLR(1e-4,1e-5,100,families=FAMILIES,restart_min_episodes=9)
    restored.load_state_dict(copy.deepcopy(schedule.state_dict()))
    assert restored.observe_evaluation(evidence,10000)['family'] == 'transport_vertical'
    assert restored.family_index == 2
    legacy = CurriculumCosineLR(1e-4,1e-5,100,restart_min_episodes=9)
    with pytest.raises(ValueError,match='curriculum families differ'):
        legacy.load_state_dict(schedule.state_dict())


def test_all_five_families_appear_in_eval_metrics_even_with_zero_success():
    rows = [dict(distribution='balanced_bank',family=f,asset='plate',steps=30,success=False,checks={})
            for f in FAMILIES]
    metrics = evaluation_metrics(rows)
    assert all(metrics[f'eval/balanced/success_rate/{f}'] == 0. for f in FAMILIES)


def test_runner_accounts_for_new_family_indices_without_four_stage_assumptions(tmp_path):
    class FiveStageEnv(TinyEnv):
        def step(self,action):
            obs,reward,done,info = super().step(action)
            info['family'] = torch.tensor([1,2,3,4])
            return obs,reward,done,info
    config = tiny_config()
    config['curriculum']['families'] = list(FAMILIES)
    runner = AlphaRunner(FiveStageEnv(),config,tmp_path/'run')
    runner.run()
    row = json.loads((runner.run_dir/'metrics.jsonl').read_text().splitlines()[-1])
    metrics = runner._wandb_metrics(row)
    assert len(row['episodes']) == 5
    assert metrics['curriculum/success_rate/transport_vertical'] == 1.
    assert metrics['curriculum/success_rate/ordinary'] == 1.


def test_cross_slot_grasp_validation_maps_failure_back_to_original_candidate(monkeypatch):
    import alphanist.prepare as module
    class Env:
        num_envs,device = 6,'cpu'
        env_ids = torch.arange(6)
        def restore(self,snapshot):
            self.restored = snapshot
    env = Env()
    placements = []
    def held(env,*args):
        placements.append(env.restored['candidate'].clone())
        # Candidate 4 is fragile only when restored in another slot.
        return ~((env.restored['candidate'] == 4) & (env.env_ids != 4))
    monkeypatch.setattr(module,'held_mask',held)
    valid = validate_restored_grasps(env,{'candidate':torch.arange(6)},
        dict(held_validation_permutations=2,held_validation_seconds=.4,max_held_drift=.018))
    assert len(placements) == 2 and not torch.equal(placements[0],placements[1])
    assert valid.tolist() == [True,True,True,True,False,True]
