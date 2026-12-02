"""Evaluation output routing and independent early termination of batched videos."""
from pathlib import Path
from datetime import datetime
import json
import sys
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pytest
import torch
from tensordict import TensorDict
from alphanist.evaluation_plan import evaluation_output_directory, DEFAULT_OUTPUT_ROOT, DEFAULT_ALGORITHM_NAME
from alphanist.configuration import load_config


@pytest.mark.parametrize('updates,relative',[(5000,'update_000005000'),(None,'20261020/123456')])
def test_all_eval_paths_use_task_algorithm_root_for_periodic_and_manual_eval(tmp_path,updates,relative):
    checkpoint=tmp_path/'rl_ckpt/task/model/20261020/010203/checkpoint.pt'
    evaluation={'output_root':str(tmp_path/'yamlab_output/mvp_dish/rl'),'algorithm_name':'custom_algorithm'}
    path=evaluation_output_directory({'task':'dish','model_name':'policy'},evaluation,checkpoint,
                                     updates=updates,now=datetime(2026,10,20,12,34,56))
    assert path == tmp_path/'yamlab_output/mvp_dish/rl/dish/custom_algorithm/20261020/010203/evaluations'/relative
    config=load_config(Path(__file__).resolve().parents[1]/'config/train.yaml')
    assert config['evaluation']['output_root'] == DEFAULT_OUTPUT_ROOT
    assert config['evaluation']['algorithm_name'] == DEFAULT_ALGORITHM_NAME


def test_old_checkpoint_config_uses_current_evaluation_root(tmp_path):
    checkpoint=tmp_path/'model.pt'
    now=datetime(2026,10,20,12,34,56)
    output=evaluation_output_directory({'task':'dish','model_name':'old_model'},
        {'video_root':'/obsolete/video/path'},checkpoint,now=now)
    assert output == Path(DEFAULT_OUTPUT_ROOT)/'dish/alphanist/20261020/123456/evaluations/20261020/123456'


@pytest.mark.parametrize('periodic,record_video,legacy',[
    (False,True,False),(False,False,False),(True,True,False),(True,False,False),(True,True,True)])
def test_launchers_keep_configs_logs_reports_and_videos_under_one_root(tmp_path,monkeypatch,periodic,record_video,legacy):
    import yaml
    import alphanist.periodic as module
    config=load_config(Path(__file__).resolve().parents[1]/'config/debug.yaml')
    root=tmp_path/'yamlab_output/mvp_dish/rl'
    config['evaluation'].update(output_root=str(root),record_video=record_video)
    if legacy:
        config['evaluation']['periodic'].pop('video_distributions')
        config['evaluation']['periodic'].pop('vary_video_seed')
    checkpoint=tmp_path/'rl_ckpt/20261020/010203/checkpoint.pt'
    checkpoint.parent.mkdir(parents=True)
    torch.save({'config':config},checkpoint)
    calls=[]

    def worker(command,log_path,**kwargs):
        request_path=Path(command[command.index('--config')+1])
        request=load_config(request_path)
        output=Path(request['evaluation']['output_dir'])
        assert request_path.is_relative_to(root) and log_path.is_relative_to(root)
        output.mkdir(parents=True,exist_ok=True)
        log_path.write_text('worker native log\n')
        (output/'resolved_config.yaml').write_text(yaml.safe_dump(request))
        videos=[]
        if request['evaluation']['record_video']:
            for distribution in request['evaluation'].get('distributions',['ordinary']):
                video=output/distribution/'trajectory_0000.mp4'
                video.parent.mkdir()
                video.write_bytes(b'fake MP4')
                videos.append(dict(path=str(video),distribution=distribution))
        report=dict(metrics={'eval/success_rate/ordinary':0.},videos=videos,
                    video_output=str(output) if videos else None)
        (output/'results.json').write_text(json.dumps(report))
        calls.append(output)
        if periodic:
            expected=(['placement','transport_horizontal','transport_vertical','near_grasp','reach','ordinary']
                      if request['evaluation']['record_video'] and not legacy else ['balanced_bank','ordinary'])
            assert request['evaluation']['distributions'] == expected
            assert kwargs['total'] == request['evaluation']['trajectories']*len(expected)
            assert request['evaluation']['seed'] == config['evaluation']['seed']+(
                5000 if request['evaluation']['record_video'] and not legacy else 0)
        return dict(output=str(output))

    monkeypatch.setattr(module,'run_worker',worker)
    result=(module.evaluate_training_checkpoint(config,checkpoint,checkpoint.parent,5000) if periodic else
            module.evaluate_checkpoint(config,checkpoint))
    destination=Path(result['output'])
    assert destination.is_relative_to(root/config['task']/'alphanist')
    assert not (checkpoint.parent/'evaluations').exists()
    assert not (checkpoint.parent/'evaluation.log').exists()
    assert len(calls) == (2 if periodic and record_video else 1)
    assert all((path/'results.json').exists() and (path/'resolved_config.yaml').exists() for path in calls)
    assert len(list(destination.glob('*.log'))) == len(calls)
    assert len(list(destination.glob('*config.yaml'))) == len(calls)+(not periodic)
    assert len(list(destination.rglob('*.mp4'))) == (2 if legacy else 6 if periodic else 1)*int(record_video)


@pytest.mark.parametrize('failing_phase',['videos','metrics'])
def test_periodic_video_failure_is_reported_but_metric_failure_stops(tmp_path,monkeypatch,failing_phase):
    import alphanist.periodic as module
    from alphanist.console import WorkerError
    config=load_config(Path(__file__).resolve().parents[1]/'config/debug.yaml')
    config['evaluation'].update(output_root=str(tmp_path/'yamlab_output'),record_video=True)
    checkpoint=tmp_path/'rl_ckpt/20261020/010203/checkpoint.pt'

    def worker(command,log_path,**kwargs):
        output=Path(load_config(Path(command[command.index('--config')+1]))['evaluation']['output_dir'])
        if output.name == failing_phase:
            raise WorkerError(f'Eval worker exited with code 1. RuntimeError: broken scene\nFull log: {log_path}')
        output.mkdir(parents=True)
        (output/'results.json').write_text(json.dumps(dict(metrics={'eval/success_rate/ordinary':.5})))
        return dict(output=str(output))

    monkeypatch.setattr(module,'run_worker',worker)
    if failing_phase == 'metrics':
        with pytest.raises(WorkerError,match='broken scene'):
            module.evaluate_training_checkpoint(config,checkpoint,checkpoint.parent,5000)
        return
    result=module.evaluate_training_checkpoint(config,checkpoint,checkpoint.parent,5000)
    assert result['metrics'] == {'eval/success_rate/ordinary':.5}
    assert result['videos'] == [] and result['video_output'] is None
    assert 'broken scene' in result['video_error'] and 'videos.log' in result['video_error']


@pytest.mark.parametrize('record_video,success_without_done,distribution',[
    (True,False,'ordinary'),(True,True,'ordinary'),(False,False,'ordinary'),
    (True,False,'placement'),(True,False,'transport'),(True,False,'near_grasp')])
def test_success_stops_episode_and_video_before_horizon_while_other_slots_continue(
        tmp_path,monkeypatch,record_video,success_without_done,distribution):
    import alphanist.evaluation as module
    envs,actors,writers=[],[],{}

    class FakeEnv:
        device,num_actions,max_episode_length,dt='cpu',7,750,.04
        bank,sampler=None,None
        def __init__(self,config,curriculum,**kwargs):
            self.num_envs=config['num_envs'];self.assets=config['dish_ids']
            self.finished=torch.zeros(self.num_envs,dtype=torch.bool)
            self.episode_length_buf=torch.zeros(self.num_envs,dtype=torch.long)
            self.bank_entries=torch.full((self.num_envs,),-1)
            self.asset_index=torch.arange(self.num_envs)
            if curriculum is not None:
                self.bank=types.SimpleNamespace(metadata={'dish_ids':self.assets},tensors=dict(
                    family=torch.arange(4).repeat_interleave(len(self.assets)),
                    asset_index=torch.arange(len(self.assets)).repeat(4)))
            self.actions=[];self.render_calls=0
            pixels=torch.zeros(self.num_envs,8,8,4,dtype=torch.uint8)
            self.scene={'top_camera':types.SimpleNamespace(data=types.SimpleNamespace(output={'rgb':pixels}))}
            self.sim=types.SimpleNamespace(render=self.render)
            envs.append(self)
        def render(self): self.render_calls+=1
        def get_observations(self):
            return TensorDict({'point_cloud':torch.zeros(self.num_envs,8,3),
                               'proprio':torch.zeros(self.num_envs,30)},[self.num_envs])
        def reset(self,*,ordinary=False,asset_indices=None,bank_entries=None):
            if ordinary:
                self.asset_index=asset_indices
            else:
                self.bank_entries=bank_entries.clone()
                self.asset_index=self.bank.tensors['asset_index'][bank_entries]
            self.finished.zero_();self.episode_length_buf.zero_()
        def step(self,actions):
            self.actions.append(actions.clone())
            self.episode_length_buf+=~self.finished
            success=torch.tensor([self.episode_length_buf[0]>=2,False])
            failed=torch.tensor([False,self.episode_length_buf[1]>=5])
            done=(success|failed)&~self.finished
            if success_without_done:done[0]=False
            self.finished|=done
            return self.get_observations(),success.float(),done,{
                'success':success,'failed':failed,'timeout':torch.zeros(2,dtype=torch.bool),
                'family':self.bank.tensors['family'][self.bank_entries] if self.bank else torch.full((2,),3),
                'checks':{'inside':success}}

    class FakeActor(torch.nn.Module):
        def __init__(self): super().__init__();self.batch_sizes=[];actors.append(self)
        def forward(self,obs,**kwargs):
            self.batch_sizes.append(obs.batch_size[0])
            return torch.ones(obs.batch_size[0],7)

    class FakeVideo:
        def __init__(self,path,shape,fps):
            self.path=path;self.frames=0;self.closed=False;writers[path]=self
        def write(self,frame):
            assert not self.closed
            self.frames+=1
        def close(self):self.closed=True

    def probe(path):
        writer=writers[path];assert writer.closed
        return {'codec_name':'h264','pix_fmt':'yuv420p','width':8,'height':8,
                'nb_read_frames':str(writer.frames)}
    monkeypatch.setattr(module,'AlphaDishEnv',FakeEnv)
    monkeypatch.setattr(module,'make_actor',lambda *args:FakeActor())
    monkeypatch.setattr(module,'RGBVideo',FakeVideo)
    monkeypatch.setattr(module,'probe_video',probe)
    config=load_config(Path(__file__).resolve().parents[1]/'config/debug.yaml')
    config['evaluation'].update(num_envs=2,trajectories=2,record_video=record_video,
        distributions=[distribution],output_root=str(tmp_path/'yamlab_output/mvp_dish/rl'))
    # This regression exercises the legacy evaluator through a fake CPU scene.
    config['env'].pop('_assets',None)
    config['env'].pop('assets_assignment',None)
    checkpoint=tmp_path/'rl_ckpt/20261020/010203/policy.pt'
    checkpoint.parent.mkdir(parents=True)
    torch.save({'format':'alphanist_dish_actor_v1','config':config,'actor_state_dict':{}},checkpoint)
    output=module.evaluate(config,checkpoint)
    assert output.is_relative_to(tmp_path/'yamlab_output/mvp_dish/rl'/config['task']/'alphanist')
    assert (output/'resolved_config.yaml').exists()
    assert not (checkpoint.parent/'evaluations').exists()
    report=json.loads((output/'results.json').read_text())
    rows=sorted(report['trajectories'],key=lambda r:r['trajectory'])
    assert all(r['distribution'] == distribution and r['family'] == distribution for r in rows)
    assert [r['steps'] for r in rows] == [2,5]
    assert [r['termination'] for r in rows] == ['success','failure']
    assert [r['seconds'] for r in rows] == pytest.approx([.08,.20])
    assert len(envs[0].actions)==5 and envs[0].finished.all()
    assert actors[0].batch_sizes == [2,2,1,1,1]
    assert all(action[0].eq(0).all() for action in envs[0].actions[2:])
    if record_video:
        assert sorted(v.frames for v in writers.values()) == [2,5]
        assert all(v.closed for v in writers.values())
        assert [r['video_frames'] for r in rows] == [2,5]
        assert all(Path(r['video']).is_relative_to(output) for r in rows)
        assert all(Path(r['video']).parent.name == distribution for r in rows)
        assert (Path(report['video_output'])/'results.json').exists()
        assert envs[0].render_calls==5
    else:
        assert not writers and report['video_output'] is None
        assert envs[0].render_calls==0
        assert output.exists()  # Camera-free metrics share the same external evaluation root.
