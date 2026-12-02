"""Unmodified RSL-RL PPO with optimizer-update budgets and local run artifacts."""
from __future__ import annotations
from datetime import datetime
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
import yaml
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.storage.rollout_storage import RolloutStorage
from .curriculum import bank_families, configured_families, file_digest
from .model import make_models
from .learning_rate import make_learning_rate_schedule


def make_algorithm(env, config):
    obs = env.get_observations()
    actor, critic = make_models(obs, config['model'])
    storage = RolloutStorage('rl', env.num_envs, config['training']['rollout_steps'],
                             obs, [env.num_actions], env.device)
    algorithm = PPO(actor, critic, storage, device=env.device, **config['algorithm'])
    cap = config['training'].get('max_learning_rate')
    if cap is not None:
        if not np.isfinite(cap) or cap <= 0 or cap < config['algorithm']['learning_rate']:
            raise ValueError('max_learning_rate must be positive and at least the initial learning rate')
        def cap_learning_rate(optimizer, args, kwargs):
            algorithm.learning_rate = min(algorithm.learning_rate,cap)
            for group in optimizer.param_groups:
                group['lr'] = min(group['lr'],cap)
        algorithm.optimizer.register_step_pre_hook(cap_learning_rate)
    algorithm.optimizer.register_step_post_hook(actor.distribution.project_parameters)
    return algorithm


class AlphaRunner:
    def __init__(self, env, config, run_dir=None):
        self.env, self.config = env, config
        self.families = bank_families(env.bank) if env.bank else configured_families(config['curriculum'])
        self.learning_rate_schedule = make_learning_rate_schedule(config)
        self.algorithm = make_algorithm(env,config)
        self.updates = self.rollouts = self.transitions = 0
        self.episodes_total = self.successes_total = 0
        self.last_log_updates = 0
        self.algorithm.optimizer.register_step_post_hook(self._count_update)
        if self.learning_rate_schedule:
            self.algorithm.optimizer.register_step_pre_hook(self._set_learning_rate)
        now = datetime.now().astimezone()
        self.run_dir = Path(run_dir) if run_dir else Path(config['checkpoint']['root']) / config['task'] / \
            config['model_name'] / now.strftime('%Y%m%d') / now.strftime('%H%M%S')
        self.run_dir.mkdir(parents=True,exist_ok=True)
        (self.run_dir/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        from .configuration import save_assignment
        save_assignment(config,self.run_dir)
        self.metrics = (self.run_dir/'metrics.jsonl').open('a',buffering=1)
        self.bank_digest = file_digest(config['curriculum']['bank']) if env.bank else None
        if env.bank:
            (self.run_dir/'reset_bank_coverage.json').write_text(json.dumps(env.bank.coverage(),indent=2)+'\n')
        (self.run_dir/'provenance.json').write_text(json.dumps(dict(reset_bank_sha256=self.bank_digest,
            architecture='AlphaNIST Figure 3', algorithm='vendored RSL-RL PPO',
            observation_points=env.num_points, actor_and_critic_same_observations=True,
            curriculum_families=list(self.families),
            outcome_geometry=config['env']['outcome'].get('containment_geometry','mesh'),
            budget_unit='optimizer_updates', camera_rendering_during_training=False),indent=2))
        self.wandb = None
        self.wandb_info = None

    def _start_wandb(self):
        cfg = self.config['wandb']
        if cfg['mode'] == 'disabled':
            return
        import wandb
        previous = self.wandb_info
        matching = previous and previous['project'] == cfg['project'] and (
            cfg.get('entity') is None or previous['entity'] == cfg['entity'])
        self.wandb = wandb.init(project=cfg['project'],entity=cfg.get('entity'),
            mode=cfg['mode'],config=self.config,dir=str(self.run_dir),
            name=cfg.get('name') or f"{self.config['model_name']}_{self.run_dir.parent.name}_{self.run_dir.name}",
            group=cfg.get('group'),tags=cfg.get('tags'),job_type='train',save_code=False,
            id=previous['id'] if matching else None,resume='allow' if matching else None)
        self.wandb.define_metric('optimizer_updates')
        self.wandb.define_metric('*',step_metric='optimizer_updates',step_sync=True)
        self.wandb_info = dict(id=self.wandb.id,entity=self.wandb.entity,
            project=self.wandb.project,url=self.wandb.url)
        (self.run_dir/'wandb.json').write_text(json.dumps(self.wandb_info,indent=2)+'\n')
        self.wandb.summary.update(dict(run_directory=str(self.run_dir),
            reset_bank_sha256=self.bank_digest,reset_bank_entries=len(self.env.bank) if self.env.bank else 0,
            rollout_batch_size=self.env.num_envs*self.config['training']['rollout_steps'],
            budget_unit='optimizer_updates',ordinary_start_evaluation_at_end=True))
        print('WANDB_RUN '+json.dumps(self.wandb_info),flush=True)

    def _wandb_metrics(self, metrics):
        losses = metrics['loss']
        data = dict(optimizer_updates=self.updates,**{
            'loss/actor_surrogate':losses['surrogate'],'loss/value':losses['value'],
            'loss/total':losses['surrogate']+self.config['algorithm']['value_loss_coef']*losses['value']-
                         self.config['algorithm']['entropy_coef']*losses['entropy'],
            'policy/entropy':losses['entropy'],'policy/action_std_mean':metrics['action_std_mean'],
            'train/learning_rate':metrics['learning_rate'],'train/rollouts':self.rollouts,
            'train/transitions':self.transitions,'train/episodes_total':self.episodes_total,
            'train/successes_total':self.successes_total,
            'performance/collection_seconds':metrics['collection_seconds'],
            'performance/ppo_seconds':metrics['update_seconds'],
            'performance/transitions_per_second':metrics['total_transitions_per_second'],
            'performance/optimizer_updates_per_second':metrics['optimizer_updates_per_second'],
            'performance/torch_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30
                if self.env.device.startswith('cuda') else 0.})
        episodes, successes = sum(metrics['episodes']),sum(metrics['successes'])
        if episodes:
            data.update({'train/success_rate':successes/episodes,
                'episode/return_mean':metrics['episode_return_mean'],
                'episode/length_controls_mean':metrics['episode_length_mean'],
                'episode/timeouts':metrics['timeouts'],'episode/failures':metrics['failures'],
                'episode/post_release_cost':metrics['post_release_cost_per_episode'],
                'episode/placement_action_cost':metrics['placement_action_cost_per_episode']})
        for key in ('post_release_arm_speed','placement_arm_speed'):
            if metrics.get(key) is not None:
                data[f'policy/{key}'] = metrics[key]
        for family, count, won in zip(self.families,metrics['episodes'],metrics['successes']):
            data[f'curriculum/episodes/{family}'] = count
            if count:
                data[f'curriculum/success_rate/{family}'] = won/count
        data.update(metrics['curriculum'])
        data.update(metrics.get('learning_rate_schedule',{}))
        for key in ('action_saturation_fraction','action_mean_abs','action_std_min','action_std_max'):
            if key in metrics:
                data[f'policy/{key}'] = metrics[key]
        return data

    def _curriculum_metrics(self):
        if self.env.sampler is None:
            return {}
        sampler, bank = self.env.sampler,self.env.bank
        labels = getattr(sampler,'entry_labels',bank.tensors)
        probability = torch.zeros(len(self.families),device=self.env.device)
        probability.scatter_add_(0,labels['family'],sampler.probabilities)
        metrics = {f'curriculum/sampling_probability/{name}':float(p)
                for name,p in zip(self.families,probability)} | {
                    'curriculum/bank_seen_fraction':float((sampler.count > 0).float().mean()),
                    'curriculum/history_count_mean':float(sampler.count.float().mean())}
        for index,name in enumerate(self.families):
            selected = labels['family'] == index
            metrics[f'curriculum/history_success_rate/{name}'] = float(
                sampler.success_sum[selected].sum()/sampler.count[selected].sum().clamp_min(1))
            metrics[f'curriculum/seen_fraction/{name}'] = float((sampler.count[selected] > 0).float().mean())
        return metrics

    def _count_update(self, optimizer, args, kwargs):
        self.updates += 1

    def _set_learning_rate(self, optimizer, args, kwargs):
        rate = self.learning_rate_schedule.value(self.updates)
        self.algorithm.learning_rate = rate
        for group in optimizer.param_groups:
            group['lr'] = rate

    def save(self, name, *, publish=True):
        data = self.algorithm.save() | dict(format='alphanist_dish_ppo_v1',config=self.config,
            updates=self.updates,rollouts=self.rollouts,transitions=self.transitions,
            episodes_total=self.episodes_total,successes_total=self.successes_total,wandb=self.wandb_info,
            reset_bank_sha256=self.bank_digest,sampler=self.env.sampler.state_dict() if self.env.sampler else None,
            learning_rate_schedule=self.learning_rate_schedule.state_dict() if self.learning_rate_schedule else None,
            rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                     numpy=np.random.get_state(),python=random.getstate()))
        path = self.run_dir/name
        temporary = path.with_suffix('.tmp')
        torch.save(data,temporary)
        temporary.replace(path)
        if self.wandb and publish:
            self.wandb.summary['latest_checkpoint'] = str(path)
        return path

    def _evaluate_with_retry(self,checkpoint):
        """A failed eval worker (often a GPU shared with other jobs) is retried once, then skipped."""
        from .console import WorkerError
        from .evaluation_plan import evaluation_output_directory
        from .periodic import evaluate_training_checkpoint
        delay = self.config['evaluation'].get('periodic',{}).get('retry_seconds',60)
        for attempt in (1,2):
            try:
                return evaluate_training_checkpoint(self.config,checkpoint,self.run_dir,self.updates)
            except WorkerError as error:
                # Keep the failed attempt's logs beside the evaluation it would have produced.
                failed = evaluation_output_directory(self.config,self.config['evaluation'],checkpoint,updates=self.updates)
                if failed.exists():
                    suffix = 1
                    while failed.with_name(f'{failed.name}_failed{suffix}').exists():
                        suffix += 1
                    failed.rename(failed.with_name(f'{failed.name}_failed{suffix}'))
                if attempt == 1:
                    print(f'Periodic evaluation failed; retrying in {delay:g} s. {error}',flush=True)
                    time.sleep(delay)
                else:
                    print('ALPHANIST_PERIODIC_EVALUATION_SKIPPED '+json.dumps(dict(
                        optimizer_updates=self.updates,error=str(error))),flush=True)
                    if self.wandb:
                        self.wandb.log({'optimizer_updates':self.updates,'eval/skipped':1})
                    return None

    def _periodic_evaluation(self):
        checkpoint = self.run_dir/f'checkpoint_{self.updates:09d}.pt'
        temporary = not checkpoint.exists()
        if temporary:
            checkpoint = self.save('_periodic_evaluation.pt',publish=False)
        try:
            result = self._evaluate_with_retry(checkpoint)
            if result is None:
                return
            if self.learning_rate_schedule:
                restart = self.learning_rate_schedule.observe_evaluation(result['metrics'],self.updates)
                result['metrics'].update(self.learning_rate_schedule.metrics(self.updates))
                if restart:
                    result['learning_rate_restart'] = restart
                # Preserve evaluation evidence and any restart at retained boundaries.
                if not temporary:
                    self.save(checkpoint.name)
            evaluation_dir = Path(result['output'])
            evaluation_dir.mkdir(parents=True,exist_ok=True)
            (evaluation_dir/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
            with (evaluation_dir.parent/'evaluation_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(result)+'\n')
            if self.wandb:
                self.wandb.summary['latest_evaluation_output'] = str(evaluation_dir)
                data = dict(optimizer_updates=self.updates,**result['metrics'],
                            **{'performance/evaluation_seconds':result['seconds']})
                if self.config['evaluation'].get('periodic',{}).get('upload_videos',False):
                    import wandb
                    for video in result['videos']:
                        key = 'eval/video/'+video['distribution']
                        if key not in data:
                            data[key] = wandb.Video(video['path'],format='mp4')
                self.wandb.log(data)
            print('ALPHANIST_PERIODIC_EVALUATION '+json.dumps(result),flush=True)
        except BaseException:
            # A failed evaluation stops training; keep these weights resumable.
            if temporary:
                checkpoint = checkpoint.replace(self.run_dir/f'checkpoint_{self.updates:09d}.pt')
                temporary = False
                print(f'Periodic evaluation failed. Resumable checkpoint: {checkpoint}',flush=True)
            raise
        finally:
            if temporary:
                checkpoint.unlink(missing_ok=True)

    def load(self,path):
        data = torch.load(path,map_location=self.env.device,weights_only=False)
        if data['format'] != 'alphanist_dish_ppo_v1' or data['reset_bank_sha256'] != self.bank_digest:
            raise ValueError('incompatible checkpoint or modified reset bank')
        self.algorithm.load(data,None,True)
        self.updates,self.rollouts,self.transitions = data['updates'],data['rollouts'],data['transitions']
        self.episodes_total,self.successes_total = data.get('episodes_total',0),data.get('successes_total',0)
        self.wandb_info = data.get('wandb')
        schedule_state = data.get('learning_rate_schedule')
        if bool(self.learning_rate_schedule) != (schedule_state is not None):
            raise ValueError('learning-rate schedule differs from checkpoint; start a fresh run to change its type')
        if self.learning_rate_schedule:
            self.learning_rate_schedule.load_state_dict(schedule_state)
        if self.env.sampler:
            self.env.sampler.load_state_dict(data['sampler'])
        torch.set_rng_state(data['rng']['torch'].cpu())
        if data['rng']['cuda']:
            torch.cuda.set_rng_state_all([v.cpu() for v in data['rng']['cuda']])
        np.random.set_state(data['rng']['numpy'])
        random.setstate(data['rng']['python'])
        self.env.reset()  # Fresh on-policy episodes; never resume stale rollout data.

    def run(self,resume=None):
        if resume:
            self.load(resume)
        elif self.config['training'].get('init_checkpoint'):
            path = Path(self.config['training']['init_checkpoint'])
            data = torch.load(path,map_location=self.env.device,weights_only=False)
            if data.get('format')!='alphanist_dish_ppo_v1':
                raise ValueError('initialization requires an AlphaNIST actor/critic checkpoint')
            self.algorithm.actor.load_state_dict(data['actor_state_dict'])
            self.algorithm.critic.load_state_dict(data['critic_state_dict'])
            (self.run_dir/'initialization.json').write_text(json.dumps(dict(checkpoint=str(path.resolve()),
                source_updates=data['updates'],weights_only=True,fresh_optimizer=True,fresh_curriculum=True),indent=2)+'\n')
        self._start_wandb()
        self.algorithm.train_mode()
        obs = self.env.get_observations()
        total = self.config['training']['total_updates']
        interval = self.config['checkpoint']['every_updates']
        eval_interval = self.config.get('evaluation',{}).get('every_updates',0)
        default_epochs = self.config['algorithm']['num_learning_epochs']
        default_mini = self.config['algorithm']['num_mini_batches']
        episode_return = torch.zeros(self.env.num_envs,device=self.env.device)
        episode_length = torch.zeros_like(episode_return)
        try:
            while self.updates < total:
                start = time.perf_counter()
                successes = torch.zeros(len(self.families),device=self.env.device)
                episodes = torch.zeros_like(successes)
                return_sum = torch.zeros((),device=self.env.device)
                length_sum = torch.zeros_like(return_sum)
                timeout_count = torch.zeros_like(return_sum)
                failure_count = torch.zeros_like(return_sum)
                saturation = torch.zeros_like(return_sum)
                placed_steps = torch.zeros_like(return_sum)
                placed_speed = torch.zeros_like(return_sum)
                placed_cost = torch.zeros_like(return_sum)
                placing_steps = torch.zeros_like(return_sum)
                placing_speed = torch.zeros_like(return_sum)
                placing_cost = torch.zeros_like(return_sum)
                with torch.no_grad():
                    for _ in range(self.config['training']['rollout_steps']):
                        action = self.algorithm.act(obs)
                        saturation += (action.tanh().abs() > .99).float().mean()
                        obs,reward,done,info = self.env.step(action)
                        if not (torch.isfinite(reward).all() and all(torch.isfinite(v).all() for v in obs.values())):
                            raise FloatingPointError('nonfinite simulator rollout')
                        self.algorithm.process_env_step(obs,reward,done,{})
                        episode_return += reward
                        episode_length += 1
                        return_sum += (episode_return*done).sum()
                        length_sum += (episode_length*done).sum()
                        timeout_count += (done & info.get('timeout',torch.zeros_like(done))).sum()
                        failure_count += (done & info.get('failed',torch.zeros_like(done))).sum()
                        if 'post_release' in info:
                            placed_steps += info['post_release'].sum()
                            placed_speed += (info['arm_speed']*info['post_release']).sum()
                            placed_cost += info['post_release_cost'].sum()
                        if 'placement' in info:
                            placing_steps += info['placement'].sum()
                            placing_speed += (info['arm_speed']*info['placement']).sum()
                            placing_cost += info['placement_action_cost'].sum()
                        episode_return.masked_fill_(done,0)
                        episode_length.masked_fill_(done,0)
                        episodes.scatter_add_(0,info['family'],done.float())
                        successes.scatter_add_(0,info['family'],(done & info['success']).float())
                    self.algorithm.compute_returns(obs)
                collection = time.perf_counter()-start
                self.transitions += self.env.num_envs*self.config['training']['rollout_steps']
                remaining = min(total-self.updates,interval-self.updates%interval)
                if eval_interval:
                    remaining = min(remaining,eval_interval-self.updates%eval_interval)
                epochs = min(default_epochs,remaining//default_mini)
                self.algorithm.num_learning_epochs = epochs or 1
                self.algorithm.num_mini_batches = default_mini if epochs else remaining
                start = time.perf_counter()
                loss = self.algorithm.update()
                update_seconds = time.perf_counter()-start
                if not all(np.isfinite(v) for v in loss.values()):
                    raise FloatingPointError(f'nonfinite PPO loss: {loss}')
                self.rollouts += 1
                completed, won = int(episodes.sum()),int(successes.sum())
                self.episodes_total += completed
                self.successes_total += won
                elapsed = collection+update_seconds
                metrics = dict(updates=self.updates,rollouts=self.rollouts,transitions=self.transitions,
                    ppo_epochs=self.algorithm.num_learning_epochs,ppo_minibatches=self.algorithm.num_mini_batches,
                    collection_seconds=collection,update_seconds=update_seconds,
                    transitions_per_second=self.env.num_envs*self.config['training']['rollout_steps']/collection,
                    total_transitions_per_second=self.env.num_envs*self.config['training']['rollout_steps']/elapsed,
                    optimizer_updates_per_second=self.algorithm.num_learning_epochs*self.algorithm.num_mini_batches/elapsed,
                    learning_rate=self.algorithm.learning_rate,loss=loss,
                    episodes=episodes.cpu().tolist(),successes=successes.cpu().tolist(),
                    episodes_total=self.episodes_total,successes_total=self.successes_total,
                    episode_return_mean=float(return_sum)/completed if completed else None,
                    episode_length_mean=float(length_sum)/completed if completed else None,
                    timeouts=int(timeout_count),failures=int(failure_count),
                    post_release_arm_speed=float(placed_speed/placed_steps) if placed_steps else None,
                    post_release_cost_per_episode=float(placed_cost)/completed if completed else None,
                    placement_arm_speed=float(placing_speed/placing_steps) if placing_steps else None,
                    placement_action_cost_per_episode=float(placing_cost)/completed if completed else None,
                    action_std_mean=float(self.algorithm.actor.distribution.std.detach().mean()),
                    action_std_min=float(self.algorithm.actor.distribution.std.detach().amin()),
                    action_std_max=float(self.algorithm.actor.distribution.std.detach().amax()),
                    action_mean_abs=float(self.algorithm.actor.distribution.mean.detach().abs().mean()),
                    action_saturation_fraction=float(saturation)/self.config['training']['rollout_steps'],
                    curriculum=self._curriculum_metrics())
                if self.learning_rate_schedule:
                    metrics['learning_rate_schedule'] = self.learning_rate_schedule.metrics(self.updates)
                self.metrics.write(json.dumps(metrics)+'\n')
                if self.updates-self.last_log_updates >= self.config['training']['log_every_updates'] or self.updates == total:
                    print('ALPHANIST_METRICS '+json.dumps(metrics),flush=True)
                    self.last_log_updates = self.updates
                if self.wandb:
                    self.wandb.log(self._wandb_metrics(metrics))
                if self.updates % interval == 0:
                    self.save(f'checkpoint_{self.updates:09d}.pt')
                if eval_interval and self.updates % eval_interval == 0:
                    self._periodic_evaluation()
            path = self.save('final.pt')
            torch.save(dict(format='alphanist_dish_actor_v1',config=self.config,
                actor_state_dict=self.algorithm.actor.state_dict()),self.run_dir/'policy.pt')
            return path
        finally:
            self.metrics.close()
            if self.wandb:
                self.wandb.finish(exit_code=0 if self.updates >= total else 1)
