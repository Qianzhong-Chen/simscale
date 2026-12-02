"""BC trajectory warmup followed by fresh, masked RSL-RL PPO rollouts."""
from __future__ import annotations
import random
import time
import numpy as np
import torch
from tensordict import TensorDict

from rsl_rl.algorithms.dish_ppo import DishPPO
from rsl_rl.storage.chunk_replay import ChunkReplay  # supervised BC dataset only
from rsl_rl.utils.dish_rewards import masked_mse, tracking_weight, chunk_return
from rsl_rl.utils.dish_utils import (ActionTransform, RunLogger, encode_observations,
                                     evaluation_output_dir, load_trainable)


class DishPPORunner:
    def __init__(self, env, reference, model, config, run_dir=None):
        self.env, self.reference, self.model, self.config = env, reference, model, config
        self.device = next(model.actor.parameters()).device
        self.transform = ActionTransform(config['actions'], self.device)
        self.algorithm = DishPPO(model, config['algorithm'], env.num_envs,
                                 config['training']['rollout_steps'], self.device)
        self.algorithm.on_step = self._on_step
        self.logger = RunLogger(config, run_dir)
        self.env_steps = self.bc_updates = self.completed_trajectories = 0
        self.phase, self.rollout_weight = 'bc', config['reward']['initial_weight']

    @property
    def train_step(self):
        return self.algorithm.updates

    def log(self, metrics, phase='rl'):
        self.logger.write(dict(metrics, bc_updates=self.bc_updates), self.train_step,
                          phase=phase, env_steps=self.env_steps)

    def encode(self, observations):
        return encode_observations(self.model, observations, self.device)

    def collect_bc(self):
        cache = self.config['warmup'].get('cache', {})
        if cache.get('load'):
            from rsl_rl.storage.vla_warmup_cache import load_bc_cache
            return load_bc_cache(self, cache['load'])
        recorder = None
        if cache.get('save', False):
            from rsl_rl.storage.vla_warmup_cache import VLAWarmupCache
            recorder = VLAWarmupCache(self.config, server_metadata=self.reference.metadata)
        try:
            data = self._collect_bc(recorder)
            if recorder:
                path = recorder.finish()
                self.log({'cache': str(path)}, 'bc_cache_saved')
            return data
        except BaseException:
            if recorder:
                recorder.abort()
            raise

    def _collect_bc(self, recorder=None):
        env, cfg = self.env, self.config['warmup']
        capacity = min(cfg['capacity'], cfg['trajectories']*((env.episode_steps+self.model.chunk_size-1)//self.model.chunk_size))
        training, validation = ChunkReplay(capacity), ChunkReplay(capacity)
        total, launched = cfg['trajectories'], 0
        held_count = min(total-1, max(1, round(total*cfg['validation_fraction']))) if total > 1 and cfg['validation_fraction'] else 0
        held = set(np.random.default_rng(self.config['env']['seed']).choice(total, held_count, replace=False).tolist())
        while launched < total:
            count = min(env.num_envs, total-launched)
            env.reset(count)
            if recorder:
                recorder.start_wave(env, count)
            while env.running.any():
                ids = np.flatnonzero(env.running)
                obs = env.observations()
                selected = [obs[i] for i in ids]
                state = self.encode(selected)
                targets = self.transform.normalize(torch.from_numpy(self.reference.actions(selected)).to(self.device))
                raw = np.zeros((env.num_envs, self.model.chunk_size, 14), np.float32)
                raw[ids] = self.transform.denormalize(targets).cpu().numpy()
                if recorder:
                    recorder.start_chunk()
                    result = env.step_chunk(raw, render_mode='dense',
                        before_step_callback=lambda e, j, active: recorder.before_control(e, j, active, raw),
                        frame_callback=recorder.after_control)
                else:
                    result = env.step_chunk(raw)
                valid = torch.from_numpy(result['valid'][ids]).to(self.device)
                for is_held, buffer in ((False, training), (True, validation)):
                    keep = torch.tensor([(launched+int(i) in held) == is_held for i in ids], device=self.device)
                    buffer.add(state=state[keep], actions=targets[keep], valid=valid[keep])
            if recorder:
                recorder.finish_wave(env)
            launched += count
            self.completed_trajectories = launched
            self.log(dict(trajectories=launched, requested_trajectories=total,
                train_chunks=len(training), validation_chunks=len(validation)), 'bc_collect')
        return training, validation

    def warmup(self):
        training, validation = self.collect_bc()
        if not len(training):
            raise RuntimeError('no BC training data')
        self.model.train()
        for index in range(self.bc_updates, self.config['warmup']['updates']):
            metrics = self.algorithm.bc_update(training.sample(self.config['training']['batch_size'], self.device))
            self.bc_updates = index+1
            if index == 0 or self.bc_updates % self.config['training']['log_every_updates'] == 0:
                if len(validation):
                    batch = validation.sample(self.config['training']['batch_size'], self.device)
                    with torch.no_grad():
                        metrics['validation/action_mse'] = float(masked_mse(
                            self.model.policy_chunk(batch['state']), batch['actions'], batch['valid']))
                self.log(metrics, 'bc')
        if self.algorithm.storage.step:
            raise AssertionError('BC data must never enter the PPO rollout')
        self.phase = 'rl'
        self.save('bc_complete.pt')

    def _observe(self):
        env, model = self.env, self.model
        ids = np.flatnonzero(env.running)
        state = torch.zeros(env.num_envs, model.state_dim, device=self.device)
        if len(ids):
            observations = env.observations()
            state[torch.as_tensor(ids, device=self.device)] = self.encode([observations[i] for i in ids])
        return TensorDict({'policy': state,
            'privileged': torch.from_numpy(env.privileged_state()).to(self.device),
            'action_mask': torch.zeros(env.num_envs, model.chunk_dim, device=self.device)}, [env.num_envs])

    @torch.no_grad()
    def collect_rollout(self):
        env, model, algo = self.env, self.model, self.algorithm
        if algo.storage.step:
            raise RuntimeError('PPO must discard the previous rollout before collecting again')
        self.rollout_weight = tracking_weight(self.train_step, self.config['reward'])
        controls = successes = completed = 0
        tracking_total = 0.
        for _ in range(self.config['training']['rollout_steps']):
            if not env.running.any():
                env.reset()
            ids = np.flatnonzero(env.running)
            obs = self._observe()
            # These masks will be replaced by the actually executed prefixes.
            obs['action_mask'][torch.as_tensor(ids, device=self.device)] = 1
            latent = algo.act(obs)
            actions = latent.tanh().reshape(env.num_envs, model.chunk_size, model.action_dim)
            tracking = torch.zeros(env.num_envs, model.chunk_size, device=self.device)
            if self.rollout_weight > 0:
                observations = env.observations()
                reference = self.transform.normalize(torch.from_numpy(
                    self.reference.actions([observations[i] for i in ids])).to(self.device))
                tracking[torch.as_tensor(ids, device=self.device)] = -(actions[ids]-reference).square().mean(-1)
            result = env.step_chunk(self.transform.denormalize(actions).cpu().numpy())
            valid = torch.from_numpy(result['valid']).to(self.device)
            success = torch.from_numpy(result['success']).to(self.device)
            done = torch.from_numpy(result['done']).to(self.device)
            rewards = chunk_return(tracking, success, valid, self.rollout_weight,
                                   algo.gamma, model.chunk_size)
            algo.record_chunk(rewards, done, valid)
            controls += int(valid.sum())
            successes += int(success.sum())
            completed += int(done[torch.as_tensor(ids, device=self.device)].sum())
            tracking_total += float((tracking*valid).sum()/model.chunk_size)
        # This observation precedes any next reset; terminal values are masked by GAE.
        algo.compute_returns(self._observe())
        self.env_steps += controls
        self.log({'rollout/iteration': algo.rollouts+1, 'rollout/valid_chunks': int(algo.storage.active.sum()),
            'rollout/controls': controls, 'rollout/completed_trajectories': completed,
            'reward/tracking_weight': self.rollout_weight, 'reward/tracking': self.rollout_weight*tracking_total,
            'reward/success': successes, 'reward/total': self.rollout_weight*tracking_total+successes}, 'rollout')

    def _on_step(self, metrics):
        if self.train_step % self.config['training']['log_every_updates'] == 0:
            self.log(dict(metrics, **{'reward/tracking_weight_used': self.rollout_weight,
                'tracking_weight_schedule': tracking_weight(self.train_step, self.config['reward'])}))
        if self.train_step % self.config['checkpoint']['every_updates'] == 0:
            self.save(f'step_{self.train_step:010d}.pt')

    def online(self):
        self.model.train()
        start = time.perf_counter()
        while self.train_step < self.config['training']['total_updates']:
            self.collect_rollout()
            self.algorithm.update(self.config['training']['total_updates']-self.train_step)
            if self.algorithm.storage.step or self.algorithm.storage.active.any():
                raise AssertionError('PPO retained stale rollout transitions')
        self.log({'training/seconds': time.perf_counter()-start,
                  'tracking_weight_schedule': tracking_weight(self.train_step, self.config['reward'])}, 'rl_complete')
        return self.save('final.pt')

    def save(self, name):
        path = self.logger.run_dir/name
        temporary = path.with_suffix('.tmp')
        torch.save(dict(format_version=3, algorithm_name='ppo', step_unit='policy_update',
            train_step=self.train_step, config=self.config,
            model={key: value for key, value in self.model.state_dict().items() if not key.startswith('encoder.')},
            actor=self.model.actor_state_dict(), algorithm=self.algorithm.state_dict(),
            env_steps=self.env_steps, bc_updates=self.bc_updates, phase=self.phase,
            completed_trajectories=self.completed_trajectories,
            rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])), temporary)
        temporary.replace(path)
        self.log({'checkpoint': str(path)}, 'checkpoint')
        return path

    def export_actor(self):
        path = self.logger.run_dir/'policy.pt'
        temporary = path.with_suffix('.tmp')
        torch.save(dict(algorithm_name='ppo', step_unit='policy_update', train_step=self.train_step,
            config=self.config, actor=self.model.actor_state_dict(), env_steps=self.env_steps,
            bc_updates=self.bc_updates), temporary)
        temporary.replace(path)
        return path

    def resume(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint.get('algorithm_name') != 'ppo':
            raise ValueError('PPO requires a PPO checkpoint; old QC-FQL checkpoints cannot resume PPO')
        load_trainable(self.model, checkpoint['model'])
        self.algorithm.load_state_dict(checkpoint['algorithm'])
        if self.train_step != checkpoint['train_step']:
            raise ValueError('checkpoint policy update counters disagree')
        for key in ('env_steps', 'bc_updates', 'phase', 'completed_trajectories'):
            setattr(self, key, checkpoint[key])
        rng = checkpoint['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        if torch.cuda.is_available() and rng['cuda']:
            torch.cuda.set_rng_state_all([item.cpu() for item in rng['cuda']])
        self.log({'resumed_from': str(path), 'rollout_restarted_empty': True}, 'resume')

    def run(self, resume=None):
        try:
            if resume:
                self.resume(resume)
            if self.phase == 'bc':
                self.warmup()
            final = self.online()
            self.export_actor()
            self.reference.close()
            if self.config['evaluation']['at_end']:
                from rsl_rl.models.visual_motor_ppo import VisualMotorPPOActor
                from rsl_rl.runners.dish_evaluation import evaluate
                actor_config = {key: value for key, value in self.config['model'].items()
                                if key not in ('critic_hidden_dims', 'privileged_dim', 'num_critics')}
                actor = VisualMotorPPOActor(**actor_config, vision_model=self.model.encoder.vision_model).to(self.device)
                load_trainable(actor, self.model.actor_state_dict())
                output = evaluation_output_dir(self.logger.run_dir, 'automatic')
                metrics = evaluate(self.env, actor, self.config, output, source='automatic',
                                   record_video=self.config['evaluation'].get('record_video', True))
                self.log(dict(metrics, evaluation_dir=str(output)), 'eval')
                if metrics['eval/success_rate'] > 0:
                    import shutil
                    shutil.copyfile(final, self.logger.run_dir/'best.pt')
            return final
        except BaseException as exc:
            self.log({'error': f'{type(exc).__name__}: {exc}'}, 'error')
            raise
        finally:
            self.logger.close()
