"""Cosine decay in optimizer steps, with explicit curriculum-progress restarts."""
from __future__ import annotations
import math
from .curriculum import LEGACY_FAMILIES, configured_families


class CurriculumCosineLR:
    def __init__(self, peak_learning_rate, min_learning_rate, decay_updates,
                 restart_on_curriculum_progress=True, restart_success_rate=.05,
                 restart_min_episodes=12, restart_min_successes=2,
                 restart_confirmations=2, families=LEGACY_FAMILIES):
        if not (math.isfinite(peak_learning_rate) and math.isfinite(min_learning_rate)
                and 0 <= min_learning_rate <= peak_learning_rate and peak_learning_rate > 0):
            raise ValueError('require 0 <= minimum learning rate <= positive finite peak')
        for value in (decay_updates,restart_min_episodes,restart_min_successes,restart_confirmations):
            if not isinstance(value,int) or isinstance(value,bool) or value < 1:
                raise ValueError('cosine duration and curriculum evidence counts must be positive integers')
        if not 0 < restart_success_rate <= 1:
            raise ValueError('restart_success_rate must be in (0,1]')
        self.settings = dict(peak_learning_rate=peak_learning_rate,min_learning_rate=min_learning_rate,
            decay_updates=decay_updates,restart_on_curriculum_progress=restart_on_curriculum_progress,
            restart_success_rate=restart_success_rate,restart_min_episodes=restart_min_episodes,
            restart_min_successes=restart_min_successes,restart_confirmations=restart_confirmations)
        self.families = configured_families({'families': families})
        self.cycle_start_updates = 0
        self.family_index = 0
        self.restart_count = 0
        self.confirmations = [0]*len(self.families)
        self.last_evaluation_updates = -1

    def value(self, updates):
        progress = min(1.,max(0.,(updates-self.cycle_start_updates)/self.settings['decay_updates']))
        minimum, peak = self.settings['min_learning_rate'],self.settings['peak_learning_rate']
        return minimum+(peak-minimum)*.5*(1+math.cos(math.pi*progress))

    def restart(self, family, updates):
        """Advance once per harder family; repeated draws never restart the LR."""
        index = self.families.index(family)
        if updates < self.cycle_start_updates:
            raise ValueError('curriculum restart precedes current cosine cycle')
        if index <= self.family_index:
            return None
        previous = self.families[self.family_index]
        self.family_index, self.cycle_start_updates = index,updates
        self.restart_count += 1
        self.confirmations = [0]*len(self.families)
        return dict(previous_family=previous,family=family,optimizer_updates=updates,
                    peak_learning_rate=self.settings['peak_learning_rate'])

    def observe_evaluation(self, metrics, updates):
        """Use balanced, frozen-policy evaluations to confirm a harder frontier.

        This labels LR cycles only; it does not change SGS or promote environments.
        Absent family results cannot provide evidence of curriculum progress.
        """
        if not self.settings['restart_on_curriculum_progress'] or updates <= self.last_evaluation_updates:
            return None
        self.last_evaluation_updates = updates
        ready = []
        for index in range(self.family_index+1,len(self.families)):
            family = self.families[index]
            episodes = metrics.get(f'eval/balanced/episodes/{family}',0)
            success_rate = metrics.get(f'eval/balanced/success_rate/{family}')
            if episodes < self.settings['restart_min_episodes'] or success_rate is None:
                self.confirmations[index] = 0
                continue
            qualifies = (success_rate >= self.settings['restart_success_rate'] and
                         success_rate*episodes+1e-6 >= self.settings['restart_min_successes'])
            self.confirmations[index] = self.confirmations[index]+1 if qualifies else 0
            if self.confirmations[index] >= self.settings['restart_confirmations']:
                ready.append(index)
        return self.restart(self.families[max(ready)],updates) if ready else None

    def metrics(self, updates):
        return {'train/lr_schedule/family':self.families[self.family_index],
                'train/lr_schedule/restart_count':self.restart_count,
                'train/lr_schedule/cycle_start_updates':self.cycle_start_updates,
                'train/lr_schedule/cycle_updates':updates-self.cycle_start_updates,
                'train/lr_schedule/next_learning_rate':self.value(updates)}

    def state_dict(self):
        return dict(settings=dict(self.settings),cycle_start_updates=self.cycle_start_updates,
                    family_index=self.family_index,restart_count=self.restart_count,
                    confirmations=list(self.confirmations),last_evaluation_updates=self.last_evaluation_updates,
                    families=list(self.families))

    def load_state_dict(self, state):
        if state['settings'] != self.settings:
            raise ValueError('cosine schedule settings differ from checkpoint; resume with its saved settings')
        if tuple(state.get('families',LEGACY_FAMILIES)) != self.families:
            raise ValueError('cosine schedule curriculum families differ from checkpoint')
        self.cycle_start_updates, self.family_index = state['cycle_start_updates'],state['family_index']
        self.restart_count = state['restart_count']
        self.confirmations = list(state['confirmations'])
        self.last_evaluation_updates = state['last_evaluation_updates']


def make_learning_rate_schedule(config):
    settings = dict(config['training'].get('learning_rate_schedule') or {})
    if not settings:
        return None
    if settings.pop('kind',None) != 'cosine':
        raise ValueError('training.learning_rate_schedule.kind must be cosine')
    if config['algorithm'].get('schedule') == 'adaptive':
        raise ValueError('cosine decay requires algorithm.schedule: fixed; KL adaptation would conflict')
    return CurriculumCosineLR(config['algorithm']['learning_rate'],
                             families=configured_families(config.get('curriculum',{})),**settings)
