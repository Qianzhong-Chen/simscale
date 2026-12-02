"""SGS conditioned on fixed plate/bin slots, avoiding dozens of inactive actors."""
from __future__ import annotations
import torch
from .curriculum import SuccessGuidedSampler


class PairedSuccessGuidedSampler(SuccessGuidedSampler):
    def __init__(self,bank,slot_pair_indices,*,success_estimator='entry',pair_refine_min_episodes=32,**kwargs):
        device = kwargs.get('device','cpu')
        self.entry_labels = {key:bank.tensors[key].to(device).clone() for key in
                             ('pair_index','asset_index','family','arm_index')}
        self.cached_size = len(bank)
        # Virtual entries carry sampling identities only, never simulator poses.
        # An ordinary virtual entry requests a fresh layout for its pair/arm.
        for name in bank.metadata.get('procedural_families',[]):
            if name!='ordinary':
                raise ValueError('only ordinary starts currently support procedural resets')
            pairs = torch.arange(len(bank.metadata['pairs']),device=device).repeat_interleave(2)
            labels = dict(pair_index=pairs,asset_index=torch.tensor(bank.metadata['pairs'],device=device)[pairs,0],
                          family=torch.full_like(pairs,bank.families.index(name)),
                          arm_index=torch.arange(len(pairs),device=device)%2)
            self.entry_labels = {key:torch.cat((value,labels[key])) for key,value in self.entry_labels.items()}
        pair = self.entry_labels['pair_index']
        family = self.entry_labels['family']
        groups = (pair*len(bank.families)+family)*2+self.entry_labels['arm_index']
        super().__init__(len(pair),groups=groups,**kwargs)
        if success_estimator not in ('entry','hierarchical') or pair_refine_min_episodes<1:
            raise ValueError('invalid pooled success estimator')
        self.success_estimator,self.pair_refine_min_episodes = success_estimator,pair_refine_min_episodes
        self.plate_groups = self.entry_labels['asset_index']*len(bank.families)+family
        self.pair_groups = pair*len(bank.families)+family
        self.plate_history = SuccessGuidedSampler(len(bank.metadata['dish_ids'])*len(bank.families),**kwargs)
        self.pair_history = SuccessGuidedSampler(len(bank.metadata['pairs'])*len(bank.families),**kwargs)
        self.pair = pair
        self.num_pairs = len(bank.metadata['pairs'])
        counts = torch.bincount(pair,minlength=self.num_pairs)
        width = int(counts.max())
        table = torch.zeros(self.num_pairs,width,dtype=torch.long)
        valid = torch.zeros(self.num_pairs,width,dtype=torch.bool)
        cpu_pair = pair.cpu()
        for index in range(self.num_pairs):
            entries = (cpu_pair==index).nonzero().flatten()
            table[index,:len(entries)] = entries
            valid[index,:len(entries)] = True
        self.entry_table,self.valid = table.to(device),valid.to(device)
        mass = torch.bincount(slot_pair_indices.to(device),minlength=self.num_pairs).float()
        self.pair_mass = mass/mass.sum()

    @property
    def conditional_probabilities(self):
        p = self.success_sum/self.count.clamp_min(1)
        if self.success_estimator=='hierarchical':
            plate = self.plate_history
            p = (plate.success_sum/plate.count.clamp_min(1))[self.plate_groups]
            local = self.pair_history
            count = local.count[self.pair_groups]
            pair_p = (local.success_sum/local.count.clamp_min(1))[self.pair_groups]
            prior = self.pair_refine_min_episodes
            refined = (prior*p+count*pair_p)/(prior+count)
            p = torch.where(count>=prior,refined,p)
        weights = (torch.ones_like(p) if self.uniform else
                   self.floor+((p+self.success_offset)*(1-p)).clamp_min(0).sqrt())
        # Give each family/arm equal base mass despite different numbers of
        # physical snapshots and procedural identities.
        if self.success_estimator=='hierarchical' or self.cached_size!=len(p):
            weights *= self.uniform_probabilities
        sums = torch.zeros(self.num_pairs,device=p.device).scatter_add_(0,self.pair,weights)
        q = weights/sums[self.pair]
        if not self.uniform:
            baseline = self.uniform_probabilities
            sums.zero_().scatter_add_(0,self.pair,baseline)
            q = (1-self.uniform_mix)*q+self.uniform_mix*baseline/sums[self.pair]
        return q

    @property
    def probabilities(self):
        return self.conditional_probabilities*self.pair_mass[self.pair]

    def sample_for_pairs(self,pairs):
        entries = self.entry_table[pairs]
        weights = self.conditional_probabilities[entries]*self.valid[pairs]
        chosen = torch.multinomial(weights,1,generator=self.generator).squeeze(-1)
        return entries.gather(1,chosen[:,None]).squeeze(-1)

    def sample(self,count):
        raise ValueError('fixed-pair SGS requires sample_for_pairs with the resetting slots')

    def update(self,entries,outcomes):
        super().update(entries,outcomes)
        self.plate_history.update(self.plate_groups[entries],outcomes)
        self.pair_history.update(self.pair_groups[entries],outcomes)

    def state_dict(self):
        return super().state_dict() | dict(success_estimator=self.success_estimator,
            pair_refine_min_episodes=self.pair_refine_min_episodes,
            plate_history=self.plate_history.state_dict(),pair_history=self.pair_history.state_dict())

    def load_state_dict(self,state):
        super().load_state_dict(state)
        self.success_estimator = state.get('success_estimator','entry')
        self.pair_refine_min_episodes = state.get('pair_refine_min_episodes',32)
        for name in ('plate_history','pair_history'):
            if name in state:
                getattr(self,name).load_state_dict(state[name])
