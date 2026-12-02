"""Full simulator reset bank and configurable AlphaNIST sampling weights."""
from __future__ import annotations
from pathlib import Path
import hashlib
import math
import torch

LEGACY_FAMILIES = ('placement', 'transport', 'near_grasp', 'ordinary')
FAMILIES = ('placement', 'transport_horizontal', 'transport_vertical', 'near_grasp', 'ordinary')
REACH_FAMILIES = (*FAMILIES[:-1], 'reach', 'ordinary')


def configured_families(curriculum):
    """Absent metadata/config keeps the original four-stage integer encoding."""
    families = tuple(curriculum.get('families', LEGACY_FAMILIES))
    if families not in (LEGACY_FAMILIES, FAMILIES, REACH_FAMILIES):
        raise ValueError('curriculum families must use a supported four, five or six-stage order')
    return families


def bank_families(bank):
    return configured_families(bank.metadata)


class SuccessGuidedSampler:
    def __init__(self, size, history=100, floor=1e-4, device='cpu', seed=42, uniform=False,
                 uniform_mix=0., groups=None, success_offset=0.):
        if size < 1 or history < 1 or floor <= 0 or not 0 <= uniform_mix <= 1:
            raise ValueError('invalid sampler configuration')
        if not math.isfinite(success_offset) or success_offset < 0:
            raise ValueError('success_offset must be finite and nonnegative')
        self.history = torch.zeros(size, history, dtype=torch.bool, device=device)
        self.pointer = torch.zeros(size, dtype=torch.long, device=device)
        self.count = torch.zeros_like(self.pointer)
        self.success_sum = torch.zeros(size, device=device)
        self.floor, self.uniform = floor, uniform
        self.uniform_mix = uniform_mix
        self.success_offset = success_offset
        self.uniform_probabilities = torch.full((size,),1/size,device=device)
        if groups is not None:
            groups = torch.as_tensor(groups,device=device)
            if groups.shape != (size,):
                raise ValueError('one exploration group is required per bank entry')
            _, inverse, counts = torch.unique(groups,return_inverse=True,return_counts=True)
            baseline = counts[inverse].float().reciprocal()
            self.uniform_probabilities = baseline/baseline.sum()
        self.generator = torch.Generator(device=device).manual_seed(seed)

    @property
    def probabilities(self):
        p = self.success_sum / self.count.clamp_min(1)
        weights = (torch.ones_like(p) if self.uniform else
                   self.floor + ((p+self.success_offset)*(1-p)).clamp_min(0).sqrt())
        probability = weights / weights.sum()
        if not self.uniform:
            probability = (1-self.uniform_mix)*probability+self.uniform_mix*self.uniform_probabilities
        return probability

    def sample(self, count):
        return torch.multinomial(self.probabilities, count, replacement=True, generator=self.generator)

    def update(self, entries, outcomes):
        """Record every episode, including simultaneous repeats of a bank entry."""
        entries = entries.long()
        if entries.numel() == 0:
            return
        order = torch.argsort(entries, stable=True)
        ids, y = entries[order], outcomes[order].bool()
        position = torch.arange(len(ids), device=ids.device)
        first = torch.ones_like(ids, dtype=torch.bool)
        first[1:] = ids[1:] != ids[:-1]
        group_start = torch.where(first, position, 0).cummax(0).values
        rank = position-group_start
        counts = torch.bincount(ids, minlength=len(self.pointer))
        # For >H simultaneous episodes of one entry, keep exactly the latest H.
        keep = rank >= counts[ids]-self.history.shape[1]
        slots = (self.pointer[ids]+rank) % self.history.shape[1]
        self.history[ids[keep], slots[keep]] = y[keep]
        unique = ids[first]
        self.pointer[unique] = (self.pointer[unique]+counts[unique]) % self.history.shape[1]
        self.count[unique] = (self.count[unique]+counts[unique]).clamp_max(self.history.shape[1])
        self.success_sum[unique] = self.history[unique].sum(-1).float()

    def state_dict(self):
        return {key: getattr(self, key) for key in ('history', 'pointer', 'count', 'success_sum', 'floor', 'uniform')} | {
            'generator_state': self.generator.get_state(), 'uniform_mix':self.uniform_mix,
            'success_offset':self.success_offset}

    def load_state_dict(self, state):
        # Checkpoints from the original kernel must retain their old probabilities.
        success_offset = state.get('success_offset',0.)
        if not math.isfinite(success_offset) or success_offset < 0:
            raise ValueError('success_offset must be finite and nonnegative')
        for key in ('history', 'pointer', 'count', 'success_sum'):
            target = getattr(self, key)
            if state[key].shape != target.shape:
                raise ValueError('sampler and reset bank configuration mismatch')
            target.copy_(state[key])
        self.floor, self.uniform = state['floor'], state['uniform']
        self.uniform_mix = state.get('uniform_mix',0.)
        self.success_offset = success_offset
        self.generator.set_state(state['generator_state'].cpu())


class ResetBank:
    def __init__(self, state, device='cpu', require_all=True):
        self.format = state.get('format')
        if self.format not in ('alphanist_dish_reset_v1','alphanist_dish_reset_v2'):
            raise ValueError('not an AlphaNIST full simulator reset bank')
        self.metadata = state['metadata']
        self.families = bank_families(self)
        self.tensors = {k: v.to(device) for k, v in state['tensors'].items()}
        size = len(self.tensors['asset_index'])
        if size < 1 or any(len(v) != size for v in self.tensors.values()):
            raise ValueError('inconsistent/empty reset bank')
        for key in ('joint_pos', 'joint_vel', 'joint_target', 'object_state'):
            if not torch.isfinite(self.tensors[key]).all():
                raise ValueError(f'nonfinite reset bank {key}')
        if self.tensors['object_state'].shape != (size,13):
            raise ValueError('reset bank needs complete 13D object states')
        if not torch.allclose(self.tensors['object_state'][:,3:7].norm(dim=-1),
                              torch.ones(size,device=device),atol=.001):
            raise ValueError('reset bank has invalid object quaternions')
        if self.format=='alphanist_dish_reset_v2':
            for key in ('pair_index','bin_index','arm_index','bin_state','pickup_position'):
                if key not in self.tensors:
                    raise ValueError(f'multi-asset reset bank lacks {key}')
            if self.tensors['bin_state'].shape!=(size,13) or self.tensors['pickup_position'].shape!=(size,3):
                raise ValueError('invalid multi-asset bin/pickup states')
            if not torch.isfinite(self.tensors['bin_state']).all():
                raise ValueError('nonfinite bin states')
            pairs = torch.tensor(self.metadata['pairs'],device=device,dtype=torch.long)
            pair_index = self.tensors['pair_index']
            if bool(((pair_index<0)|(pair_index>=len(pairs))).any()):
                raise ValueError('invalid plate/bin pair index')
            if not torch.equal(pairs[pair_index,0],self.tensors['asset_index']) or not torch.equal(pairs[pair_index,1],self.tensors['bin_index']):
                raise ValueError('reset states do not match their assigned plate/bin pair')
            if bool(((self.tensors['arm_index']<0)|(self.tensors['arm_index']>1)).any()):
                raise ValueError('invalid active arm index')
            if self.metadata.get('nearest_pickup_arm'):
                from .layout import nearest_arm
                arms = torch.tensor(self.metadata['arm_positions'],device=device)
                if not torch.equal(nearest_arm(self.tensors['pickup_position'],arms),self.tensors['arm_index']):
                    raise ValueError('saved arm is not the nearest arm to the pickup location')
            group = (self.tensors['pair_index']*len(self.families)+self.tensors['family'])*2+self.tensors['arm_index']
            required = torch.ones(len(self.metadata['pairs']),len(self.families),2,dtype=torch.bool,device=device)
            for family in self.metadata.get('procedural_families',[]):
                required[:,self.families.index(family)] = False
            populated = torch.bincount(group,minlength=required.numel()).reshape(required.shape)>0
            if require_all and not bool(populated[required].all()):
                raise ValueError('multi-asset bank lacks validated pair/arm/curriculum groups')
        elif require_all:
            for asset in range(len(self.metadata['dish_ids'])):
                families = self.tensors['family'][self.tensors['asset_index'] == asset].unique().tolist()
                if set(families) != set(range(len(self.families))):
                    raise ValueError(f'asset {asset} lacks validated curriculum families: {families}')

    def __len__(self):
        return len(self.tensors['asset_index'])

    def coverage(self):
        """Audit finite-bank coverage; entry counts alone cannot establish it."""
        if self.format=='alphanist_dish_reset_v2':
            values = {key:value.cpu() for key,value in self.tensors.items()}
            group = (values['pair_index']*len(self.families)+values['family'])*2+values['arm_index']
            order = torch.argsort(group)
            keys,counts = torch.unique_consecutive(group[order],return_counts=True)
            rows,cursor = [],0
            for key,count in zip(keys.tolist(),counts.tolist()):
                pair,stage = divmod(key,len(self.families)*2)
                family,arm = divmod(stage,2)
                asset,bin_index = self.metadata['pairs'][pair]
                selected = order[cursor:cursor+count];cursor += count
                state = values['object_state'][selected]
                signature = torch.cat((state[:,:7],values['joint_pos'][selected]),-1)
                bins = values['bin_state'][selected,:3]
                rows.append(dict(asset=self.metadata['dish_ids'][asset],bin=self.metadata['bin_ids'][bin_index],
                    arm=('left','right')[arm],family=self.families[family],entries=len(state),
                    unique_states_rounded_1e4=len(torch.unique((signature*10000).round(),dim=0)),
                    object_position_min=state[:,:3].amin(0).tolist(),object_position_max=state[:,:3].amax(0).tolist(),
                    bin_position_min=bins.amin(0).tolist(),bin_position_max=bins.amax(0).tolist()))
            return dict(entries=len(self),groups=rows,procedural_families=self.metadata.get('procedural_families',[]),
                note='Cached starts; procedural families sample fresh layouts at every reset.')
        rows = []
        for asset,name in enumerate(self.metadata['dish_ids']):
            for family,label in enumerate(self.families):
                selected = (self.tensors['asset_index'] == asset) & (self.tensors['family'] == family)
                state = self.tensors['object_state'][selected].cpu()
                joints = self.tensors['joint_pos'][selected].cpu()
                if not len(state):
                    continue
                position = state[:,:3]
                signature = torch.cat((state[:,:7],joints),-1)
                rows.append(dict(asset=name,family=label,entries=len(state),
                    unique_states_rounded_1e4=len(torch.unique((signature*10000).round(),dim=0)),
                    object_position_min=position.amin(0).tolist(),object_position_max=position.amax(0).tolist(),
                    joint_position_min=joints.amin(0).tolist(),joint_position_max=joints.amax(0).tolist()))
        return dict(entries=len(self),groups=rows,
                    note='Coverage of cached starts only; held states must be physically validated.')

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.partial.pt')
        torch.save({'format': self.format, 'metadata': self.metadata,
                    'tensors': {k: v.cpu() for k, v in self.tensors.items()}}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, device='cpu'):
        return cls(torch.load(path, map_location='cpu', weights_only=False), device)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
