"""Reproducible evaluation reset plans and summaries, independent of Isaac."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
import sys
import torch
from .curriculum import FAMILIES, LEGACY_FAMILIES, bank_families
try:
    from mvp_dish import paths
except ModuleNotFoundError:  # src/mvp_dish/policy on sys.path without src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from mvp_dish import paths

# Keep the original order: evaluation seeds use each distribution's index.
# Append new names: an index change would reseed every existing distribution.
DISTRIBUTIONS = ('curriculum','balanced_bank','ordinary',*LEGACY_FAMILIES[:-1],*FAMILIES[1:3],'reach','ordinary_perturbed')
ORDINARY_DISTRIBUTIONS = ('ordinary','ordinary_perturbed')  # fresh layouts; arms at rest or with moved joints
DEFAULT_OUTPUT_ROOT = str(paths.output('mvp_dish/rl'))
DEFAULT_ALGORITHM_NAME = 'alphanist'


def evaluation_output_directory(config, evaluation, checkpoint, updates=None, now=None):
    """Keep every artifact under task/algorithm, grouped by training run and eval."""
    now = now or datetime.now().astimezone()
    run_dir = Path(checkpoint).resolve().parent
    date, clock = run_dir.parent.name,run_dir.name
    if not (len(date) == 8 and date.isdigit() and len(clock) == 6 and clock.isdigit()):
        date,clock = now.strftime('%Y%m%d'),now.strftime('%H%M%S')
    relative = (Path(f'update_{updates:09d}') if updates is not None else
                Path(now.strftime('%Y%m%d/%H%M%S')))
    root = Path(evaluation.get('output_root',DEFAULT_OUTPUT_ROOT)).expanduser().resolve()
    algorithm = evaluation.get('algorithm_name',DEFAULT_ALGORITHM_NAME)
    return root/config['task']/algorithm/date/clock/'evaluations'/relative


def reset_plan(bank, distribution, count, seed, probabilities=None,slot_pair_indices=None,entry_labels=None):
    if distribution not in DISTRIBUTIONS or count < 1:
        raise ValueError('unknown evaluation distribution or invalid trajectory count')
    if distribution in ORDINARY_DISTRIBUTIONS:
        return None
    if bank is None:
        raise ValueError('bank evaluation requires a reset bank')
    generator = torch.Generator().manual_seed(seed)
    if slot_pair_indices is not None:
        labels = bank.tensors if entry_labels is None else entry_labels
        families = bank_families(bank)
        pair_ids = torch.as_tensor(slot_pair_indices).cpu()
        balanced = (torch.arange(count)%len(families))[torch.randperm(count,generator=generator)]
        plan = []
        for slot in range(count):
            eligible = labels['pair_index'].cpu()==pair_ids[slot%len(pair_ids)]
            if distribution=='balanced_bank':
                eligible &= labels['family'].cpu()==balanced[slot]
            elif distribution!='curriculum':
                if distribution not in families:
                    raise ValueError(f'reset bank has no entries for {distribution}')
                eligible &= labels['family'].cpu()==families.index(distribution)
            candidates = eligible.nonzero().flatten()
            if not len(candidates):
                raise ValueError('evaluation pair/family has no reset entries')
            if distribution=='curriculum':
                if probabilities is None:
                    raise ValueError('current-curriculum evaluation requires checkpoint sampler state')
                weights = probabilities.detach().cpu()[candidates]
                index = torch.multinomial(weights,1,generator=generator)
            else:
                index = torch.randint(len(candidates),(1,),generator=generator)
            plan.append(candidates[index].item())
        return torch.tensor(plan,dtype=torch.long)
    if distribution == 'curriculum':
        if probabilities is None:
            raise ValueError('current-curriculum evaluation requires checkpoint sampler state')
        return torch.multinomial(probabilities.detach().cpu(),count,replacement=True,generator=generator)
    group_ids = bank.tensors['family'].cpu()*len(bank.metadata['dish_ids'])+bank.tensors['asset_index'].cpu()
    eligible = torch.arange(len(group_ids))
    if distribution in (*FAMILIES[:-1], 'transport', 'reach'):
        families = bank_families(bank)
        family = distribution
        # The old aerial transport start has the same meaning as horizontal.
        if family == 'transport_horizontal' and 'transport' in families:
            family = 'transport'
        elif family == 'transport' and 'transport_horizontal' in families:
            family = 'transport_horizontal'
        if family not in families:
            raise ValueError(f'reset bank has no entries for {distribution}')
        eligible = eligible[bank.tensors['family'].cpu() == families.index(family)]
        if not len(eligible):
            raise ValueError(f'reset bank has no entries for {distribution}')
    groups = group_ids[eligible].unique()
    groups = groups[torch.randperm(len(groups),generator=generator)]
    selected_groups = groups[torch.arange(count)%len(groups)]
    entries = torch.empty(count,dtype=torch.long)
    for group in groups:
        candidates = eligible[group_ids[eligible] == group]
        slots = (selected_groups == group).nonzero().flatten()
        # Cover distinct entries before repeating when a requested group is small.
        chosen = torch.cat([candidates[torch.randperm(len(candidates),generator=generator)]
                            for _ in range((len(slots)+len(candidates)-1)//len(candidates))]) if len(slots) else candidates[:0]
        entries[slots] = chosen[:len(slots)]
    return entries


def evaluation_metrics(rows):
    metrics = {}
    for distribution in dict.fromkeys(row['distribution'] for row in rows):
        selected = [r for r in rows if r['distribution'] == distribution]
        metrics[f'eval/success_rate/{distribution}'] = sum(r['success'] for r in selected)/len(selected)
        metrics[f'eval/episodes/{distribution}'] = len(selected)
        metrics[f'eval/length_controls/{distribution}'] = sum(r['steps'] for r in selected)/len(selected)
        metrics[f'eval/coverage/plate_types/{distribution}'] = len({row['asset'] for row in selected})
        if 'bin' in selected[0]:
            metrics[f'eval/coverage/bin_types/{distribution}'] = len({row['bin'] for row in selected})
        for key in ('post_release_arm_speed','placement_arm_speed'):
            speeds = [r[key] for r in selected if r.get(key) is not None]
            if speeds:
                metrics[f'eval/{key}/{distribution}'] = sum(speeds)/len(speeds)
        for check in selected[0].get('checks',{}):
            metrics[f'eval/checks/{distribution}/{check}'] = sum(r['checks'][check] for r in selected)/len(selected)
        for asset in dict.fromkeys(r['asset'] for r in selected):
            asset_rows = [r for r in selected if r['asset'] == asset]
            metrics[f'eval/success_rate_by_asset/{distribution}/{asset}'] = sum(r['success'] for r in asset_rows)/len(asset_rows)
    for family in dict.fromkeys(row['family'] for row in rows if row['distribution'] == 'balanced_bank'):
        selected = [r for r in rows if r['distribution'] == 'balanced_bank' and r['family'] == family]
        if selected:
            metrics[f'eval/balanced/success_rate/{family}'] = sum(r['success'] for r in selected)/len(selected)
            metrics[f'eval/balanced/episodes/{family}'] = len(selected)
    for key in ('bin','arm'):
        for distribution in dict.fromkeys(row['distribution'] for row in rows):
            for label in dict.fromkeys(row[key] for row in rows if row['distribution']==distribution and key in row):
                selected = [row for row in rows if row['distribution']==distribution and row.get(key)==label]
                metrics[f'eval/success_rate_by_{key}/{distribution}/{label}'] = sum(row['success'] for row in selected)/len(selected)
    return metrics
