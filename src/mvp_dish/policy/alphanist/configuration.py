"""AlphaNIST configuration, explicit asset assignments and readable powers of ten."""
from __future__ import annotations
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys
from rsl_rl.utils.dish_utils import load_config as load_yaml_config
try:
    from mvp_dish import paths as yamlab_paths
except ModuleNotFoundError:  # src/mvp_dish/policy on sys.path without src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from mvp_dish import paths as yamlab_paths

_POWER = re.compile(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\*\s*10\s*\^\s*([+-]?\d+)')
_SCIENTIFIC = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+')


def resolve_numbers(value):
    """Recognize numeric literals only; never evaluate arbitrary YAML expressions."""
    if isinstance(value,dict):
        return {key:resolve_numbers(item) for key,item in value.items()}
    if isinstance(value,list):
        return [resolve_numbers(item) for item in value]
    if isinstance(value,str):
        match = _POWER.fullmatch(value.strip())
        if match:
            exponent = int(match[2])
            if abs(exponent)>100:
                raise ValueError('power-of-ten exponent must be between -100 and 100')
            number = Decimal(match[1])*(Decimal(10)**exponent)
            return int(number) if exponent>=0 and number==number.to_integral_value() else float(number)
        if _SCIENTIFIC.fullmatch(value.strip()):
            return float(value)
    return value


def read_assignment(path, margin):
    path = Path(path).resolve()
    raw = path.read_bytes()
    assignment = json.loads(raw)
    catalog_path = Path(yamlab_paths.remap(assignment['catalog'])).expanduser()  # NFS paths -> this host
    if not catalog_path.is_absolute():
        catalog_path = path.parent/catalog_path
    catalog = {row['id']:row for row in json.loads(catalog_path.read_text())['assets']}
    def select(key,kind,category):
        ids = assignment[key]
        if not ids or len(ids)!=len(set(ids)):
            raise ValueError(f'{key} must contain distinct asset IDs')
        rows = []
        for name in ids:
            row = catalog[name]
            if row['kind']!=kind or row['class']!=category:
                raise ValueError(f'{name} is not in the requested {category} category')
            row = dict(row,usd=yamlab_paths.resolve_str(row['usd']))  # NFS absolute or asset-root-relative
            if not Path(row['usd']).is_file():
                raise FileNotFoundError(row['usd'])
            rows.append({k:row[k] for k in ('id','usd','bounds_m','kind','class')})
        return rows
    plates,bins = select('plate_ids','object','dishes'),select('bin_ids','bin','bins')
    pairs,excluded = [],[]
    # Interleave bins: even a small environment batch sees different plate types.
    for offset in range(len(bins)):
        for plate_index,plate in enumerate(plates):
            bin_index = (plate_index+offset)%len(bins)
            bin_asset = bins[bin_index]
            p = [plate['bounds_m'][1][i]-plate['bounds_m'][0][i] for i in (0,1)]
            b = [bin_asset['bounds_m'][1][i]-bin_asset['bounds_m'][0][i]-2*margin for i in (0,1)]
            fits = (p[0]<=b[0] and p[1]<=b[1]) or (p[1]<=b[0] and p[0]<=b[1])
            if fits or not assignment.get('require_flat_fit',True):
                pairs.append([plate_index,bin_index])
            else:
                excluded.append([plate['id'],bin_asset['id']])
    compatible_pairs = pairs
    selection = assignment.get('pairing',{})
    if selection:
        if selection['strategy']!='balanced_coverage':
            raise ValueError('unsupported asset pairing strategy')
        quota = selection['bins_per_plate']
        if not isinstance(quota,int) or quota<1 or quota>len(bins):
            raise ValueError('bins_per_plate must be between one and the number of bins')
        # Capacity-constrained matching covers all bins in each round, while
        # alternating tighter and looser compatible fits. No Cartesian bank.
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        capacity = (len(plates)+len(bins)-1)//len(bins)
        slots = np.repeat(np.arange(len(bins)),capacity)
        chosen = set()
        pairs = []
        for round_index in range(quota):
            cost = np.full((len(plates),len(slots)),1e9)
            for plate_index,bin_index in compatible_pairs:
                if (plate_index,bin_index) in chosen:
                    continue
                plate,bin_asset = plates[plate_index],bins[bin_index]
                plate_area = np.prod(np.subtract(plate['bounds_m'][1][:2],plate['bounds_m'][0][:2]))
                bin_area = np.prod(np.subtract(bin_asset['bounds_m'][1][:2],bin_asset['bounds_m'][0][:2])-2*margin)
                clearance = float(np.log(bin_area/plate_area))
                cost[plate_index,slots==bin_index] = clearance if round_index%2==0 else -clearance
            rows,columns = linear_sum_assignment(cost)
            if len(rows)!=len(plates) or (cost[rows,columns]>=1e9).any():
                raise ValueError('cannot cover all plates with distinct compatible bins and balanced bin capacity')
            for plate_index,column in zip(rows.tolist(),columns.tolist()):
                bin_index = int(slots[column])
                pairs.append([plate_index,bin_index]);chosen.add((plate_index,bin_index))
    if not pairs or {p[0] for p in pairs}!=set(range(len(plates))) or {p[1] for p in pairs}!=set(range(len(bins))):
        raise ValueError('every assigned plate and bin needs at least one compatible pair')
    return dict(name=assignment['name'],mode=assignment.get('mode','fixed_pairs'),
        assignment_path=str(path),sha256=hashlib.sha256(raw).hexdigest(),catalog=str(catalog_path.resolve()),
        plates=plates,bins=bins,pairs=pairs,excluded_flat_pairs=excluded,
        held_out_pairs=[pair for pair in compatible_pairs if pair not in pairs],pairing=selection)


def load_config(path):
    path = Path(path).resolve()
    # NFS (live or stale) paths and ${ROOT} tokens -> this host (src/mvp_dish/paths.py; unset variables = NFS)
    config = yamlab_paths.remap(resolve_numbers(load_yaml_config(path)))
    env = config.get('env',{})
    assignment_path = env.get('assets_assignment')
    if assignment_path and '_assets' not in env:
        candidate = Path(assignment_path).expanduser()
        if not candidate.is_absolute():
            candidate = path.parent/candidate
        resolved = read_assignment(candidate,env['outcome']['containment_margin'])
        env['assets_assignment'],env['_assets'] = str(candidate.resolve()),resolved
        env['dish_ids'] = [row['id'] for row in resolved['plates']]
        env['bin_ids'] = [row['id'] for row in resolved['bins']]
        if resolved['mode']=='legacy_variants':
            if len(env['bin_ids'])!=1:
                raise ValueError('legacy assignment requires one bin')
            env['catalog'],env['bin_id'] = resolved['catalog'],env['bin_ids'][0]
    return config


def use_multi_assets(env):
    return env.get('_assets',{}).get('mode')=='fixed_pairs'


def save_assignment(config,run_dir):
    assignment = config['env'].get('_assets')
    if assignment:
        (Path(run_dir)/'assets_assignment.json').write_text(json.dumps(assignment,indent=2)+'\n')
