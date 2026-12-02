"""Vectorized nonoverlapping task layouts and nearest-arm selection."""
from __future__ import annotations
import torch


def nearest_arm(plate_positions,arm_positions):
    distance = (plate_positions[:,None,:2]-arm_positions[None,:,:2]).square().sum(-1)
    return distance.argmin(-1)


def slot_pairs(num_envs,num_pairs,override=None,device='cpu'):
    pairs = (torch.arange(num_envs,device=device)%num_pairs if override is None else
             torch.as_tensor(override,device=device,dtype=torch.long))
    if pairs.shape!=(num_envs,) or bool(((pairs<0)|(pairs>=num_pairs)).any()):
        raise ValueError('slot_pair_indices must contain one valid pair index per environment')
    return pairs


def sample_layouts(plate_bounds,bin_bounds,config,arm_positions,*,generator=None,arm_indices=None):
    """Randomize both positions without creating overlaps or unreachable starts.

    Arm identity is chosen from the pickup location and stays fixed for the
    episode, including transport/placement resets saved from that same grasp.
    """
    device = plate_bounds.device
    count = len(plate_bounds)
    box = torch.as_tensor(config['plate_xy'],device=device)
    bin_box = torch.as_tensor(config['bin_xy'],device=device)
    plate = torch.zeros(count,3,device=device)
    bins = torch.zeros_like(plate)
    pending = torch.ones(count,dtype=torch.bool,device=device)
    arm = torch.zeros(count,dtype=torch.long,device=device)
    for _ in range(config.get('max_attempts',256)):
        ids = pending.nonzero().flatten()
        if not len(ids):
            break
        plate[ids,:2] = box[0]+torch.rand(len(ids),2,device=device,generator=generator)*(box[1]-box[0])
        bins[ids,:2] = bin_box[0]+torch.rand(len(ids),2,device=device,generator=generator)*(bin_box[1]-bin_box[0])
        arm[ids] = nearest_arm(plate[ids],arm_positions)
        delta = (plate[ids,:2]-bins[ids,:2]).abs()
        half_plate = (plate_bounds[ids,1,:2]-plate_bounds[ids,0,:2])/2
        half_bin = (bin_bounds[ids,1,:2]-bin_bounds[ids,0,:2])/2
        separated = (delta>half_plate+half_bin+config['clearance']).any(-1)
        center = arm_positions[arm[ids],:2]
        reachable = ((bins[ids,:2]-center).norm(dim=-1)<=config['max_arm_reach_xy']) & (
                     (plate[ids,:2]-center).norm(dim=-1)<=config['max_arm_reach_xy'])
        if arm_indices is not None:
            reachable &= arm[ids]==arm_indices[ids]
        pending[ids] = ~(separated & reachable)
    if bool(pending.any()):
        raise RuntimeError(f'could not sample {int(pending.sum())} nonoverlapping reachable layouts; check randomization ranges')
    plate[:,2] = config['table_z']-plate_bounds[:,0,2]+config.get('spawn_clearance',.003)
    bins[:,2] = config['table_z']-bin_bounds[:,0,2]
    return plate,bins,arm
