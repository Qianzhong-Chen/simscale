"""Ordinary-start arm poses: a pool of checked moves of a few joints away from rest.

build_arm_start_pool.py measures every grid pose in the simulator and keeps the
ones that clear the table, the center line and the arm's own links and that hold
still under the PD controller. Whether a pose touches the plate or bin depends
on the episode's layout, so resets check that against the drawn layout.
"""
from __future__ import annotations
from pathlib import Path
import itertools
import math
import torch
from .layout import sample_layouts

ARM_JOINTS = tuple(f'joint{i}' for i in range(1,7))
POOL_FORMAT = 'alphanist_arm_start_pool_v1'
MAX_DRAWS = 256  # same budget as the plate/bin layout sampler


def arm_start_settings(config, joint_names, device='cpu'):
    """Resolve `env.ordinary_arm_start`; None keeps every ordinary start at rest, unchecked."""
    if not config:
        return None
    ranges = config['ranges_deg']
    if not ranges or set(ranges)-set(ARM_JOINTS):
        raise ValueError(f'ordinary_arm_start.ranges_deg needs arm joints joint1..joint6, got {sorted(ranges)}')
    names = [name for name in ARM_JOINTS if name in ranges]
    bounds = torch.tensor([ranges[name] for name in names],dtype=torch.float32,device=device)
    if bounds.shape != (len(names),2) or bool((bounds[:,0] > bounds[:,1]).any()):
        raise ValueError('each ordinary_arm_start range must be [low, high] in degrees')
    count = config['joints_per_arm']
    if not 1 <= count <= len(names):
        raise ValueError('ordinary_arm_start.joints_per_arm must be between 1 and the number of ranged joints')
    fraction = config.get('rest_fraction',0.)
    if not 0 <= fraction <= 1:
        raise ValueError('ordinary_arm_start.rest_fraction must be within [0, 1]')
    if config['grid'] < 2 or config['object_clearance'] < 0:
        raise ValueError('ordinary_arm_start needs grid >= 2 and a nonnegative object_clearance')
    return dict(joint_ids=torch.tensor([joint_names.index(name) for name in names],device=device),
                names=names,ranges=bounds*math.pi/180,ranges_deg={name:list(ranges[name]) for name in names},
                joints_per_arm=count,grid=config['grid'],rest_fraction=fraction,
                clearance=config['object_clearance'],pool=Path(config['pool']))


def grid_poses(rest, settings):
    """Rest first, then every combination of `joints_per_arm` joints over the grid, each moved joint nonzero."""
    values = []
    for low,high in settings['ranges'].cpu().tolist():
        grid = torch.linspace(low,high,settings['grid'])
        values.append(grid[grid.abs() > 1e-6])  # a symmetric range's middle value is rest, not exactly 0
    poses = [rest.cpu()[None]]
    for joints in itertools.combinations(range(len(values)),settings['joints_per_arm']):
        mesh = torch.meshgrid(*(values[j] for j in joints),indexing='ij')
        q = rest.cpu().repeat(mesh[0].numel(),1)
        for joint,value in zip(joints,mesh):
            q[:,settings['joint_ids'][joint].item()] = value.flatten()
        poses.append(q)
    return torch.cat(poses)


def arm_start_mask(count, settings, perturb=None, *, device='cpu', generator=None):
    """Which ordinary starts leave rest: by the training rest share (None), all (True) or none (False).

    One mask is shared by both arms, so a rest start keeps both arms at rest.
    """
    if perturb and settings is None:
        raise ValueError('perturbed ordinary starts need env.ordinary_arm_start')
    if settings is None or perturb is False:
        return torch.zeros(count,dtype=torch.bool,device=device)
    if perturb:
        return torch.ones(count,dtype=torch.bool,device=device)
    return torch.rand(count,device=device,generator=generator) >= settings['rest_fraction']


def object_boxes(plate, plate_bounds, bins, bin_bounds, clearance):
    """Axis-aligned plate and bin boxes, grown by the clearance: low/high of shape (envs, 2, 3)."""
    low = torch.stack((plate+plate_bounds[:,0],bins+bin_bounds[:,0]),1)-clearance
    high = torch.stack((plate+plate_bounds[:,1],bins+bin_bounds[:,1]),1)+clearance
    return low,high


def place_ordinary_starts(pool, plate_bounds, bin_bounds, layout, arm_positions, *, arm_indices=None, move):
    """A fresh layout and both arms' pool poses, redrawn until neither arm touches the plate or bin.

    Returns plate and bin positions, the active arm, both pose indices and the redraw rounds used.
    """
    plate,bins,arms = sample_layouts(plate_bounds,bin_bounds,layout,arm_positions,arm_indices=arm_indices)
    active,idle = pool.draw(arms,move),pool.draw(1-arms,move)
    for attempt in range(MAX_DRAWS+1):
        low,high = object_boxes(plate,plate_bounds,bins,bin_bounds,pool.settings['clearance'])
        blocked = pool.touches(active,arms,low,high)|pool.touches(idle,1-arms,low,high)
        if not blocked.any():
            return plate,bins,arms,active,idle,attempt
        if attempt == MAX_DRAWS:
            break
        redraw = (blocked&move).nonzero().flatten()
        active[redraw],idle[redraw] = pool.draw(arms[redraw],move[redraw]),pool.draw(1-arms[redraw],move[redraw])
        # A rest start can only move its plate and bin; moved starts also get a new layout now and then.
        relayout = (blocked&(~move if attempt%4 != 3 else blocked)).nonzero().flatten()
        if len(relayout):
            plate[relayout],bins[relayout],_ = sample_layouts(plate_bounds[relayout],bin_bounds[relayout],layout,
                                                              arm_positions,arm_indices=arms[relayout])
    raise RuntimeError(f'could not place {int(blocked.sum())} ordinary starts clear of their plate and bin')


def write_arm_start_pool(path, settings, *, joint_names, robot_sha256, joint_pos, valid, points, links, report):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'arm start pool already exists: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    metadata = dict(joint_names=list(joint_names),robot_sha256=robot_sha256,links=list(links),
                    joints_per_arm=settings['joints_per_arm'],grid=settings['grid'],ranges_deg=settings['ranges_deg'],
                    report=report)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(format=POOL_FORMAT,metadata=metadata,tensors=dict(
        joint_pos=joint_pos.float().cpu(),valid=valid.bool().cpu(),points=points.half().cpu())),temporary)
    temporary.replace(path)


class ArmStartPool:
    """Checked poses for each arm (0 left, 1 right) with surface samples in the environment frame."""

    def __init__(self, settings, joint_names, robot_sha256, device='cpu'):
        data = torch.load(settings['pool'],map_location='cpu',weights_only=False)
        metadata = data['metadata'] if data.get('format') == POOL_FORMAT else {}
        expected = dict(joint_names=list(joint_names),robot_sha256=robot_sha256,joints_per_arm=settings['joints_per_arm'],
                        grid=settings['grid'],ranges_deg=settings['ranges_deg'])
        changed = [key for key,value in expected.items() if metadata.get(key) != value]
        if changed:
            raise ValueError(f'arm start pool {settings["pool"]} does not match the config/robot ({", ".join(changed)}); '
                             'build a new pool with build_arm_start_pool.py')
        self.settings = settings
        self.joint_pos = data['tensors']['joint_pos'].to(device)
        self.points = data['tensors']['points'].to(device)
        valid = data['tensors']['valid'].to(device)
        # Index 0 is rest, which is drawn only when an arm stays at rest.
        self.choices = [valid[side,1:].nonzero().flatten()+1 for side in range(2)]
        if not all(len(choice) for choice in self.choices):
            raise ValueError('arm start pool has no valid moved pose for one arm')

    def draw(self, sides, move, generator=None):
        index = torch.zeros(len(sides),dtype=torch.long,device=sides.device)
        for side,choices in enumerate(self.choices):
            rows = ((sides == side) & move).nonzero().flatten()
            if len(rows):
                pick = torch.randint(len(choices),(len(rows),),device=sides.device,generator=generator)
                index[rows] = choices[pick]
        return index

    def touches(self, index, sides, low, high):
        """Whether any surface sample of each drawn pose lies inside the plate or bin box."""
        points = self.points[sides,index].float()
        inside = ((points[:,:,None] >= low[:,None]) & (points[:,:,None] <= high[:,None])).all(-1)
        return inside.flatten(1).any(-1)


def link_gaps(points, chunk=8):
    """Smallest surface distance between every pair of links: (poses, links, samples, 3) -> (poses, links, links)."""
    links = points.shape[1]
    gaps = []
    for start in range(0,len(points),chunk):
        batch = points[start:start+chunk]
        first = batch[:,:,None].expand(-1,-1,links,-1,-1).flatten(0,2)
        second = batch[:,None].expand(-1,links,-1,-1,-1).flatten(0,2)
        gaps.append(torch.cdist(first,second).amin((-1,-2)).view(len(batch),links,links))
    return torch.cat(gaps)


def start_pose_violations(points, rest_points, *, table_z, side, margins):
    """Flag poses that are not clean starts regardless of layout, judged against the accepted rest pose.

    points are one arm's surface samples per link, (poses, links, samples, 3) in the
    environment frame, and rest_points the same arm at rest. A link may not go lower
    toward the table or closer to another link than it already is at rest (beyond the
    margins). side=+1 keeps the arm at y >= margins['center'] (left), -1 at y <= -margins['center'].
    """
    tolerance = margins['tolerance']
    table_floor = torch.clamp(rest_points[...,2].amin(-1)-tolerance,max=table_z+margins['table'])
    table = (points[...,2].amin(-1) < table_floor).any(-1)
    center = (side*points[...,1]).flatten(1).amin(-1) < margins['center']
    gap_floor = torch.clamp(link_gaps(rest_points[None])[0]-tolerance,max=margins['self'])
    self_contact = (link_gaps(points) < gap_floor).flatten(1).any(-1)
    return dict(table=table,center=center,self_contact=self_contact)
