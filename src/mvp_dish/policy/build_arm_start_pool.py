"""Build the ordinary arm-start pool, measure its reset redraws, or render sampled starts.

build (default): measure every grid pose of `env.ordinary_arm_start` on both arms in
the simulator and keep, per arm, the poses that clear the table, the center line and
the arm's own links (all judged against rest) and hold still under the PD controller.
--stats: replay many ordinary resets on the CPU with the real plates and bins and
report how many redraws a clear start needs. --images: render ordinary starts.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

POLICY = Path(__file__).resolve().parent
for path in (POLICY,POLICY.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0,str(path))
OUTPUT_ROOT = Path('/nfs_us/david_chen/yamlab_output/mvp_dish/rl/arm_start_pool')
MARGINS = dict(table=.01,center=.03,self=.015,tolerance=.005)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=POLICY/'alphanist/config/train.yaml')
    parser.add_argument('--num-envs',type=int,default=256)
    parser.add_argument('--check-points',type=int,default=256,help='surface samples per link for table/self checks')
    parser.add_argument('--stored-points',type=int,default=24,help='surface samples per link kept for plate/bin checks')
    parser.add_argument('--hold-steps',type=int,default=10)
    parser.add_argument('--hold-tolerance',type=float,default=.02,help='radians of drift beyond rest')
    parser.add_argument('--stats',type=int,default=0,help='replay this many resets per start type on the CPU')
    parser.add_argument('--images',type=int,default=0,help='render this many sampled ordinary starts')
    parser.add_argument('--output-dir',type=Path)
    return parser


class Measure:
    """Both arms placed in the same pose per environment; surface points and short-hold drift."""

    def __init__(self,env,args):
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab_tasks.manager_based.manipulation.dexsuite.mdp.utils import sample_object_point_cloud
        from alphanist.geometry import geometry_random_seed
        self.env,self.args = env,args
        self.links,check,stored = [],[],[]
        for name in env.left.body_names:
            path = f'/World/envs/env_0/LeftArm/arm/{name}'
            if sim_utils.get_all_matching_child_prims(path,predicate=lambda p:p.GetTypeName()=='Mesh'):
                self.links.append(name)
                seed = int(hashlib.sha256(f'arm_start_pool:{name}'.encode()).hexdigest()[:8],16)
                with geometry_random_seed(seed,env.device):
                    check.append(sample_object_point_cloud(1,args.check_points,path,env.device)[0])
                    stored.append(sample_object_point_cloud(1,args.stored_points,path,env.device)[0])
        self.check,self.stored = torch.stack(check),torch.stack(stored)
        self.body_ids = [env.left.body_names.index(name) for name in self.links]
        self.rest = env.left.data.default_joint_pos[0].clone()

    def __call__(self,poses):
        import torch
        from alphanist.outcome import quaternion_apply
        env,count = self.env,len(poses)
        q = self.rest.repeat(env.num_envs,1);q[:count] = poses
        parked = torch.zeros(env.num_envs,13,device=env.device);parked[:,3] = 1
        parked[:,:3] = env.origins+torch.tensor([0.,0.,-3.],device=env.device)
        env.plate.write_root_state_to_sim(parked);env.bin.write_root_state_to_sim(parked)
        for arm in (env.left,env.right):
            arm.write_joint_state_to_sim(q,torch.zeros_like(q));arm.set_joint_position_target(q)
        check,stored = [],[]
        for step in range(self.args.hold_steps):
            env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(env.sim.get_physics_dt())
            if step == 0:
                for arm in (env.left,env.right):
                    body = arm.data.body_pose_w[:count,self.body_ids]
                    origin = env.origins[:count,None,None]
                    for points,out in ((self.check,check),(self.stored,stored)):
                        out.append(quaternion_apply(body[:,:,None,3:],points[None])+body[:,:,None,:3]-origin)
        drift = [(arm.data.joint_pos[:count,env.arm_joint_ids]-q[:count,env.arm_joint_ids]).abs().amax(-1)
                 for arm in (env.left,env.right)]
        return check,stored,drift


def build(env,args,env_cfg,settings,output):
    import torch
    from alphanist.arm_starts import grid_poses,start_pose_violations,write_arm_start_pool
    measure = Measure(env,args)
    poses = grid_poses(measure.rest,settings)
    print(f'ARM_START_POOL poses={len(poses)} links={measure.links}',flush=True)
    rest_check,_,rest_drift = measure(measure.rest[None])
    valid = torch.zeros(2,len(poses),dtype=torch.bool)
    stored = torch.zeros(2,len(poses),len(measure.links)*args.stored_points,3,dtype=torch.float16)
    failures = [{},{}]
    for start in range(0,len(poses),env.num_envs):
        batch = poses[start:start+env.num_envs].to(env.device)
        check,kept,drift = measure(batch)
        for side,sign in enumerate((1,-1)):
            found = start_pose_violations(check[side],rest_check[side][0],table_z=env_cfg['table_z'],side=sign,margins=MARGINS)
            found['hold'] = drift[side] > rest_drift[side][0]+args.hold_tolerance
            bad = torch.zeros(len(batch),dtype=torch.bool,device=env.device)
            for rule,mask in found.items():
                failures[side][rule] = failures[side].get(rule,0)+int(mask.sum())
                bad |= mask
            valid[side,start:start+len(batch)] = ~bad.cpu()
            stored[side,start:start+len(batch)] = kept[side].flatten(1,2).half().cpu()
        print(f'ARM_START_POOL measured {min(start+env.num_envs,len(poses))}/{len(poses)}',flush=True)
    if not valid[:,0].all():
        raise RuntimeError('rest pose failed its own checks; margins are inconsistent')
    report = dict(created=datetime.now().astimezone().isoformat(),config=str(args.config),poses=len(poses),
                  valid={side:int(valid[i].sum()) for i,side in enumerate(('left','right'))},
                  failures={side:failures[i] for i,side in enumerate(('left','right'))},
                  margins=MARGINS,hold_steps=args.hold_steps,hold_tolerance=args.hold_tolerance,
                  check_points=args.check_points,stored_points=args.stored_points,report_dir=str(output))
    digest = hashlib.sha256(Path(env_cfg['robot_usd']).read_bytes()).hexdigest()
    write_arm_start_pool(settings['pool'],settings,joint_names=env.left.joint_names,robot_sha256=digest,
                         joint_pos=poses,valid=valid,points=stored,links=measure.links,report=report)
    (output/'report.json').write_text(json.dumps(dict(report,pool=str(settings['pool'])),indent=2)+'\n')
    print('ARM_START_POOL_RESULT '+json.dumps(dict(pool=str(settings['pool']),**{k:report[k] for k in ('poses','valid','failures')})),flush=True)


def stats(args,env_cfg,settings,output):
    import torch
    from alphanist.arm_starts import ARM_JOINTS,ArmStartPool,arm_start_mask,place_ordinary_starts
    from yamlab.robot.spec import get_robot
    assets = env_cfg['_assets']
    digest = hashlib.sha256(Path(env_cfg['robot_usd']).read_bytes()).hexdigest()
    pool = ArmStartPool(settings,[*ARM_JOINTS,'left_finger','right_finger'],digest)
    plates = torch.tensor([a['bounds_m'] for a in assets['plates']]);bins = torch.tensor([a['bounds_m'] for a in assets['bins']])
    pairs = torch.tensor(assets['pairs'])
    arms = torch.tensor([get_robot('yam').arm_position(side) for side in ('left','right')])
    layout = dict(env_cfg['randomization'],table_z=env_cfg['table_z'])
    generator = torch.Generator().manual_seed(0)
    result = {}
    for name,perturb in (('training',None),('rest',False),('moved',True)):
        chosen = pairs[torch.randint(len(pairs),(args.stats,),generator=generator)]
        move = arm_start_mask(args.stats,settings,perturb,generator=generator)
        rounds = []
        for start in range(0,args.stats,512):
            part = chosen[start:start+512]
            *_,used = place_ordinary_starts(pool,plates[part[:,0]],bins[part[:,1]],layout,arms,move=move[start:start+512])
            rounds.append(used)
        # A batch reports the rounds its slowest start needed.
        result[name] = dict(batches=len(rounds),max_rounds=max(rounds),mean_rounds=sum(rounds)/len(rounds))
    (output/'stats.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ARM_START_STATS '+json.dumps(result),flush=True)


def images(env,args,output):
    import numpy as np
    from PIL import Image,ImageDraw
    env.reset(ordinary=True,perturb_arms=True)
    for _ in range(3):
        env.scene.write_data_to_sim();env.sim.step(render=True);env.scene.update(env.sim.get_physics_dt())
    frames = env.scene['top_camera'].data.output['rgb'][...,:3].cpu().numpy()
    rest = env.left.data.default_joint_pos[0]
    tiles = []
    for slot,frame in enumerate(frames):
        tile = Image.fromarray(frame.astype(np.uint8));draw = ImageDraw.Draw(tile)
        labels = []
        for name,arm in (('L',env.left),('R',env.right)):
            target = arm.data.joint_pos_target[slot]
            moved = ((target[:6]-rest[:6]).abs() > 1e-6).nonzero().flatten().tolist()
            labels.append(name+' '+' '.join(f'j{j+1}={float(target[j])*180/np.pi:.0f}' for j in moved))
        draw.rectangle((0,0,tile.width,20),fill=(0,0,0));draw.text((6,4),'   '.join(labels),fill=(255,255,255))
        tiles.append(tile)
    columns = int(np.ceil(np.sqrt(len(tiles))));rows = int(np.ceil(len(tiles)/columns))
    grid = Image.new('RGB',(columns*tiles[0].width,rows*tiles[0].height))
    for index,tile in enumerate(tiles):
        grid.paste(tile,((index%columns)*tile.width,(index//columns)*tile.height))
    grid.save(output/'sampled_starts.png')
    print(f'ARM_START_IMAGES {output/"sampled_starts.png"}',flush=True)


def main():
    from alphanist.arm_starts import arm_start_settings,ARM_JOINTS
    from alphanist.configuration import load_config
    args = build_parser().parse_args()
    env_cfg = copy.deepcopy(load_config(args.config)['env'])
    if not env_cfg.get('ordinary_arm_start'):
        raise SystemExit('config has no env.ordinary_arm_start')
    settings = arm_start_settings(env_cfg['ordinary_arm_start'],[*ARM_JOINTS,'left_finger','right_finger'])
    building = not (args.stats or args.images)
    if building and settings['pool'].exists():
        raise SystemExit(f'pool already exists: {settings["pool"]}; choose a new pool path in the config')
    output = (args.output_dir or OUTPUT_ROOT/datetime.now().astimezone().strftime('%Y%m%d/%H%M%S')).resolve()
    output.mkdir(parents=True,exist_ok=True)
    print(f'Output: {output}',flush=True)
    if args.stats:
        return stats(args,env_cfg,settings,output)
    if building:
        env_cfg.pop('ordinary_arm_start')  # the environment would otherwise load the pool being built
    env_cfg['num_envs'] = args.images or args.num_envs
    pairs = len(env_cfg['_assets']['pairs'])
    env_cfg['slot_pair_indices'] = [(index*7)%pairs for index in range(env_cfg['num_envs'])]
    from alphanist.multi_env import MultiAssetDishEnv
    env = MultiAssetDishEnv(env_cfg,None,render=bool(args.images),allow_unprepared=True,load_bank=False,
                            sample_observations=False)
    if args.images:
        images(env,args,output)
    else:
        build(env,args,env_cfg,arm_start_settings(load_config(args.config)['env']['ordinary_arm_start'],env.left.joint_names),output)


if __name__ == '__main__':
    import traceback
    code = 0
    try:
        main()
    except SystemExit as error:
        if error.code not in (None,0):
            print(error.code,file=sys.stderr)
            code = 1
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Like train_alphanist.py: skip the simulator shutdown, which can hang after the work is saved.
    os._exit(code)
