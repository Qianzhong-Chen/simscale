"""Isaac review clip of a source-matched table, walls, bin, and four transferred objects."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
parser.add_argument('--selection',type=Path,required=True)
parser.add_argument('--episode-index',type=int,required=True)
parser.add_argument('--frames',type=int,default=18)
parser.add_argument('--batch-label',default='batch_02')
parser.add_argument('--batch-exit',action='store_true')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors.camera import Camera,CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from yamlab.robot.yam import YAM_STATION_ONLY_DIR  # noqa: E402

ASSET_ROOT=Path('/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim')
OUTPUT_ROOT=Path('/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim')
OUT=OUTPUT_ROOT/'reset_2026_10_13/background_previews'/args.batch_label


def main():
    config=json.loads(args.selection.read_text())
    episode=config['episodes'][args.episode_index-1]
    objects=[a for a in config['assets'] if a['episode_id']==episode['id']]
    assert len(objects)==4
    backgrounds={r['episode_id']:r for r in json.loads(
        (ASSET_ROOT/'backgrounds/video_derived/registry.json').read_text())['backgrounds']}
    bins={r['episode_id']:r for r in json.loads(
        (ASSET_ROOT/'objects/real2sim/legacy_bins_registry.json').read_text())['assets']}
    OUT.mkdir(parents=True,exist_ok=True)
    sim=SimulationContext(sim_utils.SimulationCfg(dt=1/120,render_interval=4,device=args.device))
    station=sim_utils.UsdFileCfg(usd_path=str(Path(YAM_STATION_ONLY_DIR)/'workstation.usd'),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        collision_props=sim_utils.CollisionPropertiesCfg())
    station.func('/World/Workstation',station)
    background=sim_utils.UsdFileCfg(usd_path=str(ASSET_ROOT/backgrounds[episode['id']]['usd']))
    background.func('/World/SourceBackground',background)
    light=sim_utils.DomeLightCfg(intensity=950,color=(1.0,1.0,1.0))
    light.func('/World/Light',light)
    bin_asset=sim_utils.UsdFileCfg(usd_path=bins[episode['id']]['usd'])
    bin_asset.func('/World/SourceBin',bin_asset,translation=(.8,0,.752))
    positions=[(.46,-.31),(.46,.31),(.72,-.34),(.72,.34)]
    object_assets={r['name']:r for r in json.loads(
        (ASSET_ROOT/'objects/real2sim/registry.json').read_text())['assets']}
    for a,(x,y) in zip(objects,positions):
        asset=sim_utils.UsdFileCfg(usd_path=str(ASSET_ROOT/object_assets[a['id']]['usd']))
        asset.func('/World/Preview_'+a['id'],asset,translation=(x,y,.755))
    camera=Camera(CameraCfg(prim_path='/World/ReviewCamera',update_period=0.0,
        height=540,width=720,data_types=['rgb'],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0,horizontal_aperture=20.955)))
    sim.reset()
    stem=f"episode_{args.episode_index:02d}_background_assets"
    raw=OUT/(stem+'.raw.mp4');final=OUT/(stem+'.mp4')
    writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),9,(720,540))
    for frame in range(args.frames):
        phase=frame/max(args.frames-1,1)
        eye=torch.tensor([[.43+.16*phase,-.46,1.56]],device=sim.device)
        target=torch.tensor([[.65,0,.78]],device=sim.device)
        camera.set_world_poses_from_view(eye,target)
        for _ in range(8):sim.step();camera.update(sim.get_physics_dt())
        rgb=camera.data.output['rgb'][0]
        if rgb.device.type!='cpu':rgb=rgb.cpu()
        writer.write(cv2.cvtColor(rgb.numpy()[:,:,:3],cv2.COLOR_RGB2BGR))
    writer.release()
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(raw),'-c:v','libx264',
                    '-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(final)],check=True)
    raw.unlink()
    (OUT/(stem+'.json')).write_text(json.dumps(dict(episode_id=episode['id'],video=str(final),
        background=backgrounds[episode['id']],objects=[a['id'] for a in objects],
        bin=bins[episode['id']]['id'],physics='visual scene preview; no IK claim'),indent=2)+'\n')
    print(final,flush=True)
    if args.batch_exit:os._exit(0)
    app.close()


if __name__=='__main__':main()
