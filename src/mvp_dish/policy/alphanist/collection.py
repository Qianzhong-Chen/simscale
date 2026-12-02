"""Successful AlphaNIST sim episodes, saved in the raw YAM recording format.

Each episode follows tshirt_pref_300_raw: an episode_<id>.npy.mp4/ folder with
per-arm joint, gripper and end-effector arrays, the commanded actions,
timestamps, metadata.json and top/left/right camera MP4s, all at 30 fps.

The frozen actor runs ordinary starts (plate on the table, both arms at rest)
at its 25 Hz control rate. Frames render at the physics step nearest each 30 Hz
tick. Only verified successes are kept. Each ends tail_seconds after the
fingers last let go of the plate; the rest of the verifier's two-second dwell
is dropped.

Wrist cameras sit at the real crank_4310 bracket pose. Once the policy
environment is built, the renders get the real wrist look: shaded gripper
material, and the real D405 bracket in place of the stock camera body. These
are visual-only edits, so physics and policy observations stay as trained.
"""
from __future__ import annotations
import base64
from contextlib import contextmanager
import copy
from datetime import datetime
import json
from pathlib import Path
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import yaml
from .configuration import use_multi_assets
from .evaluation_plan import evaluation_output_directory
from .model import make_actor
from .multi_env import MultiAssetDishEnv
from rsl_rl.storage.vla_warmup_cache import RGBVideo
from rsl_rl.utils.video import probe_video

VLA_SCRIPTS = Path(__file__).resolve().parents[1]/'vla/scripts'
if str(VLA_SCRIPTS) not in sys.path:
    sys.path.insert(0,str(VLA_SCRIPTS))
from run_openpi_sim import OPEN, PINNED_TOP_POS_W, PINNED_TOP_ROT_OPENGL  # noqa: E402

# Scene camera -> recorded camera name.
CAMERAS = {'top_camera':'top_camera','left_wrist_camera':'left_camera','right_wrist_camera':'right_camera'}
# End-effector frame of the real recordings: link_6, then 0.1347 m along its z and -90 deg about it.
# Fit with zero residual to tshirt_pref_300_raw joint_pose against this robot's USD kinematics.
TCP = np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,.1347],[0.,0.,0.,1.]])
# Wrist D405 optical frame (+X right, +Y down, +Z forward) in the arm flange frame, crank_4310 bracket:
# lab42 ca5e559b xdof/configs/defaults/yam/yam_crank_4310.yaml extrinsics.wrist_cam_in_flange, rounded to
# 1 mm from the i2rt yam_station_crank_4310_d405 model. Same for both arms.
WRIST_CAMERA_IN_FLANGE = ((0.0017,-0.080,0.066),(-0.906307,0.422621,0.,0.))
WRIST_CAMERA_SOURCE = 'lab42 ca5e559b yam_crank_4310.yaml wrist_cam_in_flange'
# The flange (i2rt {side}_gripper, the joint6 output) is link_6 turned 180 deg about its z axis.
FLANGE_IN_LINK6 = np.diag([-1.,-1.,1.,1.])
# The real wrist camera and its crank_4310 bracket, one mesh in the optical frame (i2rt 120c3c81).
WRIST_CAMERA_MESH = Path('/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/crank_4310_d405/d405_wrist_crank_4310.stl')
# NFS roots that moved after older checkpoints recorded their asset paths. Each old path keeps its
# place under the new root (the moved tree links reorganized folders back to the old layout).
MOVED_ROOTS = {'/nfs_us/david_chen/yamlab_assets/':'/nfs_us_2/david_chen/yamlab_assets/'}


def pose_matrix(position,quaternion_wxyz):
    from scipy.spatial.transform import Rotation
    position,quaternion = np.asarray(position,dtype=np.float64),np.asarray(quaternion_wxyz,dtype=np.float64)
    matrix = np.zeros(position.shape[:-1]+(4,4))
    matrix[...,:3,:3] = Rotation.from_quat(quaternion[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(position.shape[:-1]+(3,3))
    matrix[...,:3,3] = position
    matrix[...,3,3] = 1
    return matrix


def wrist_camera_in_link6():
    """The wrist camera's optical frame (+Z forward, +Y down) in link_6."""
    return FLANGE_IN_LINK6@pose_matrix(*WRIST_CAMERA_IN_FLANGE)


def wrist_camera_offset():
    """Isaac camera offset in link_6: position and OpenGL-convention (-Z forward, +Y up) quaternion wxyz."""
    from scipy.spatial.transform import Rotation
    camera = wrist_camera_in_link6()@np.diag([1.,-1.,-1.,1.])
    x,y,z,w = Rotation.from_matrix(camera[:3,:3]).as_quat()
    return tuple(camera[:3,3].tolist()),(float(w),float(x),float(y),float(z))


def relocated(value):
    """value with every path under a moved NFS root rewritten to the new root, if the old root is gone."""
    if isinstance(value,dict):
        return {key:relocated(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return type(value)(relocated(item) for item in value)
    if isinstance(value,str):
        for old,new in MOVED_ROOTS.items():
            if value.startswith(old) and not Path(old).exists():
                return new+value[len(old):]
    return value


def read_stl(path):
    """Vertices (n,3) and triangles (m,3) of a binary STL, with shared corners merged."""
    data = Path(path).read_bytes()
    count = int(np.frombuffer(data,np.uint32,1,80)[0])
    if len(data)!=84+50*count:
        raise ValueError(f'not a binary STL: {path}')
    record = np.dtype([('normal','<f4',3),('corners','<f4',(3,3)),('attribute','<u2')])
    corners = np.frombuffer(data,record,count,84)['corners'].reshape(-1,3)
    vertices,triangles = np.unique(corners,axis=0,return_inverse=True)
    return vertices.astype(np.float64),triangles.reshape(-1,3)


def replace_wrist_camera_body(stage,arms):
    """Swap the stock D405 body for the real D405 + crank_4310 bracket, in renders only.

    The stock body sits where the real bracket places the lens and would block the wrist view. It is
    hidden, and the real assembly mesh is added on link_6 at the camera pose: visual only, with no
    collision, mass or contact, so physics is unchanged.
    """
    from pxr import Gf, UsdGeom, UsdShade, Vt
    vertices,triangles = read_stl(WRIST_CAMERA_MESH)
    points = Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32))
    counts = Vt.IntArray.FromNumpy(np.full(len(triangles),3,dtype=np.int32))
    indices = Vt.IntArray.FromNumpy(triangles.reshape(-1).astype(np.int32))
    extent = Vt.Vec3fArray.FromNumpy(np.stack((vertices.min(0),vertices.max(0))).astype(np.float32))
    camera = Gf.Matrix4d(wrist_camera_in_link6().T.tolist())
    for arm in arms:
        for body in ('camera_d405','camera_mount'):
            visuals = stage.GetPrimAtPath(f'{arm}/arm/{body}/visuals')
            if not visuals:
                raise RuntimeError(f'{arm} has no stock {body} visuals to hide')
            UsdGeom.Imageable(visuals).MakeInvisible()
        mesh = UsdGeom.Mesh.Define(stage,f'{arm}/arm/link_6/wrist_d405_crank_4310')
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateExtentAttr(extent)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.AddTransformOp().Set(camera)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(f'{arm}/xdof_crankshaft_material')))


def shade_gripper(stage,arms,gripper):
    """Turn the crank_4310 gripper's near-black matte, which renders as a flat silhouette, into a dark gloss.

    The gripper meshes are already the crank_4310 CAD; this lets their shape show the way the real
    claws do. The renderer ignores material edits made before its first frames, so call this after
    rendering and reading the cameras once (see collect).
    """
    from pxr import Gf, Sdf, UsdShade
    for arm in arms:
        shader = UsdShade.Shader(stage.GetPrimAtPath(f'{arm}/xdof_crankshaft_material/PBR'))
        if not shader:
            raise RuntimeError(f'{arm} has no crank_4310 gripper material')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*gripper['diffuse']))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(gripper['roughness']))


def wrist_images(env,renders=3):
    """Slot 0's wrist camera images after a few renders (no physics steps)."""
    for _ in range(renders):
        env.sim.render()
    images = []
    for camera in ('left_wrist_camera','right_wrist_camera'):
        sensor = env.scene[camera]
        sensor.update(0.)
        images.append(sensor.data.output['rgb'][0,...,:3].cpu().numpy().astype(np.int16))
    return np.stack(images)


class ArmKinematics:
    """link_6 pose in the arm base frame, from the robot USD's six revolute joints."""
    def __init__(self,usd_path):
        from pxr import Usd, UsdPhysics
        stage = Usd.Stage.Open(str(usd_path))
        joints = {prim.GetName():UsdPhysics.RevoluteJoint(prim) for prim in stage.Traverse()
                  if prim.IsA(UsdPhysics.RevoluteJoint)}
        self.chain = []
        for index in range(1,7):
            joint = joints[f'joint{index}']
            if joint.GetAxisAttr().Get()!='X':
                raise ValueError(f'joint{index} must rotate about its local X axis')
            frames = []
            for position,rotation in ((joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                                      (joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())):
                frames.append(pose_matrix(tuple(position),(rotation.GetReal(),*rotation.GetImaginary())))
            self.chain.append((frames[0],np.linalg.inv(frames[1])))

    def link6(self,q):
        q = np.asarray(q,dtype=np.float64)[...,:6]
        pose = np.broadcast_to(np.eye(4),q.shape[:-1]+(4,4)).copy()
        for (parent,child),angle in zip(self.chain,np.moveaxis(q,-1,0)):
            rotation = np.broadcast_to(np.eye(4),angle.shape+(4,4)).copy()
            rotation[...,1,1] = rotation[...,2,2] = np.cos(angle)
            rotation[...,2,1] = np.sin(angle)
            rotation[...,1,2] = -rotation[...,2,1]
            pose = pose@parent@rotation@child
        return pose


def release_frame(contact):
    """First frame after the fingers last touched the plate; None if they never let go of it."""
    touched = np.flatnonzero(contact)
    if not len(touched) or touched[-1]+1>=len(contact):
        return None
    return int(touched[-1])+1


def gripper_fraction(fingers):
    """Real YAM gripper value, 1 open and 0 closed, from the two sim finger slides."""
    return np.clip(np.asarray(fingers,dtype=np.float64).mean(-1,keepdims=True)/OPEN,0.,1.)


def episode_arrays(joint_pos,targets,timestamps,kinematics,bases,joint_ids,finger_ids):
    """Real-format arrays from (frames, arm, joint) sim joint positions and targets, arms [left, right].

    Poses are in the left arm base frame; bases holds each arm base position in it."""
    arrays = {'timestamp':np.asarray(timestamps,dtype=np.float64)}
    for index,side in enumerate(('left','right')):
        q,target = joint_pos[:,index],targets[:,index]
        base = np.eye(4)
        base[:3,3] = bases[index]
        arrays[f'{side}-joint_pos'] = q[:,joint_ids]
        arrays[f'{side}-gripper_pos'] = gripper_fraction(q[:,finger_ids])
        arrays[f'{side}-joint_pose'] = base@kinematics.link6(q[:,joint_ids])@TCP
        arrays[f'action-{side}-pos'] = np.concatenate((target[:,joint_ids],gripper_fraction(target[:,finger_ids])),-1)
        arrays[f'action-{side}-pose'] = base@kinematics.link6(target[:,joint_ids])@TCP
    return {key:np.asarray(value,dtype=np.float64) for key,value in arrays.items()}


def kinematics_error(joint_pos,poses,kinematics,joint_ids):
    """Largest distance (m) between USD forward kinematics and the simulator's link_6, both arms."""
    root,link = pose_matrix(poses[...,0,:3],poses[...,0,3:]),pose_matrix(poses[...,1,:3],poses[...,1,3:])
    simulated = np.linalg.inv(root)@link
    return float(np.abs(simulated[...,:3,3]-kinematics.link6(joint_pos[...,joint_ids])[...,:3,3]).max())


def episode_name():
    """A 43-character URL-safe ID, like the real recordings."""
    return 'episode_'+base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b'=').decode()+'.npy.mp4'


def cut_video(source,destination,frames):
    """Copy the first frames of an H.264 stream without B-frames (decode order is display order)."""
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(source),'-map','0:v:0','-c','copy',
                    '-frames:v',str(frames),'-movflags','+faststart',str(destination)],check=True)
    info = probe_video(destination)
    if info['codec_name']!='h264' or info['pix_fmt']!='yuv420p' or int(info['nb_read_frames'])!=frames:
        raise ValueError(f'cut video does not have {frames} H.264 yuv420p frames: {destination}')
    return info


def write_episode(dataset,arrays,metadata,videos):
    """Publish one episode folder atomically; videos maps recorded camera names to full recordings."""
    name = episode_name()
    staging = Path(dataset)/f'.{name}.partial'
    staging.mkdir(parents=True)
    try:
        frames = len(arrays['timestamp'])
        for key,value in arrays.items():
            if len(value)!=frames:
                raise ValueError(f'{key} has {len(value)} frames, expected {frames}')
            np.save(staging/f'{key}.npy',value)
        for camera,source in videos.items():
            cut_video(source,staging/f'{camera}-images-rgb.mp4',frames)
        (staging/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        staging.rename(Path(dataset)/name)
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    return Path(dataset)/name


@contextmanager
def all_cameras_at_real_calibration():
    """Keep the wrist cameras the policy scene drops, mounted at the real-robot calibration.

    The policy environment builds YamBimanualSceneCfg right after launching Isaac and
    removes every camera but the top one. The scene module imports only once Isaac
    runs, so its class is swapped as the environment's launcher returns. The top camera
    is the pinned calibration of the VLA sim evaluation; the wrist cameras are the
    real crank_4310 bracket pose (WRIST_CAMERA_IN_FLANGE).
    """
    import isaaclab.app
    launcher,restore = isaaclab.app.AppLauncher,[]
    wrist = wrist_camera_offset()

    class Launcher(launcher):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            import yamlab.envs.yam_bimanual_scene as module
            scene = module.YamBimanualSceneCfg

            class SceneCfg(scene):
                def __post_init__(self):
                    super().__post_init__()
                    self.top_camera.offset.pos,self.top_camera.offset.rot = PINNED_TOP_POS_W,PINNED_TOP_ROT_OPENGL
                    for name in ('left_wrist_camera','right_wrist_camera'):
                        offset = getattr(self,name).offset
                        offset.pos,offset.rot = wrist

                def __setattr__(self,name,value):
                    if value is None and name in CAMERAS:
                        return
                    super().__setattr__(name,value)

            module.YamBimanualSceneCfg = SceneCfg
            restore.append((module,scene))

    isaaclab.app.AppLauncher = Launcher
    try:
        yield
    finally:
        isaaclab.app.AppLauncher = launcher
        for module,scene in restore:
            module.YamBimanualSceneCfg = scene


class RecordingDishEnv(MultiAssetDishEnv):
    """The unchanged policy environment, with a recorder called around every physics step."""
    recorder = None

    def physics_step(self,render=False):
        if self.recorder is not None:
            self.recorder.before_physics()
        super().physics_step(render)
        if self.recorder is not None:
            self.recorder.after_physics()


class WaveRecorder:
    """Frames and robot state of one wave of episodes reset together, at the video rate.

    Frame k is captured after round(k*steps_per_frame) physics steps of the wave. Joint
    targets are logged once per control step, before its physics, so a frame's action is
    the target the arm tracks from that frame on.
    """
    def __init__(self,env,directory,fps):
        self.env,self.directory,self.fps = env,Path(directory),fps
        self.steps_per_frame = 1/(fps*env.config['physics_dt'])
        self.link6 = env.left.body_names.index('link_6')
        self.writers = {}

    def start(self):
        self.recording = np.ones(self.env.num_envs,dtype=bool)
        self.counts = np.zeros(self.env.num_envs,dtype=int)
        self.physics = 0
        self.steps,self.joint_pos,self.poses,self.contact,self.targets = [],[],[],[],[]
        self.capture()

    def _arms(self,name):
        return torch.stack([getattr(arm.data,name) for arm in (self.env.left,self.env.right)],1)

    def before_physics(self):
        if self.physics%self.env.config['decimation']==0:
            self.targets.append(self._arms('joint_pos_target').cpu())

    def after_physics(self):
        self.physics += 1
        if self.physics==round(len(self.steps)*self.steps_per_frame):
            self.capture()

    def capture(self):
        env = self.env
        slots = np.flatnonzero(self.recording)
        if len(slots):
            env.sim.render()
            ids = torch.as_tensor(slots,device=env.device)
            for camera in CAMERAS:
                sensor = env.scene[camera]
                sensor.update(0.)  # a wave's first frame follows a reset, with no physics update since the last read
                images = sensor.data.output['rgb'][ids][...,:3].cpu().numpy()
                for slot,image in zip(slots.tolist(),images):
                    if (slot,camera) not in self.writers:
                        writer = RGBVideo(self.directory/f'slot{slot:04d}_{camera}.mp4',image.shape,self.fps)
                        if writer.stream.options.get('bf')!='0':
                            raise RuntimeError('frame-exact cuts need recordings without B-frames')
                        self.writers[slot,camera] = writer
                    self.writers[slot,camera].write(image)
        self.counts[slots] += 1
        self.steps.append(self.physics)
        self.joint_pos.append(self._arms('joint_pos').cpu())
        link = torch.stack([arm.data.body_pose_w[:,self.link6] for arm in (env.left,env.right)],1)
        self.poses.append(torch.stack((self._arms('root_pose_w'),link),2).cpu())
        self.contact.append(torch.linalg.vector_norm(env.grip_sensor.data.force_matrix_w,dim=-1).sum((1,2)).cpu())

    def take(self,slot,keep=True):
        """Stop recording a slot. Return its frames and finished recordings, or discard them."""
        self.recording[slot] = False
        videos = {}
        for camera,name in CAMERAS.items():
            writer = self.writers.pop((slot,camera),None)
            if writer is None:
                continue
            writer.close(publish=keep)
            if keep:
                videos[name] = writer.path
            else:
                writer.temporary.unlink(missing_ok=True)
        if not keep:
            return None
        count = int(self.counts[slot])
        return dict(steps=np.asarray(self.steps[:count]),videos=videos,
                    joint_pos=torch.stack([q[slot] for q in self.joint_pos[:count]]).numpy(),
                    poses=torch.stack([p[slot] for p in self.poses[:count]]).numpy(),
                    contact=torch.stack([c[slot] for c in self.contact[:count]]).numpy(),
                    targets=torch.stack([t[slot] for t in self.targets]).numpy())


def collection_output_directory(config,options,checkpoint,now=None):
    """<root>/<task>/<algorithm>/<run date>/<run time>/collections/<date>/<time>, beside evaluations."""
    evaluation = evaluation_output_directory(config,options,checkpoint,now=now)
    return evaluation.parents[2]/'collections'/evaluation.parent.name/evaluation.name


def collect(request,checkpoint,dataset,*,append=False):
    options = request['collection']
    checkpoint,dataset = Path(checkpoint).resolve(),Path(dataset).expanduser().resolve()
    data = torch.load(checkpoint,map_location='cpu',weights_only=False)
    if data.get('format') not in ('alphanist_dish_ppo_v1','alphanist_dish_actor_v1'):
        raise ValueError('incompatible AlphaNIST checkpoint')
    config = data['config']
    if not use_multi_assets(config['env']):
        raise ValueError('collection needs a multi-asset (plate/bin pair) checkpoint')
    action_mode = options.get('action_mode','deterministic')
    if action_mode not in ('deterministic','stochastic'):
        raise ValueError('collection.action_mode must be deterministic or stochastic')
    episodes,fps = options['episodes'],options['fps']
    if dataset.is_dir() and any(dataset.glob('episode_*')) and not append:
        raise FileExistsError(f'dataset already has episodes; pass --append to add more: {dataset}')
    dataset.mkdir(parents=True,exist_ok=True)
    output = collection_output_directory(config,options,checkpoint)
    output.mkdir(parents=True,exist_ok=False)
    env_cfg = relocated(copy.deepcopy(config['env']))
    env_cfg['num_envs'],env_cfg['seed'] = options['num_envs'],options['seed']
    # Finger-plate contact marks the release; the success check then also requires the fingers off the plate.
    release_force = env_cfg['outcome'].get('release_force') or options['release_force']
    env_cfg['outcome'] = dict(env_cfg['outcome'],release_force=release_force)
    pair_count = len(env_cfg['_assets']['pairs'])
    env_cfg['slot_pair_indices'] = [(options['seed']+i)%pair_count for i in range(env_cfg['num_envs'])]
    resolved = dict(checkpoint=str(checkpoint),dataset=str(dataset),collection=options,env=env_cfg)
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(resolved,sort_keys=False))
    print('ALPHANIST_COLLECT_START '+json.dumps(dict(output=str(output),dataset=str(dataset))),flush=True)
    random.seed(options['seed']);np.random.seed(options['seed']);torch.manual_seed(options['seed'])
    with all_cameras_at_real_calibration():
        env = RecordingDishEnv(env_cfg,None,render=True,allow_unprepared=True)
    # Visual-only edits, after the environment sampled its robot point cloud so observations match training.
    from isaaclab.sim.utils import get_current_stage
    stage,arms = get_current_stage(),[f'{root}/{arm}' for root in env.scene.env_prim_paths for arm in ('LeftArm','RightArm')]
    replace_wrist_camera_body(stage,arms)
    before = wrist_images(env)
    shade_gripper(stage,arms,options['gripper_visual'])
    # Nothing moves between the two reads, so only the gripper material can change the wrist views.
    if (wrist_images(env)-before>4).mean()<.01:
        raise RuntimeError('the gripper material edit did not reach the wrist camera renders')
    env.auto_reset,env.update_sampler,env.force_ordinary = False,False,False
    actor = make_actor(env.get_observations(),config['model'],env.num_actions).to(env.device).eval()
    actor.load_state_dict(data['actor_state_dict'])
    kinematics = ArmKinematics(env_cfg['robot_usd'])
    names = env.left.joint_names
    joint_ids = [names.index(f'joint{i}') for i in range(1,7)]
    finger_ids = [names.index('left_finger'),names.index('right_finger')]
    roots = torch.stack((env.left.data.root_pose_w,env.right.data.root_pose_w),1)[0].cpu().numpy()
    if not np.allclose(roots[:,3:],[1,0,0,0],atol=1e-6):
        raise ValueError('arm bases must share the world orientation')
    bases = np.round((roots[:,:3]-roots[:1,:3]).astype(np.float64),6)  # float32 noise off the 0.61 m spacing
    tail_frames = round(options.get('tail_seconds',0.)*fps)
    decimation,physics_dt = env_cfg['decimation'],env_cfg['physics_dt']
    temporary = Path(tempfile.mkdtemp(prefix='alphanist_collect_'))
    recorder = env.recorder = WaveRecorder(env,temporary,fps)
    rows,saved,wave = [],[],0
    try:
        while len(saved)<episodes:
            env.reset(ordinary=True)
            started = time.time()
            recorder.start()
            active = np.ones(env.num_envs,dtype=bool)
            saved_before = len(saved)
            for _ in range(env.max_episode_length):
                with torch.no_grad():
                    ids = torch.as_tensor(np.flatnonzero(active),device=env.device)
                    action = torch.zeros(env.num_envs,env.num_actions,device=env.device)
                    action[ids] = actor(env.get_observations()[ids],stochastic_output=action_mode=='stochastic')
                    _,_,done,extras = env.step(action)
                ended = (done|extras['success']).cpu().numpy()&active
                env.finished[torch.as_tensor(np.flatnonzero(ended),device=env.device)] = True
                for slot in np.flatnonzero(ended).tolist():
                    active[slot] = False
                    row = dict(wave=wave,slot=slot,success=bool(extras['success'][slot]),
                        steps=int(env.episode_length_buf[slot]),pair_index=int(env.pair_index[slot]),
                        plate=env_cfg['dish_ids'][int(env.asset_index[slot])],
                        bin=env_cfg['bin_ids'][int(env.bin_index[slot])],arm=('left','right')[int(env.arm_index[slot])],
                        termination='success' if bool(extras['success'][slot]) else
                                    'failure' if bool(extras['failed'][slot]) else 'timeout')
                    row['seconds'] = row['steps']*env.dt
                    record = recorder.take(slot,keep=row['success'] and len(saved)<episodes)
                    if record is not None:
                        row.update(save_episode(record,row,dataset=dataset,options=options,data=data,
                            checkpoint=checkpoint,started=started,release_force=release_force,
                            tail_frames=tail_frames,decimation=decimation,physics_dt=physics_dt,
                            kinematics=kinematics,bases=bases,joint_ids=joint_ids,finger_ids=finger_ids,
                            action_mode=action_mode,env=env))
                        if row.get('episode'):
                            saved.append(row['episode'])
                        for path in record['videos'].values():
                            path.unlink(missing_ok=True)
                    rows.append(row)
                    print('ALPHANIST_COLLECT_PROGRESS '+json.dumps(dict(saved=len(saved),target=episodes,
                        attempts=len(rows),successes=sum(r['success'] for r in rows),last=row)),flush=True)
                if not active.any() or len(saved)>=episodes:
                    break
            for slot in np.flatnonzero(active).tolist():
                recorder.take(slot,keep=False)
            if active.any() and len(saved)<episodes:
                raise RuntimeError('collection exceeded the episode horizon without terminal outcomes')
            if len(saved)==saved_before:
                raise RuntimeError(f'wave {wave} saved no episodes; check the checkpoint and assets')
            wave += 1
    finally:
        for slot,_ in list(recorder.writers):
            recorder.take(slot,keep=False)
        env.recorder = None
        shutil.rmtree(temporary,ignore_errors=True)
        summary = dict(checkpoint=str(checkpoint),training_updates=data.get('updates'),dataset=str(dataset),
            target=episodes,saved=saved,attempts=len(rows),successes=sum(r['success'] for r in rows),
            waves=wave,collection=options,release_force=release_force,episodes=rows,
            finished=datetime.now().astimezone().isoformat())
        (output/'collection.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('ALPHANIST_COLLECTION '+json.dumps(dict(output=str(output),dataset=str(dataset),saved=len(saved),
        attempts=len(rows),successes=summary['successes'])),flush=True)
    return summary


def save_episode(record,row,*,dataset,options,data,checkpoint,started,release_force,tail_frames,decimation,
                 physics_dt,kinematics,bases,joint_ids,finger_ids,action_mode,env):
    """Cut one successful recording tail_frames after the release and write it; returns fields for its summary row."""
    contact = record['contact']>=release_force
    contact[0] = False  # the reset frame's contact reading predates the reset
    release = release_frame(contact)
    if release is None:
        return dict(kept=False,reason='no finger release before success')
    frames = min(len(contact),release+1+tail_frames)
    steps = record['steps'][:frames]
    control = steps//decimation
    if control[-1]>=len(record['targets']):
        raise RuntimeError('a kept frame has no logged joint target')
    # Frame 0 is rendered straight after the reset; the simulator's link poses update with the first physics step.
    error = kinematics_error(record['joint_pos'][1:frames],record['poses'][1:frames],kinematics,joint_ids)
    if error>1e-3:
        raise RuntimeError(f'USD forward kinematics differs from the simulator by {error:.4f} m')
    arrays = episode_arrays(record['joint_pos'][:frames],record['targets'][control],started+steps*physics_dt,
                            kinematics,bases,joint_ids,finger_ids)
    fps = options['fps']
    metadata = dict(task_name=options['task_name'],env_loop_frequency=fps,duration=frames/fps,arm_type='yam',
        world_frame='left_arm',extrinsics=dict(right_arm_extrinsic=dict(
            position=bases[1].tolist(),rotation=[1,0,0,0])),
        sim=dict(source='isaaclab',policy='alphanist',checkpoint=str(checkpoint),training_updates=data.get('updates'),
            action_mode=action_mode,seed=options['seed'],wave=row['wave'],slot=row['slot'],
            pair_index=row['pair_index'],plate=row['plate'],bin=row['bin'],active_arm=row['arm'],
            start='ordinary',control_hz=1/env.dt,physics_dt=physics_dt,release_frame=release,
            tail_seconds=tail_frames/fps,release_force=release_force,frames_before_cut=len(contact),success_seconds=row['seconds'],
            camera_calibration=f'top: pinned VLA sim evaluation; wrist: {WRIST_CAMERA_SOURCE}',
            gripper_visual=dict(options['gripper_visual'],camera_mesh=str(WRIST_CAMERA_MESH)),fk_max_error_m=error))
    path = write_episode(dataset,arrays,metadata,record['videos'])
    return dict(kept=True,episode=path.name,frames=frames,release_frame=release)
