"""Sim data collection: frame timing, release cut, real-format arrays, kinematics and episode files."""
from pathlib import Path
from datetime import datetime
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pytest
import alphanist.collection as collection
from alphanist.collection import (TCP, ArmKinematics, episode_arrays, gripper_fraction, release_frame,
                                  write_episode, collection_output_directory, wrist_camera_offset,
                                  wrist_camera_in_link6, relocated, read_stl)
from rsl_rl.storage.vla_warmup_cache import RGBVideo
from rsl_rl.utils.video import probe_video

ROBOT_USD = Path('/nfs_us_2/david_chen/yamlab_assets/mvp_dish/vla/yam_xdof_crankshaft_serrated.usd')
REAL_EPISODE = Path('/nfs_us/david_chen/dataset/tshirt_pref_300_raw/'
                    'episode_3SuL0lEFqGT8GqZIvhxdXrlx_fjdCwN67-gFnhu1qs4.npy.mp4')
needs_nfs = pytest.mark.skipif(not (ROBOT_USD.is_file() and REAL_EPISODE.is_dir()),reason='NFS robot/reference data')


def test_thirty_hz_frames_use_the_nearest_physics_step():
    steps_per_frame = 1/(30*5e-3)
    steps = [round(k*steps_per_frame) for k in range(31)]
    assert steps[:7] == [0,7,13,20,27,33,40]
    assert steps[30] == 200  # one second of 5 ms physics
    assert max(abs(s*5e-3-k/30) for k,s in enumerate(steps)) <= 2.5e-3


@pytest.mark.parametrize('contact,expected',[
    ([0,1,1,1,0,0,0],4),       # gripped, then released
    ([0,1,0,1,1,0,0],5),       # a regrasp moves the cut to the last release
    ([0,0,1,1,1,1,1],None),    # still touching at success
    ([0,0,0,0],None),          # never touched
])
def test_release_is_the_first_frame_after_the_last_contact(contact,expected):
    assert release_frame(np.array(contact,dtype=bool)) == expected


def test_gripper_fraction_matches_the_real_open_and_closed_values():
    np.testing.assert_allclose(gripper_fraction([[-.0475,-.0475],[0.,0.],[-.02375,-.02375],[.001,.001]]),
                               [[1.],[0.],[.5],[0.]])


@needs_nfs
def test_usd_kinematics_reproduce_real_end_effector_poses():
    kinematics = ArmKinematics(ROBOT_USD)
    right = np.eye(4);right[1,3] = -.61
    for side,base in (('left',np.eye(4)),('right',right)):
        q = np.load(REAL_EPISODE/f'{side}-joint_pos.npy')[::50]
        poses = np.load(REAL_EPISODE/f'{side}-joint_pose.npy')[::50]
        np.testing.assert_allclose(base@kinematics.link6(q)@TCP,poses,atol=1e-6)
        commands = np.load(REAL_EPISODE/f'action-{side}-pos.npy')[::50]
        np.testing.assert_allclose(base@kinematics.link6(commands)@TCP,
                                   np.load(REAL_EPISODE/f'action-{side}-pose.npy')[::50],atol=1e-6)


def _fake_kinematics():
    class Kinematics:
        def link6(self,q):
            pose = np.broadcast_to(np.eye(4),np.shape(q)[:-1]+(4,4)).copy()
            pose[...,:3,3] = np.asarray(q)[...,:3]
            return pose
    return Kinematics()


def test_episode_arrays_have_the_real_file_names_shapes_and_frames():
    frames = 5
    joint_pos = np.zeros((frames,2,8));joint_pos[:,:,6:] = -.0475
    joint_pos[:,0,:6] = np.arange(6)*.1
    targets = joint_pos.copy();targets[:,0,6:] = 0.
    arrays = episode_arrays(joint_pos,targets,100+np.arange(frames)/30,_fake_kinematics(),
                            np.array([[0,0,0],[0,-.61,0]]),list(range(6)),[6,7])
    reference = {path.stem:np.load(path,mmap_mode='r') for path in REAL_EPISODE.glob('*.npy')} if REAL_EPISODE.is_dir() else {}
    assert set(arrays) == {'timestamp','left-joint_pos','left-gripper_pos','left-joint_pose','action-left-pos',
        'action-left-pose','right-joint_pos','right-gripper_pos','right-joint_pose','action-right-pos','action-right-pose'}
    for key,value in arrays.items():
        assert value.dtype == np.float64 and len(value) == frames
        if key in reference:
            assert value.shape[1:] == reference[key].shape[1:]
    np.testing.assert_allclose(arrays['left-gripper_pos'],1.)
    np.testing.assert_allclose(arrays['action-left-pos'][:,6],0.)
    np.testing.assert_allclose(arrays['action-right-pos'][:,6],1.)
    np.testing.assert_allclose(arrays['right-joint_pose'][:,:3,3],(TCP[:3,3]+[0,-.61,0])[None].repeat(frames,0))


def test_written_episode_is_cut_to_the_kept_frames(tmp_path):
    videos = {}
    for camera in ('top_camera','left_camera','right_camera'):
        writer = RGBVideo(tmp_path/f'{camera}.mp4',(48,64,3),30)
        for index in range(40):
            writer.write(np.full((48,64,3),index*6,dtype=np.uint8))
        writer.close()
        videos[camera] = writer.path
    frames = 23
    arrays = {'timestamp':np.arange(frames)/30,'left-joint_pos':np.zeros((frames,6))}
    dataset = tmp_path/'dataset'
    path = write_episode(dataset,arrays,{'task_name':'t','env_loop_frequency':30},videos)
    assert path.name.startswith('episode_') and path.name.endswith('.npy.mp4') and len(path.name) == len('episode_')+43+8
    assert [p.name for p in dataset.iterdir()] == [path.name]
    assert sorted(p.name for p in path.iterdir()) == ['left-joint_pos.npy','left_camera-images-rgb.mp4','metadata.json',
        'right_camera-images-rgb.mp4','timestamp.npy','top_camera-images-rgb.mp4']
    for camera in videos:
        info = probe_video(path/f'{camera}-images-rgb.mp4')
        assert (info['codec_name'],info['pix_fmt'],int(info['nb_read_frames'])) == ('h264','yuv420p',frames)
    import av
    with av.open(str(path/'top_camera-images-rgb.mp4')) as container:
        assert container.streams.video[0].average_rate == 30
        last = list(container.decode(video=0))[-1].to_ndarray(format='rgb24')
    assert abs(float(last.mean())-(frames-1)*6) < 3  # the kept frames are the first ones
    assert json.loads((path/'metadata.json').read_text())['env_loop_frequency'] == 30


def test_failed_write_leaves_no_episode(tmp_path):
    with pytest.raises(ValueError):
        write_episode(tmp_path,{'timestamp':np.zeros(3),'left-joint_pos':np.zeros((2,6))},{},{})
    assert list(tmp_path.iterdir()) == []


def test_wrist_camera_is_the_crank_bracket_pose_in_link6():
    from scipy.spatial.transform import Rotation
    camera = wrist_camera_in_link6()
    # 80 mm off the flange axis and 66 mm out along it, 0.3 mm to the side (link_6 x and y point opposite the flange's).
    np.testing.assert_allclose(camera[:3,3],[-.0017,.080,.066],atol=1e-12)
    # The optical axis leans 50 deg from the approach axis back toward the gripper centreline.
    np.testing.assert_allclose(camera[:3,2],[0,-np.sin(np.radians(50)),np.cos(np.radians(50))],atol=1e-5)  # 6-digit quaternion
    np.testing.assert_allclose(camera[:3,1],[0,-np.cos(np.radians(50)),-np.sin(np.radians(50))],atol=1e-5)
    position,(w,x,y,z) = wrist_camera_offset()
    np.testing.assert_allclose(position,camera[:3,3])
    # Isaac's OpenGL camera looks down its -Z with +Y up.
    opengl = Rotation.from_quat([x,y,z,w]).as_matrix()
    np.testing.assert_allclose(opengl,camera[:3,:3]@np.diag([1.,-1.,-1.]),atol=1e-6)


def test_relocated_rewrites_only_missing_moved_roots(tmp_path,monkeypatch):
    new = tmp_path/'new';(new/'robots').mkdir(parents=True)
    kept = tmp_path/'kept';kept.mkdir()
    monkeypatch.setattr(collection,'MOVED_ROOTS',{f'{tmp_path}/old/':f'{new}/',f'{tmp_path}/':f'{tmp_path}/elsewhere/'})
    config = {'robot_usd':f'{tmp_path}/old/robots/a.usd','pairs':[[f'{tmp_path}/old/b.usd',3]],
              'kept':f'{kept}/c.pt','note':'old/robots'}
    assert relocated(config) == {'robot_usd':f'{new}/robots/a.usd','pairs':[[f'{new}/b.usd',3]],
                                 'kept':f'{kept}/c.pt','note':'old/robots'}


def test_read_stl_merges_shared_corners(tmp_path):
    corners = np.array([[[0,0,0],[1,0,0],[0,1,0]],[[1,0,0],[1,1,0],[0,1,0]]],dtype='<f4')
    record = np.zeros(2,np.dtype([('normal','<f4',3),('corners','<f4',(3,3)),('attribute','<u2')]))
    record['corners'] = corners
    path = tmp_path/'quad.stl'
    path.write_bytes(b'\0'*80+np.uint32(2).tobytes()+record.tobytes())
    vertices,triangles = read_stl(path)
    assert vertices.shape == (4,3) and triangles.shape == (2,3)
    np.testing.assert_allclose(vertices[triangles],corners)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        read_stl(path)


def test_collection_summary_sits_beside_the_run_evaluations(tmp_path):
    checkpoint = tmp_path/'rl_ckpt/task/model/20261022/013704/checkpoint.pt'
    output = collection_output_directory({'task':'delivery_single_dish'},{'output_root':str(tmp_path/'out')},
                                         checkpoint,now=datetime(2026,10,25,12,34,56))
    assert output == tmp_path/'out/delivery_single_dish/alphanist/20261022/013704/collections/20261025/123456'
