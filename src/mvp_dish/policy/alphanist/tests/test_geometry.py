"""Mesh footprint regressions, including the observed deep-dish false negative."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pytest
import torch
from alphanist.geometry import MeshFootprints, mesh_vertices
from alphanist.outcome import DishOutcome, quaternion_apply


def test_deep_dish_pose_accepts_round_mesh_but_rotated_catalog_box_rejects():
    # Pose/bin from the diagnosed 60k near-grasp trajectory. This analytic round
    # fixture has the same catalog dimensions, without requiring NFS assets.
    angles = np.arange(72)*2*np.pi/72
    vertices = np.array([[.095*np.cos(a),.095*np.sin(a),z]
                         for a in angles for z in (0.,.047)], dtype=np.float32)
    state = torch.zeros(1,13)
    state[0,:7] = torch.tensor([.6069815159,.0729909539,.7626352310,
                               .2805354297,-.0060586170,-.0106637580,-.9597653151])
    bin_position = torch.tensor([[.60,.07,.7517]])
    bin_bounds = torch.tensor([[-.165,-.1167779737,0.],[.165,.1167779737,.08401749]])
    grippers = torch.tensor([[[.3,.3,1.2],[.3,-.3,1.2]]])
    support = torch.ones(1)
    geometry = MeshFootprints([vertices])
    bounds = geometry.world_bounds(state,torch.zeros(1,dtype=torch.long))
    outcome = DishOutcome(1,1.,'cpu')
    for _ in range(3):
        success,checks = outcome.update(state,bounds,bin_position,bin_bounds,grippers,support)
    assert bool(success[0]) and all(bool(v[0]) for v in checks.values())

    corners = torch.tensor([[x,y,z] for x in (-.095,.095) for y in (-.095,.095) for z in (0.,.047)])
    world = quaternion_apply(state[:,None,3:7],corners[None])+state[:,None,:3]
    _,old_checks = outcome.update(state,(world.amin(1),world.amax(1)),
                                 bin_position,bin_bounds,grippers,support)
    assert not bool(old_checks['inside'][0])
    # Genuine overhang is still rejected with the same 1 cm inset.
    outside = state.clone(); outside[:,1] += .03
    _,checks = outcome.update(outside,geometry.world_bounds(outside,torch.zeros(1,dtype=torch.long)),
                             bin_position,bin_bounds,grippers,support)
    assert not bool(checks['inside'][0])


@pytest.mark.parametrize('batch_size',[1,3,256])
def test_hull_extrema_match_all_vertices_for_multiple_assets_and_rotations(batch_size):
    generator = torch.Generator().manual_seed(73)
    vertices = [torch.randn(300,3,generator=generator).numpy(),
                np.array([[2.,3.,4.],[2.,3.,5.],[3.,3.,4.]],dtype=np.float32)]
    geometry = MeshFootprints(vertices,batch_size=batch_size)
    state = torch.randn(7,13,generator=generator)
    state[:,3:7] /= state[:,3:7].norm(dim=-1,keepdim=True)
    assets = torch.tensor([0,1,0,1,1,0,1])
    low,high = geometry.world_bounds(state,assets)
    for i,asset in enumerate(assets.tolist()):
        points = quaternion_apply(state[i,3:7].expand(len(vertices[asset]),-1),
                                  torch.from_numpy(vertices[asset]))+state[i,:3]
        torch.testing.assert_close(low[i],points.amin(0),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(high[i],points.amax(0),atol=2e-6,rtol=2e-6)


def test_usd_vertices_preserve_nested_transforms_scale_and_hidden_collision_geometry():
    pytest.importorskip('pxr')
    from pxr import Gf, Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage,'/Dish')
    root.AddTranslateOp().Set(Gf.Vec3d(10.,20.,30.))
    root.AddRotateZOp().Set(45.)
    root.AddScaleOp().Set(Gf.Vec3f(2.,2.,2.))
    group = UsdGeom.Xform.Define(stage,'/Dish/Group')
    group.AddTranslateOp().Set(Gf.Vec3d(.1,.2,.3))
    group.AddRotateZOp().Set(90.)
    visual = UsdGeom.Mesh.Define(stage,'/Dish/Group/Visual')
    visual.CreatePointsAttr([Gf.Vec3f(1.,0.,0.),Gf.Vec3f(0.,1.,0.),Gf.Vec3f(0.,0.,1.)])
    collider = UsdGeom.Mesh.Define(stage,'/Dish/Collider')
    collider.CreatePointsAttr([Gf.Vec3f(-2.,0.,0.)])
    collider.CreateVisibilityAttr('invisible')
    expected = np.array([[.2,2.4,.6],[-1.8,.4,.6],[.2,.4,2.6],[-4.,0.,0.]])
    actual = mesh_vertices(stage,'/Dish')
    assert len(actual) == len(expected)
    for point in expected:
        assert np.linalg.norm(actual-point,axis=1).min() < 1e-6


def test_real_deep_dish_mesh_matches_recorded_containment_audit_when_asset_is_available():
    pytest.importorskip('pxr')
    from pxr import Usd
    path = Path('/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim/objects/real2sim/dishes/cream_deep_dish.usd')
    if not path.is_file():
        pytest.skip('optional local asset for the diagnosed real-mesh pose is unavailable')
    stage = Usd.Stage.Open(str(path))
    geometry = MeshFootprints.from_stage(stage,[stage.GetDefaultPrim().GetPath()])
    state = torch.zeros(1,13)
    state[0,:7] = torch.tensor([.6069815159,.0729909539,.7626352310,
                               .2805354297,-.0060586170,-.0106637580,-.9597653151])
    low,high = geometry.world_bounds(state,torch.zeros(1,dtype=torch.long))
    torch.testing.assert_close(low[0],torch.tensor([.5122678659,-.0209068693,.7605849803]),atol=2e-6,rtol=0.)
    torch.testing.assert_close(high[0],torch.tensor([.7022259441,.1690660175,.8119509199]),atol=2e-6,rtol=0.)


@pytest.mark.parametrize('vertices',[[],[[float('nan'),0.,0.]],[[1.,2.]]])
def test_invalid_geometry_fails_instead_of_silently_using_catalog_box(vertices):
    with pytest.raises(ValueError,match='mesh vertices'):
        MeshFootprints([vertices])
