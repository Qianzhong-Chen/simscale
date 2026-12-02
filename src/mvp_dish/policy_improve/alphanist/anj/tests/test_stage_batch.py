"""stage_batch: record the authoring of one env with the Usd API, replay it to other envs at the Sdf level, and
get the same authored specs and composed bindings (plain pxr; Isaac Lab's PhysX schemas are not needed)."""
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdPhysics, UsdShade  # noqa: E402

from conftest import need  # noqa: E402


def bind_like_isaaclab(stage, finger_path, material_path):
    """isaaclab.sim.utils.bind_physics_material with apply_nested: bind on the first collider of each branch."""
    queue = [stage.GetPrimAtPath(finger_path)]
    bound = 0
    while queue:
        prim = queue.pop(0)
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            queue += prim.GetChildren()
            continue
        api = UsdShade.MaterialBindingAPI(prim) if prim.HasAPI(UsdShade.MaterialBindingAPI) else \
            UsdShade.MaterialBindingAPI.Apply(prim)
        api.Bind(UsdShade.Material(stage.GetPrimAtPath(material_path)),
                 bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
        bound += 1
    return bound


def build(n, robot):
    stage = Usd.Stage.CreateInMemory()
    for i in range(n):
        stage.DefinePrim(f"/World/envs/env_{i}/LeftArm").GetReferences().AddReference(robot)
        box = UsdPhysics.RigidBodyAPI.Apply(stage.DefinePrim(f"/World/envs/env_{i}/PolicyPlate", "Cube").GetPrim())
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        UsdPhysics.MassAPI.Apply(box.GetPrim())
    return stage


def author(stage, i):
    root = f"/World/envs/env_{i}"
    count = 0
    for finger in ("left_finger", "right_finger"):
        path = f"{root}/LeftArm/arm/{finger}"
        mat = UsdShade.Material.Define(stage, path + "/serratedPadMaterial").GetPrim()
        api = UsdPhysics.MaterialAPI.Apply(mat)
        api.CreateStaticFrictionAttr().Set(1.6)
        api.CreateDynamicFrictionAttr().Set(1.3)
        api.CreateRestitutionAttr().Set(0.0)
        count += bind_like_isaaclab(stage, path, path + "/serratedPadMaterial")
    plate = stage.GetPrimAtPath(f"{root}/PolicyPlate")
    UsdPhysics.MassAPI(plate).GetMassAttr().Set(0.1768)
    UsdPhysics.RigidBodyAPI(plate).CreateKinematicEnabledAttr().Set(True)
    return count


def test_record_and_replay_gives_identical_specs_and_bindings(config):
    from anj import stage_batch
    stage = build(4, need(config["env"]["robot_usd"]).as_posix())
    reference = build(4, config["env"]["robot_usd"])
    layer = stage.GetRootLayer()
    roots = ["/World/envs/env_0/LeftArm", "/World/envs/env_0/PolicyPlate"]
    counts = []
    changes = stage_batch.record(layer, roots, lambda: counts.append(author(stage, 0)))
    assert counts[0] > 0 and changes[roots[0]] and changes[roots[1]]
    with Sdf.ChangeBlock():
        for i in range(1, 4):
            for root in roots:
                stage_batch.replay(layer, changes[root], root, root.replace("env_0", f"env_{i}"))
    for i in range(4):  # the reference stage authors every env with the Usd API (the old per-env loop)
        author(reference, i)
    for i in range(4):
        env = f"/World/envs/env_{i}"
        assert (stage_batch.canonical(layer, env, env) == stage_batch.canonical(reference.GetRootLayer(), env, env))
        assert stage_batch.canonical(layer, env, env) == stage_batch.canonical(layer, "/World/envs/env_0", "/World/envs/env_0")
    # composed: every bound collider of env_3 points at env_3's own material, with the recorded strength
    bound = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_3/LeftArm/arm/left_finger")):
        rel = prim.GetRelationship("material:binding:physics")
        if rel and rel.GetTargets():
            assert rel.GetTargets()[0] == Sdf.Path("/World/envs/env_3/LeftArm/arm/left_finger/serratedPadMaterial")
            assert rel.GetMetadata("bindMaterialAs") == "strongerThanDescendants"
            bound += 1
    assert bound > 0
    assert UsdPhysics.MassAPI(stage.GetPrimAtPath("/World/envs/env_2/PolicyPlate")).GetMassAttr().Get() == pytest.approx(0.1768)


def test_remap_and_delta_rules():
    from anj import stage_batch
    src, dst = Sdf.Path("/World/envs/env_0"), Sdf.Path("/World/envs/env_7")
    op = Sdf.PathListOp()
    op.prependedItems = [Sdf.Path("/World/envs/env_0/a/m"), Sdf.Path("/Other/x")]
    out = stage_batch.remap(op, src, dst)
    assert list(out.prependedItems) == [Sdf.Path("/World/envs/env_7/a/m"), Sdf.Path("/Other/x")]
    with pytest.raises(ValueError):
        stage_batch.delta({"a": ("prim", {})}, {})
    changes = stage_batch.delta({"a": ("prim", {"specifier": 1})}, {"a": ("prim", {"specifier": 1, "x": 2}),
                                                                  "a/b": ("prim", {"y": 3})})
    assert changes == [("a", "prim", {"x": 2}, False), ("a/b", "prim", {"y": 3}, True)]


def test_unique_assignment_keeps_first_use_order():
    from anj.fast_spawn import unique_assignment
    unique, index = unique_assignment(["b.usd", "a.usd", "b.usd", "c.usd", "a.usd"])
    assert unique == ["b.usd", "a.usd", "c.usd"] and index == [0, 1, 0, 2, 1]
    assert [unique[i] for i in index] == ["b.usd", "a.usd", "b.usd", "c.usd", "a.usd"]


def test_subtree_copy_matches_per_env_authoring(config):
    """The env.py fast path: author env_0, check the rest were clone-identical, CopySpec the authored subtrees."""
    from anj import stage_batch
    robot = need(config["env"]["robot_usd"]).as_posix()
    stage, reference = build(4, robot), build(4, robot)
    layer = stage.GetRootLayer()
    subs = ["LeftArm/arm/left_finger", "LeftArm/arm/right_finger", "PolicyPlate"]
    # the root layer must hold clone-identical subtrees before authoring (Isaac Lab clones env_0)
    for i in range(4):
        for sub in subs:
            Sdf.CreatePrimInLayer(layer, f"/World/envs/env_{i}/{sub}")
            Sdf.CreatePrimInLayer(reference.GetRootLayer(), f"/World/envs/env_{i}/{sub}")
    for sub in subs:
        stage_batch.check_clone_identical(layer, f"/World/envs/env_0/{sub}", [f"/World/envs/env_{i}/{sub}" for i in (1, 2, 3)])
    changes = stage_batch.record(layer, ["/World/envs/env_0"], lambda: author(stage, 0))
    assert not stage_batch.outside(changes, subs)
    with Sdf.ChangeBlock():
        for i in (1, 2, 3):
            for sub in subs:
                stage_batch.copy_subtree(layer, f"/World/envs/env_0/{sub}", f"/World/envs/env_{i}/{sub}")
    for i in range(4):
        author(reference, i)
    for i in range(4):
        env = f"/World/envs/env_{i}"
        assert stage_batch.canonical(layer, env, env) == stage_batch.canonical(reference.GetRootLayer(), env, env)
    rel = stage.GetPrimAtPath("/World/envs/env_2/LeftArm/arm/right_finger/collisions").GetChildren()[0] \
        .GetRelationship("material:binding:physics")
    assert rel.GetTargets() == [Sdf.Path("/World/envs/env_2/LeftArm/arm/right_finger/serratedPadMaterial")]
    with pytest.raises(ValueError):  # a different subtree is not clone-identical
        stage_batch.check_clone_identical(layer, "/World/envs/env_0/PolicyPlate", ["/World/envs/env_1/LeftArm/arm/left_finger"])
