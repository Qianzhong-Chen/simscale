"""Spawn one rigid object per env from a per-env USD list with ONE template per distinct USD.

isaaclab.sim.MultiUsdFileCfg makes a template prim for every list entry. AnJDishEnv passes one entry per env
(4096), so it loaded 4096 templates (7 min of "Adding contact report API"), copied them, then deleted 4096
templates (the 21 min with no log line) and did the same for the bins (13 min). Here the templates are the distinct
USDs (30 objects, 2 bins) and each env copies its own template; the copied specs are the same as before (each old
template of the same USD authored the same specs), see check_authoring.py.

spawn_assigned_usd_files is spawn_multi_usd_file + spawn_multi_asset (isaaclab/sim/spawners/wrappers/wrappers.py)
with `proto = protos[assignment[index]]` instead of `protos[index % len(protos)]`, plus timing lines.
"""
from __future__ import annotations

import time


def unique_assignment(paths: list) -> tuple[list, list]:
    """Distinct paths in first-use order and, per env, the index of its path."""
    unique, index = [], {}
    for path in paths:
        if path not in index:
            index[path] = len(unique)
            unique.append(path)
    return unique, [index[p] for p in paths]


def spawn_assigned_usd_files(prim_path, cfg, translation=None, orientation=None, clone_in_fabric=False,
                             replicate_physics=False, template_hook=None):
    """template_hook(template_path, template_index) authors per-template physics BEFORE the per-env copies, on a
    still-small stage (the copies then carry it to every env; see env.py)."""
    import re

    import carb
    from pxr import Sdf

    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files import UsdFileCfg
    from isaaclab.sim.spawners.wrappers.wrappers_cfg import MultiAssetSpawnerCfg

    started = time.monotonic()
    usd_template_cfg = UsdFileCfg()
    for name, value in cfg.__dict__.items():
        if name in ("func", "usd_path", "random_choice", "assignment"):
            continue
        setattr(usd_template_cfg, name, value)
    multi = MultiAssetSpawnerCfg(assets_cfg=[usd_template_cfg.replace(usd_path=p) for p in cfg.usd_path])
    multi.random_choice = False
    if hasattr(cfg, "activate_contact_sensors"):
        multi.activate_contact_sensors = cfg.activate_contact_sensors

    stage = sim_utils.get_current_stage()
    root_path, asset_path = prim_path.rsplit("/", 1)
    is_regex = re.match(r"^[a-zA-Z0-9/_]+$", root_path) is None
    if is_regex and root_path != "":
        source_prim_paths = sim_utils.find_matching_prim_paths(root_path)
        if not source_prim_paths:
            raise RuntimeError(f"Unable to find source prim path: '{root_path}'. Please create the prim before spawning.")
    else:
        source_prim_paths = [root_path]
    if len(source_prim_paths) != len(cfg.assignment):
        raise ValueError(f"{len(source_prim_paths)} env prims for {len(cfg.assignment)} assignments")
    template_prim_path = sim_utils.get_next_free_prim_path("/World/Template", stage=stage)
    sim_utils.create_prim(template_prim_path, "Scope", stage=stage)
    proto_prim_paths = []
    for index, asset_cfg in enumerate(multi.assets_cfg):
        if multi.semantic_tags is not None:
            asset_cfg.semantic_tags = (multi.semantic_tags if asset_cfg.semantic_tags is None
                                       else asset_cfg.semantic_tags + multi.semantic_tags)
        for name in ("mass_props", "rigid_props", "collision_props", "activate_contact_sensors", "deformable_props"):
            value = getattr(multi, name)
            if hasattr(asset_cfg, name) and value is not None:
                setattr(asset_cfg, name, value)
        proto = f"{template_prim_path}/Asset_{index:04d}"
        asset_cfg.func(proto, asset_cfg, translation=translation, orientation=orientation,
                       clone_in_fabric=clone_in_fabric, replicate_physics=replicate_physics)
        if template_hook is not None:
            template_hook(proto, index)
        proto_prim_paths.append(proto)
    templates_s = time.monotonic() - started
    prim_paths = [f"{source}/{asset_path}" for source in source_prim_paths]
    with Sdf.ChangeBlock():
        for index, path in enumerate(prim_paths):
            env_spec = Sdf.CreatePrimInLayer(stage.GetRootLayer(), path)
            Sdf.CopySpec(env_spec.layer, Sdf.Path(proto_prim_paths[cfg.assignment[index]]), env_spec.layer, Sdf.Path(path))
    copy_s = time.monotonic() - started - templates_s
    sim_utils.delete_prim(template_prim_path, stage=stage)
    carb.settings.get_settings().set_bool("/isaaclab/spawn/multi_assets", True)
    print(f"ANJ_SPAWN {asset_path} templates={len(proto_prim_paths)} envs={len(prim_paths)} "
          f"template_s={templates_s:.1f} copy_s={copy_s:.1f} total_s={time.monotonic() - started:.1f}", flush=True)
    return stage.GetPrimAtPath(prim_paths[0])


def clone_with_source_hook(source_hook):
    """A spawn func for an articulation: Isaac Lab's spawn_from_usd + @clone (isaaclab/sim/utils/prims.py, copied)
    with source_hook(source_prim_path) run on the env_0 source BEFORE the Cloner copies it to the other envs."""
    def spawn(prim_path, cfg, *args, **kwargs):
        import re

        from isaacsim.core.cloner import Cloner
        from pxr import UsdGeom

        from isaaclab.sim.spawners.from_files import from_files
        from isaaclab.sim.utils.queries import find_matching_prim_paths
        from isaaclab.sim.utils.semantics import add_labels
        from isaaclab.sim.utils.stage import get_current_stage
        from isaaclab.utils.version import get_isaac_sim_version

        started = time.monotonic()
        stage = get_current_stage()
        prim_path = str(prim_path)
        if not prim_path.startswith("/"):
            raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
        root_path, asset_path = prim_path.rsplit("/", 1)
        is_regex = re.match(r"^[a-zA-Z0-9/_]+$", root_path) is None
        if is_regex and root_path != "":
            source_prim_paths = find_matching_prim_paths(root_path)
            if not source_prim_paths:
                raise RuntimeError(f"Unable to find source prim path: '{root_path}'. Please create the prim before spawning.")
        else:
            source_prim_paths = [root_path]
        prim_paths = [f"{source}/{asset_path}" for source in source_prim_paths]
        prim = from_files.spawn_from_usd.__wrapped__(prim_paths[0], cfg, *args, **kwargs)
        if hasattr(cfg, "visible"):
            imageable = UsdGeom.Imageable(prim)
            imageable.MakeVisible() if cfg.visible else imageable.MakeInvisible()
        if hasattr(cfg, "semantic_tags") and cfg.semantic_tags is not None:
            for semantic_type, semantic_value in cfg.semantic_tags:
                add_labels(prim, labels=[semantic_value.replace(" ", "_")],
                           instance_name=semantic_type.replace(" ", "_"), overwrite=False)
        if hasattr(cfg, "activate_contact_sensors") and cfg.activate_contact_sensors:
            from isaaclab.sim.schemas import schemas as _schemas
            _schemas.activate_contact_sensors(prim_paths[0])
        source_hook(prim_paths[0])
        hook_s = time.monotonic() - started
        if len(prim_paths) > 1:
            cloner = Cloner(stage=stage)
            if get_isaac_sim_version().major < 5:
                cloner.clone(prim_paths[0], prim_paths[1:], replicate_physics=False, copy_from_source=cfg.copy_from_source)
            else:
                cloner.clone(prim_paths[0], prim_paths[1:], replicate_physics=kwargs.get("replicate_physics", False),
                             copy_from_source=cfg.copy_from_source, clone_in_fabric=kwargs.get("clone_in_fabric", False))
        print(f"ANJ_SPAWN {asset_path} source+hook_s={hook_s:.1f} clone_s={time.monotonic() - started - hook_s:.1f} "
              f"envs={len(prim_paths)}", flush=True)
        return prim
    return spawn


def assigned_usd_cfg(per_env_paths: list, dedup: bool = True, template_hook=None, **kwargs):
    """A MultiUsdFileCfg-compatible spawner cfg with distinct templates and an explicit env -> template map.
    dedup=False keeps one template per env (the stock behaviour, with timing lines: a probe of the old cost)."""
    from isaaclab.sim import MultiUsdFileCfg
    from isaaclab.utils import configclass

    @configclass
    class AssignedUsdFileCfg(MultiUsdFileCfg):
        func = spawn_assigned_usd_files
        assignment: list = None

    unique, assignment = (unique_assignment(per_env_paths) if dedup else
                          (list(per_env_paths), list(range(len(per_env_paths)))))
    cfg = AssignedUsdFileCfg(usd_path=unique, assignment=assignment, random_choice=False, **kwargs)
    if template_hook is not None:
        import functools
        cfg.func = functools.partial(spawn_assigned_usd_files, template_hook=lambda proto, index: template_hook(
            proto, unique[index]))
    return cfg
