"""Per-reset object physics; source USDs remain unchanged.

The bounded scaling rule matches policy/vla/scripts/object_physics.py. The prior file is
an extracted snapshot of the authored USD mass and physics material, so CPU
reset generation does not require importing Isaac or USD.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

DEFAULT_PHYSICS_PRIORS = Path(__file__).with_name("physics_priors.json")


@dataclass(frozen=True)
class ObjectPhysicsTuning:
    mass_scale: float = 1.0
    static_scale: float = 1.0
    dynamic_scale: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mass_scale) and .5 <= self.mass_scale <= 1.0):
            raise ValueError("object mass scale must be between 0.5 and 1.0")
        if not (math.isfinite(self.static_scale) and 1.0 <= self.static_scale <= 2.5):
            raise ValueError("object static friction scale must be between 1.0 and 2.5")
        if not (math.isfinite(self.dynamic_scale) and 1.0 <= self.dynamic_scale <= 2.5):
            raise ValueError("object dynamic friction scale must be between 1.0 and 2.5")

    def as_dict(self) -> dict[str, float]:
        return {"mass_scale": self.mass_scale, "static_scale": self.static_scale,
                "dynamic_scale": self.dynamic_scale}


@lru_cache(maxsize=8)
def _read_priors(path: str, mtime_ns: int) -> dict:
    return json.loads(Path(path).read_text())["assets"]


def physics_for_asset(asset_id: str, tuning: ObjectPhysicsTuning,
                      priors_path: Path = DEFAULT_PHYSICS_PRIORS,
                      asset_usd: str | None = None) -> dict:
    path = Path(priors_path).resolve()
    records = _read_priors(str(path), path.stat().st_mtime_ns)
    if asset_id not in records:
        raise ValueError(f"missing authored physics prior for {asset_id}")
    source = records[asset_id]
    if asset_usd is not None and Path(source["usd"]).resolve() != Path(asset_usd).resolve():
        raise ValueError(f"physics prior USD mismatch for {asset_id}; refresh physics priors")
    base_mass = float(source["mass_kg"])
    base_static = float(source["static_friction"])
    base_dynamic = float(source["dynamic_friction"])
    if tuning.as_dict() == ObjectPhysicsTuning().as_dict():
        mass, static, dynamic = base_mass, base_static, base_dynamic
    else:
        mass = max(base_mass * .5, min(max(.03, base_mass * tuning.mass_scale), base_mass))
        static = min(1.2, base_static * tuning.static_scale)
        dynamic = min(1.0, static * .95, base_dynamic * tuning.dynamic_scale)
    return {"mass_kg": mass, "static_friction": static,
            "dynamic_friction": dynamic, "source_mass_kg": base_mass,
            "source_static_friction": base_static,
            "source_dynamic_friction": base_dynamic,
            "tuning": tuning.as_dict(), "source": "authored_usd_prior"}


def apply_scene_physics(stage, scene: dict, object_prim_paths: dict[str, str]) -> dict[str, dict]:
    """Apply each reset object's resolved values to its spawned reference.

    Call after spawning references and before ``sim.reset()``. The material path
    is discovered rather than assumed: older assets use ``initial_physics``
    and newer reconstructions use ``PhysicsPrior``.
    """
    from pxr import UsdPhysics

    applied = {}
    for entry in scene["objects"]:
        identity = entry["instance_id"]
        if identity not in object_prim_paths:
            raise ValueError(f"missing prim path for {identity}")
        path = object_prim_paths[identity]
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise ValueError(f"missing spawned object prim: {path}")
        materials = [child for child in stage.Traverse()
                     if str(child.GetPath()).startswith(path + "/") and
                     child.HasAPI(UsdPhysics.MaterialAPI)]
        if len(materials) != 1:
            raise ValueError(f"expected one physics material under {path}, found {len(materials)}")
        values = entry["physics"]
        mass = UsdPhysics.MassAPI(prim).GetMassAttr()
        if not mass.IsValid():
            raise ValueError(f"missing mass API on {path}")
        material = UsdPhysics.MaterialAPI(materials[0])
        mass.Set(float(values["mass_kg"]))
        material.GetStaticFrictionAttr().Set(float(values["static_friction"]))
        material.GetDynamicFrictionAttr().Set(float(values["dynamic_friction"]))
        applied[identity] = {"prim_path": path, "material_path": str(materials[0].GetPath()),
                             **{key: values[key] for key in
                                ("mass_kg", "static_friction", "dynamic_friction")}}
    return applied
