"""Per-instance object physics tuning without copying source USD assets."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ObjectPhysicsTuning:
    mass_scale: float = 1.0
    static_scale: float = 1.0
    dynamic_scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0.5 <= self.mass_scale <= 1.0:
            raise ValueError("object mass scale must be between 0.5 and 1.0")
        if not 1.0 <= self.static_scale <= 2.5:
            raise ValueError("object static friction scale must be between 1.0 and 2.5")
        if not 1.0 <= self.dynamic_scale <= 2.5:
            raise ValueError("object dynamic friction scale must be between 1.0 and 2.5")

    @property
    def enabled(self) -> bool:
        return (self.mass_scale, self.static_scale, self.dynamic_scale) != (1.0, 1.0, 1.0)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def tuned_variant(variant: dict, tuning: ObjectPhysicsTuning) -> dict:
    """Return manifest metadata with the same bounded rule as physics round 5."""
    if not tuning.enabled:
        return variant
    base_mass = float(variant["mass_kg"])
    base_static = float(variant["static_friction"])
    base_dynamic = float(variant["dynamic_friction"])
    mass = max(base_mass * 0.5, min(max(0.03, base_mass * tuning.mass_scale), base_mass))
    static = min(1.2, base_static * tuning.static_scale)
    dynamic = min(1.0, static * 0.95, base_dynamic * tuning.dynamic_scale)
    return {**variant, "mass_kg": mass, "static_friction": static,
            "dynamic_friction": dynamic, "source_mass_kg": base_mass,
            "source_static_friction": base_static,
            "source_dynamic_friction": base_dynamic}


def apply_physics_override(stage, prim_path: str, variant: dict) -> None:
    """Author stronger opinions on a spawned USD reference before sim.reset()."""
    from pxr import UsdPhysics

    root = stage.GetPrimAtPath(prim_path)
    if not root.IsValid():
        raise ValueError(f"missing spawned object prim: {prim_path}")
    mass = UsdPhysics.MassAPI(root).GetMassAttr()
    material_path = prim_path + "/Looks/initial_physics"
    material = UsdPhysics.MaterialAPI.Get(stage, material_path)
    if not mass.IsValid() or not material.GetPrim().IsValid():
        raise ValueError(f"missing mass or physics material at {prim_path}")
    mass.Set(float(variant["mass_kg"]))
    material.GetStaticFrictionAttr().Set(float(variant["static_friction"]))
    material.GetDynamicFrictionAttr().Set(float(variant["dynamic_friction"]))
