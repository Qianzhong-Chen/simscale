"""The one near-copy checker of the split registry (sweep_plan_v2 D2). Owner: pim-object.

A candidate training state (a reset-scene dict in the reset-manager schema) is a near-copy of a protected matched
scene when any object identity lies within object_radius_m of that identity's pose in the protected scene AND the
candidate's bin is the same bin type, within bin_radius_m and bin_yaw_deg of the protected scene's bin.

    from near_copy import load_protected, near_copy
    protected = load_protected(session="pim-object")          # E1 + F7 (pim-scenario: E1 only)
    hit = near_copy(scene, protected)                           # None, or (scene_id, identity)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

REGISTRY = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/splits/v1.json")


def load_protected(session: str = "default", registry: Path = REGISTRY,
                   extra: list[str] | None = None) -> dict:
    """Protected scenes for a session, as {scene_id: scene dict}, plus the rule. `extra` adds scene ids (a method may
    tighten, e.g. protect all 27)."""
    reg = json.loads(Path(registry).read_text())
    rule = reg["near_copy_rule"]
    groups = rule["protected"].get(session, rule["protected"]["default"])
    ids = sorted({s for g in groups for s in reg[g]} | set(extra or []))
    scenes_dir = Path(reg["scene_set"])
    return {"rule": rule, "scenes": {s: json.loads((scenes_dir / f"{s}.json").read_text()) for s in ids}}


def _wrap(a: float) -> float:
    return abs((a + math.pi) % (2 * math.pi) - math.pi)


def near_copy(scene: dict, protected: dict) -> tuple[str, str] | None:
    rule = protected["rule"]
    r_obj, r_bin, yaw = rule["object_radius_m"], rule["bin_radius_m"], math.radians(rule["bin_yaw_deg"])
    b = scene["bin"]
    for sid, ps in protected["scenes"].items():
        pb = ps["bin"]
        if pb["asset_id"] != b["asset_id"]:
            continue
        if math.dist(pb["position_m"][:2], b["position_m"][:2]) >= r_bin:
            continue
        if _wrap(float(pb.get("yaw_rad", 0.0)) - float(b.get("yaw_rad", 0.0))) >= yaw:
            continue
        for o in scene["objects"]:
            for po in ps["objects"]:
                if po["asset_id"] == o["asset_id"] and math.dist(po["position_m"][:2], o["position_m"][:2]) < r_obj:
                    return sid, o["asset_id"]
    return None
