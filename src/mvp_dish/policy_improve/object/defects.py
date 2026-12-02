"""Open asset-defect tags for a scene (user direction 2026-11-16 night: include defective objects, tag them so training
can filter). Tags come from the scene contents only, so they can be recomputed at export time.

  crate_width        any blue-crate scene (SAM 3D crate inner width unmeasured; plates fit with 1-16 mm)
  rim_pinch          any plate/saucer in the scene (sim rim pinch pivots; rim-pinch hold test not passed)
  white_plate_render white_ring_plate present (renders gray with dark rings; real is white on white)
  tumbler_rim        dark_tumbler present (sim rim grip more forgiving than real)
  kinematic_bin      always (the sim bin cannot be pushed)
"""
from __future__ import annotations


def defect_tags(scene: dict) -> list[str]:
    tags = {"kinematic_bin"}
    if scene["bin"]["asset_id"] == "blue_crate":
        tags.add("crate_width")
    ids = [o["asset_id"] for o in scene["objects"]]
    if any(o.get("asset_class") == "dishes" for o in scene["objects"]):
        tags.add("rim_pinch")
    if "white_ring_plate" in ids:
        tags.add("white_plate_render")
    if "dark_tumbler" in ids:
        tags.add("tumbler_rim")
    return sorted(tags)
