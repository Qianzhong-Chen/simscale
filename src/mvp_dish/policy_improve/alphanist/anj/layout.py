"""AlphaNIST-J layouts: real-station bin placements, the bin-side arm as the only placer, objects in its pick region.

Bin modes come from the 27 matched jam scenes (reset_scenes_sam3d_bins, env frame; arm bases at y = +-0.305):
  back-centre  x 0.67-0.81, y -0.07..0.13  (gray tub and blue crate)
  back-right   x 0.70-0.76, y -0.29..-0.13
  back-left    x 0.75-0.78, y  0.21..0.31
  yaw |yaw| <= 0.075 rad. Mode shares follow the 90 teleop demos (bin left 33, right 33, centre 24).
Placing arm (DEMO_PATTERN rule 2): right bin -> right arm; left bin -> left arm; centre bin -> right arm. The object
is drawn on the placing arm's half of the table, inside the demo pick region and its reach, clear of the bin, so
that arm picks it directly (no handover, no cross-table reach).
"""
from __future__ import annotations

import torch

DEFAULT_LAYOUT = {
    "bin_modes": {"centre": {"x": [0.70, 0.81], "y": [-0.07, 0.13], "arm": 1, "weight": 24},
                  "right": {"x": [0.70, 0.77], "y": [-0.29, -0.13], "arm": 1, "weight": 33},
                  "left": {"x": [0.74, 0.79], "y": [0.21, 0.31], "arm": 0, "weight": 33}},
    "bin_yaw": 0.075,
    "object_x": [0.42, 0.85],     # demo pick depth (DEMO_PATTERN p1..p99 0.36-0.89), cut where the 50 deg pinch is reachable
    "object_side_y": [0.10, 0.52],  # |y| on the placing arm's half (IK map: the 50 deg pinch fails near the midline)
    "pad_x_min": 0.42,            # near-rim pinch point (centre x - radius) at least this far forward (IK map)
    "fallback_mode": "centre",    # a slot whose drawn bin side has no direct-pick spot falls back to this side
    "object_reach": [0.25, 0.62],  # object centre XY distance from the placing arm base (IK map, grasps.py)
    "bin_reach": 0.45,            # nearest bin-rectangle point XY distance from the placing arm base
    "clearance": 0.03,            # object footprint vs yawed bin rectangle
    "table_half_y": 0.54,         # keep the object on the YAM table (|y| <= 0.55); the jam background's invisible
    "table_x_max": 0.99,          # table-extension collider (x 0.27-1.03, |y| <= 0.585) is not in the RL scene
    "spawn_clearance": 0.005,  # reset_matched DROP_M
    "max_attempts": 512,
}
MODES = ("centre", "right", "left")


def yawed_half_extent(half_xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """AABB half extents of a rectangle (N,2) rotated by yaw (N,)."""
    c, s = torch.cos(yaw).abs(), torch.sin(yaw).abs()
    return torch.stack((c * half_xy[:, 0] + s * half_xy[:, 1], s * half_xy[:, 0] + c * half_xy[:, 1]), -1)


def rect_distance(point_xy: torch.Tensor, centre_xy: torch.Tensor, half_xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """XY distance from points to a yawed rectangle (0 inside)."""
    d = point_xy - centre_xy
    c, s = torch.cos(yaw), torch.sin(yaw)
    local = torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), -1)
    outside = (local.abs() - half_xy).clamp_min(0)
    return torch.linalg.vector_norm(outside, dim=-1)


def sample_bin_layout(count, bin_bounds, config, *, generator=None, device="cpu", modes=None):
    """Returns bin position (N,3) [table-relative z set by caller], yaw (N,), mode index (N,), placing arm (N,)."""
    cfg = {**DEFAULT_LAYOUT, **(config or {})}
    names = list(cfg["bin_modes"])
    weights = torch.tensor([cfg["bin_modes"][m]["weight"] for m in names], dtype=torch.float32, device=device)
    if modes is None:
        modes = torch.multinomial(weights / weights.sum(), count, replacement=True, generator=generator)
    lo = torch.tensor([[cfg["bin_modes"][m]["x"][0], cfg["bin_modes"][m]["y"][0]] for m in names], device=device)
    hi = torch.tensor([[cfg["bin_modes"][m]["x"][1], cfg["bin_modes"][m]["y"][1]] for m in names], device=device)
    arm = torch.tensor([cfg["bin_modes"][m]["arm"] for m in names], device=device)[modes]
    xy = lo[modes] + torch.rand(count, 2, device=device, generator=generator) * (hi[modes] - lo[modes])
    yaw = (torch.rand(count, device=device, generator=generator) * 2 - 1) * cfg["bin_yaw"]
    pos = torch.zeros(count, 3, device=device)
    pos[:, :2] = xy
    return pos, yaw, modes, arm


def sample_object_xy(count, radius, bin_xy, bin_half, bin_yaw, arm, arm_positions, config, *, generator=None):
    """Object centres on the placing arm's half; returns (xy (N,2), ok (N,) bool)."""
    cfg = {**DEFAULT_LAYOUT, **(config or {})}
    device = radius.device
    sign = torch.where(arm == 0, 1., -1.)  # left arm y > 0
    x = cfg["object_x"][0] + torch.rand(count, device=device, generator=generator) * (cfg["object_x"][1] - cfg["object_x"][0])
    side = cfg["object_side_y"][0] + torch.rand(count, device=device, generator=generator) * (
        cfg["object_side_y"][1] - cfg["object_side_y"][0])
    xy = torch.stack((x, sign * side), -1)
    base = arm_positions[arm, :2]
    reach = torch.linalg.vector_norm(xy - base, dim=-1)
    ok = (reach >= cfg["object_reach"][0]) & (reach <= cfg["object_reach"][1])
    ok &= xy[:, 0] - radius >= cfg["pad_x_min"]
    ok &= (xy[:, 1].abs() + radius <= cfg["table_half_y"]) & (xy[:, 0] + radius <= cfg["table_x_max"])
    ok &= rect_distance(xy, bin_xy, bin_half, bin_yaw) > radius + cfg["clearance"]
    ok &= rect_distance(base, bin_xy, bin_half, bin_yaw) <= cfg["bin_reach"]
    return xy, ok


def modes_for_arms(arms: torch.Tensor, config, *, generator=None) -> torch.Tensor:
    """Bin side for a requested placing arm (SGS asks per arm): left -> left bin; right -> centre or right bin,
    in proportion to the demo weights."""
    cfg = {**DEFAULT_LAYOUT, **(config or {})}
    names = list(cfg["bin_modes"])
    weights = torch.tensor([cfg["bin_modes"][n]["weight"] for n in names], device=arms.device, dtype=torch.float32)
    arm_of = torch.tensor([cfg["bin_modes"][n]["arm"] for n in names], device=arms.device)
    probs = weights[None] * (arm_of[None] == arms[:, None])
    return torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=generator).squeeze(-1)


def sample_layouts_anj(object_bounds, bin_bounds, config, arm_positions, *, table_z, generator=None, modes=None):
    """Vectorized rejection sampling. object_bounds/bin_bounds (N,2,3) local bounds.

    Returns object position (N,3), bin position (N,3), bin yaw (N,), placing arm (N,), bin mode (N,)."""
    cfg = {**DEFAULT_LAYOUT, **(config or {})}
    device = object_bounds.device
    count = len(object_bounds)
    radius = ((object_bounds[:, 1, :2] - object_bounds[:, 0, :2]) / 2).amax(-1)
    bin_half = (bin_bounds[:, 1, :2] - bin_bounds[:, 0, :2]) / 2
    obj = torch.zeros(count, 3, device=device)
    bins = torch.zeros(count, 3, device=device)
    yaw = torch.zeros(count, device=device)
    arm = torch.zeros(count, dtype=torch.long, device=device)
    mode = torch.zeros(count, dtype=torch.long, device=device)
    pending = torch.ones(count, dtype=torch.bool, device=device)
    if modes is None:  # draw the bin side once per slot so rejections do not skew the demo mode shares
        weights = torch.tensor([m["weight"] for m in cfg["bin_modes"].values()], dtype=torch.float32, device=device)
        modes = torch.multinomial(weights / weights.sum(), count, replacement=True, generator=generator)
    fallback = torch.zeros(count, dtype=torch.bool, device=device)
    for attempt in range(cfg["max_attempts"]):
        ids = pending.nonzero().flatten()
        if not len(ids):
            break
        b, y, m, a = sample_bin_layout(len(ids), bin_bounds[ids], cfg, generator=generator, device=device,
                                       modes=modes[ids])
        xy, ok = sample_object_xy(len(ids), radius[ids], b[:, :2], bin_half[ids], y, a, arm_positions, cfg,
                                  generator=generator)
        accept = ids[ok]
        bins[accept], yaw[accept], arm[accept], mode[accept] = b[ok], y[ok], a[ok], m[ok]
        obj[accept, :2] = xy[ok]
        pending[accept] = False
        if attempt == cfg["max_attempts"] // 2 and cfg.get("fallback_mode") and bool(pending.any()):
            # Side bins leave the bin-side arm little room for a direct pick of a large plate (the demos hand over
            # there). Slots still pending after half the budget switch to the fallback side; counted in `fallback`.
            fallback[pending] = True
            modes = modes.clone()
            modes[pending] = list(cfg["bin_modes"]).index(cfg["fallback_mode"])
    if bool(pending.any()):
        raise RuntimeError(f"could not place {int(pending.sum())} AlphaNIST-J layouts; check layout ranges")
    sample_layouts_anj.last_fallback = fallback
    obj[:, 2] = table_z - object_bounds[:, 0, 2] + cfg["spawn_clearance"]
    bins[:, 2] = table_z - bin_bounds[:, 0, 2] + 0.001  # reset_matched: bins 1 mm above the table
    return obj, bins, yaw, arm, mode


def object_bin_boxes(obj, object_bounds, bins, bin_bounds, yaw, clearance):
    """Axis-aligned boxes (N,2,3) low/high of the object and the yawed bin, grown by clearance."""
    bin_half = yawed_half_extent((bin_bounds[:, 1, :2] - bin_bounds[:, 0, :2]) / 2, yaw)
    bin_low = torch.cat((bins[:, :2] - bin_half, bins[:, 2:3] + bin_bounds[:, 0, 2:3]), -1)
    bin_high = torch.cat((bins[:, :2] + bin_half, bins[:, 2:3] + bin_bounds[:, 1, 2:3]), -1)
    low = torch.stack((obj + object_bounds[:, 0], bin_low), 1) - clearance
    high = torch.stack((obj + object_bounds[:, 1], bin_high), 1) + clearance
    return low, high


def quat_yaw(yaw: torch.Tensor) -> torch.Tensor:
    return torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), -1)


def yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    return 2 * torch.atan2(q[..., 3], q[..., 0])


def mode_name(index: int) -> str:
    return list(DEFAULT_LAYOUT["bin_modes"])[index]


__all__ = ["DEFAULT_LAYOUT", "sample_layouts_anj", "object_bin_boxes", "quat_yaw", "yaw_from_quat", "rect_distance",
           "yawed_half_extent"]


def sample_layouts_nearest(plate_bounds, bin_bounds, config, arm_positions, *, generator=None, arm_indices=None,
                           draws=64):
    """The old AlphaNIST layout (alphanist/layout.sample_layouts, env.randomization) with batched draws.

    Same rule: plate and bin centres uniform in plate_xy / bin_xy, the arm nearest the plate, accepted when the
    footprints are separated by `clearance` on x or y and both centres are within max_arm_reach_xy of that arm (and,
    if given, the arm equals arm_indices). Each round draws `draws` candidates per pending slot and keeps the first
    accepted one, which has the same distribution as the old one-candidate-per-round loop; max_attempts counts
    candidates per slot. The old loop needs ~1/p rounds of small kernels at acceptance p (1-14% with the v2 bins)."""
    device = plate_bounds.device
    count = len(plate_bounds)
    box = torch.as_tensor(config["plate_xy"], device=device, dtype=torch.float32)
    bin_box = torch.as_tensor(config["bin_xy"], device=device, dtype=torch.float32)
    arms_xy = torch.as_tensor(arm_positions, device=device, dtype=torch.float32)[:, :2]
    half_plate = (plate_bounds[:, 1, :2] - plate_bounds[:, 0, :2]) / 2
    half_bin = (bin_bounds[:, 1, :2] - bin_bounds[:, 0, :2]) / 2
    plate = torch.zeros(count, 3, device=device)
    bins = torch.zeros_like(plate)
    arm = torch.zeros(count, dtype=torch.long, device=device)
    pending = torch.ones(count, dtype=torch.bool, device=device)
    for _ in range(-(-config.get("max_attempts", 256) // draws)):
        ids = pending.nonzero().flatten()
        if not len(ids):
            break
        p = box[0] + torch.rand(len(ids), draws, 2, device=device, generator=generator) * (box[1] - box[0])
        b = bin_box[0] + torch.rand(len(ids), draws, 2, device=device, generator=generator) * (bin_box[1] - bin_box[0])
        a = (p[:, :, None] - arms_xy).square().sum(-1).argmin(-1)  # nearest arm (alphanist.layout.nearest_arm)
        centre = arms_xy[a]
        separated = ((p - b).abs() > half_plate[ids, None] + half_bin[ids, None] + config["clearance"]).any(-1)
        reach = config["max_arm_reach_xy"]
        ok = separated & ((b - centre).norm(dim=-1) <= reach) & ((p - centre).norm(dim=-1) <= reach)
        if arm_indices is not None:
            ok &= a == torch.as_tensor(arm_indices, device=device)[ids, None]
        found = ok.any(-1)
        first = ok.float().argmax(-1)
        done, k = ids[found], first[found]
        plate[done, :2], bins[done, :2], arm[done] = p[found, k], b[found, k], a[found, k]
        pending[done] = False
    if bool(pending.any()):
        raise RuntimeError(f"could not sample {int(pending.sum())} nonoverlapping reachable layouts; "
                           "check randomization ranges")
    plate[:, 2] = config["table_z"] - plate_bounds[:, 0, 2] + config.get("spawn_clearance", .003)
    bins[:, 2] = config["table_z"] - bin_bounds[:, 0, 2]
    return plate, bins, arm
