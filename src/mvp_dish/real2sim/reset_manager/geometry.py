"""Small pure geometry helpers for reset placement and station checks."""

from math import hypot, sqrt


def rotated_bounds_xy(object_xyz, quaternion_wxyz, local_bounds_m):
    """World XY AABB of all eight corners of a rotated local 3D bound."""
    w, x, y, z = (float(v) for v in quaternion_wxyz)
    norm = sqrt(w*w + x*x + y*y + z*z)
    if norm < 1e-8:
        raise ValueError("zero quaternion")
    w, x, y, z = (v / norm for v in (w, x, y, z))
    rotation = (
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
    )
    points = []
    for local_x in (local_bounds_m[0][0], local_bounds_m[1][0]):
        for local_y in (local_bounds_m[0][1], local_bounds_m[1][1]):
            for local_z in (local_bounds_m[0][2], local_bounds_m[1][2]):
                local = (local_x, local_y, local_z)
                points.append((object_xyz[0] + sum(a*b for a, b in zip(rotation[0], local)),
                               object_xyz[1] + sum(a*b for a, b in zip(rotation[1], local))))
    return [[min(px for px, _ in points), min(py for px, py in points)],
            [max(px for px, py in points), max(py for px, py in points)]]


def round_bounds_xy(object_xyz, quaternion_wxyz, local_bounds_m, samples=32):
    """World XY AABB of a rotationally symmetric object (axis = local +Z).

    Its footprint does not change with yaw, so rotating the square local box (rotated_bounds_xy)
    would inflate it by up to sqrt(2); this bounds the rotated base and rim circles instead.
    """
    from math import cos, pi, sin
    radius = max(abs(local_bounds_m[0][0]), abs(local_bounds_m[1][0]),
                 abs(local_bounds_m[0][1]), abs(local_bounds_m[1][1]))
    w, x, y, z = (float(v) for v in quaternion_wxyz)
    norm = sqrt(w*w + x*x + y*y + z*z)
    if norm < 1e-8:
        raise ValueError("zero quaternion")
    w, x, y, z = (v / norm for v in (w, x, y, z))
    rotation = (
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
    )
    points = []
    for local_z in (local_bounds_m[0][2], local_bounds_m[1][2]):
        for k in range(samples):
            angle = 2 * pi * k / samples
            local = (radius * cos(angle), radius * sin(angle), local_z)
            points.append((object_xyz[0] + sum(a*b for a, b in zip(rotation[0], local)),
                           object_xyz[1] + sum(a*b for a, b in zip(rotation[1], local))))
    return [[min(px for px, _ in points), min(py for _, py in points)],
            [max(px for px, _ in points), max(py for _, py in points)]]


def projected_bin_containment(bounds_xy, center_xy, bin_low_xy, bin_high_xy,
                              overhang_tolerance_m=0.0):
    """Classify a conservative object box against the nominal bin rectangle.

    A small box overhang can come from empty AABB corners. Tolerated placements
    still require the object's center inside the bin; wholly separated boxes fail.
    Returns the status and maximum overhang beyond any bin edge in metres.
    """
    overhang = max(0.0, *(bin_low_xy[axis] - bounds_xy[0][axis]
                          for axis in (0, 1)),
                   *(bounds_xy[1][axis] - bin_high_xy[axis]
                     for axis in (0, 1)))
    center_inside = all(bin_low_xy[axis] <= center_xy[axis] <= bin_high_xy[axis]
                        for axis in (0, 1))
    if center_inside and overhang <= overhang_tolerance_m:
        return "pass", overhang
    disjoint = any(bounds_xy[1][axis] < bin_low_xy[axis] or
                   bounds_xy[0][axis] > bin_high_xy[axis] for axis in (0, 1))
    return ("fail" if disjoint else "unknown"), overhang


def aabb_gap_xy(first, second):
    """Euclidean XY gap; negative values mean conservative overlap."""
    dx = max(first[0][0]-second[1][0], second[0][0]-first[1][0])
    dy = max(first[0][1]-second[1][1], second[0][1]-first[1][1])
    if dx <= 0 and dy <= 0:
        return max(dx, dy)
    return hypot(max(dx, 0), max(dy, 0))


def _quat_mul(a, b):
    return (a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
            a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
            a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
            a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0])


def _rotation(quaternion_wxyz):
    w, x, y, z = (float(v) for v in quaternion_wxyz)
    norm = sqrt(w*w + x*x + y*y + z*z)
    if norm < 1e-8:
        raise ValueError("zero quaternion")
    w, x, y, z = (v / norm for v in (w, x, y, z))
    return ((1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
            (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
            (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)))


def to_bin_frame(object_xyz, quaternion_wxyz, bin_xyz, bin_yaw_rad):
    """Object position/orientation in the bin frame: origin at the bin's bottom centre, axes along its sides."""
    from math import cos, sin
    c, s = cos(bin_yaw_rad), sin(bin_yaw_rad)
    dx, dy = object_xyz[0] - bin_xyz[0], object_xyz[1] - bin_xyz[1]
    local = [c*dx + s*dy, -s*dx + c*dy, object_xyz[2] - bin_xyz[2]]
    inverse_yaw = (cos(bin_yaw_rad / 2), 0.0, 0.0, -sin(bin_yaw_rad / 2))
    return local, list(_quat_mul(inverse_yaw, [float(v) for v in quaternion_wxyz]))


def _object_points(xyz, quaternion_wxyz, rings=None, local_bounds_m=None, samples=36):
    """Surface sample points (same frame as xyz) plus the axis centre and the footprint radius.

    `rings` = [[radius_m, z_m], ...] outer profile of a surface of revolution about local +Z; without it the
    eight corners of `local_bounds_m` are used."""
    from math import cos, pi, sin
    rot = _rotation(quaternion_wxyz)
    local = []
    if rings:
        for radius, z in rings:
            if radius <= 1e-6:
                local.append((0.0, 0.0, z))
                continue
            for k in range(samples):
                angle = 2 * pi * k / samples
                local.append((radius * cos(angle), radius * sin(angle), z))
        zs = [z for _, z in rings]
        centre_local = (0.0, 0.0, (min(zs) + max(zs)) / 2)
        radius_xy = max(radius for radius, _ in rings)
    else:
        lo, hi = local_bounds_m
        local = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        centre_local = tuple((lo[k] + hi[k]) / 2 for k in range(3))
        radius_xy = max(hypot(x, y) for x, y, _ in local)

    def world(p):
        return tuple(xyz[r] + sum(rot[r][k] * p[k] for k in range(3)) for r in range(3))
    return [world(p) for p in local], world(centre_local), radius_xy


def bin_opening_containment(objects, index, bin_xyz, bin_yaw_rad, opening, *,
                            penetration_tolerance_m=0.010, rim_band_m=0.005, rim_flag_m=0.005):
    """`inside_bin` from the bin's inner opening (contract rule `bin_opening`). Returns (status, flags, metrics).

    objects: every requested object in one scene, each {"xyz", "quat_wxyz", "rings" or "local_bounds_m"} in the
    scene frame; `index` selects the one being checked (the others decide whether it rests on a stack).
    opening (bin frame, origin at the bin's bottom centre): rim_z_m, floor_z_m, outer_half_xy_m [hx, hy] (outer
    rim rectangle) and inner_half_m {"+x"|"-x"|"+y"|"-y": [at_floor, at_rim]} (inner wall distance from the axis).

    pass    centre inside the opening, nothing embedded in a wall or the floor deeper than the tolerance, and the
            centre is below the rim or the object rests on another contained object. Flags: rim_resting (part of
            it more than rim_flag_m past the inner wall above the rim), stacked_above_rim, wall_contact (embedded,
            but within the tolerance: contact sinking under gripper force, not a different placement).
    fail    centre outside the outer rim rectangle (centre_outside_bin), or part of the object deeper than the
            tolerance inside a wall below the rim or inside the floor (wall_penetration: a contact fault).
    unknown centre above the wall itself (centre_over_wall), or above the rim with no object under it
            (above_rim: carried over the bin, or lying on top of the rim).
    """
    def inner(side, z):
        at_floor, at_rim = opening["inner_half_m"][side]
        span = opening["rim_z_m"] - opening["floor_z_m"]
        t = min(1.0, max(0.0, (z - opening["floor_z_m"]) / span)) if span > 0 else 1.0
        return at_floor + (at_rim - at_floor) * t

    def in_opening(p):
        z = opening["rim_z_m"]
        return (-inner("-x", z) <= p[0] <= inner("+x", z)) and (-inner("-y", z) <= p[1] <= inner("+y", z))

    states = []
    for obj in objects:
        xyz, quat = to_bin_frame(obj["xyz"], obj["quat_wxyz"], bin_xyz, bin_yaw_rad)
        states.append(_object_points(xyz, quat, obj.get("rings"), obj.get("local_bounds_m")))
    points, centre, radius = states[index]
    rim_z, floor_z = opening["rim_z_m"], opening["floor_z_m"]
    hx, hy = opening["outer_half_xy_m"]
    penetration, over_rim = 0.0, 0.0
    for x, y, z in points:
        excess = max(x - inner("+x", z), -x - inner("-x", z), y - inner("+y", z), -y - inner("-y", z))
        if z >= rim_z - rim_band_m:
            over_rim = max(over_rim, excess)
        elif excess > 0 or z < floor_z:
            inside_xy = excess <= 0
            penetration = max(penetration, excess if not inside_xy else 0.0,
                              (floor_z - z) if inside_xy and z < floor_z else 0.0)
    stacked = any(k != index and in_opening(c) and c[2] < centre[2]
                  and hypot(c[0] - centre[0], c[1] - centre[1]) < r + radius
                  for k, (_, c, r) in enumerate(states))
    metrics = {"centre_bin_frame_m": [round(float(v), 4) for v in centre],
               "wall_penetration_m": round(float(penetration), 4), "over_rim_m": round(float(over_rim), 4),
               "centre_in_opening": bool(in_opening(centre))}
    flags = []
    if not (abs(centre[0]) <= hx and abs(centre[1]) <= hy):
        return "fail", ["centre_outside_bin"], metrics
    if penetration > penetration_tolerance_m:
        return "fail", ["wall_penetration"], metrics
    if not metrics["centre_in_opening"]:
        return "unknown", ["centre_over_wall"], metrics
    if centre[2] > rim_z:
        if not stacked:
            return "unknown", ["above_rim"], metrics
        flags.append("stacked_above_rim")
    if over_rim > rim_flag_m:
        flags.append("rim_resting")
    if penetration > 0.002:
        flags.append("wall_contact")
    return "pass", flags, metrics
