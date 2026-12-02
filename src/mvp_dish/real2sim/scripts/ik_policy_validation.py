"""Pure geometry and outcome checks for physical YAM IK demonstrations."""

from math import dist, hypot, sqrt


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
    return [[min(px for px, _ in points), min(py for _, py in points)],
            [max(px for px, _ in points), max(py for _, py in points)]]


def aabb_gap_xy(first, second):
    """Euclidean XY gap; a negative result means conservative overlap."""
    dx = max(first[0][0]-second[1][0], second[0][0]-first[1][0])
    dy = max(first[0][1]-second[1][1], second[0][1]-first[1][1])
    if dx <= 0 and dy <= 0:
        return max(dx, dy)
    return hypot(max(dx, 0), max(dy, 0))


def projected_bounds_containment(object_xyz, quaternion_wxyz, local_bounds_m,
                                 bin_xy, dimensions, margin=0.0):
    """Conservative containment check using the shared rotated-bounds helper.

    ``pass`` proves the full bound fits; a crossing bound is ``unknown`` because
    the exact mesh may not occupy its corner. ``fail`` needs full separation.
    """
    box = rotated_bounds_xy(object_xyz, quaternion_wxyz, local_bounds_m)
    limits = ((bin_xy[0] - dimensions[0]/2 + margin,
               bin_xy[0] + dimensions[0]/2 - margin),
              (bin_xy[1] - dimensions[1]/2 + margin,
               bin_xy[1] + dimensions[1]/2 - margin))
    if all(limits[axis][0] <= box[0][axis] and box[1][axis] <= limits[axis][1]
           for axis in (0, 1)):
        return "pass"
    if (box[1][0] < limits[0][0] or box[0][0] > limits[0][1] or
        box[1][1] < limits[1][0] or box[0][1] > limits[1][1]):
        return "fail"
    return "unknown"


def bin_clearance(object_xy, radius, bin_xy, dimensions):
    """Horizontal gap between a circular object footprint and the bin's outer box."""
    dx = max(abs(object_xy[0] - bin_xy[0]) - dimensions[0] / 2, 0.0)
    dy = max(abs(object_xy[1] - bin_xy[1]) - dimensions[1] / 2, 0.0)
    return hypot(dx, dy) - radius


def inside_bin(object_xyz, radius, bin_xy, dimensions, table_z, margin=.01):
    """Require the full object footprint inside the bin with a safety margin."""
    x, y, z = object_xyz
    inner_x = dimensions[0] / 2 - radius - margin
    inner_y = dimensions[1] / 2 - radius - margin
    # The source task accepts dishes stacked above a shallow tray's rim. A
    # vertical rim-height cap would incorrectly reject physically supported
    # stacks. The dynamic-runner's release/separation/settle checks decide
    # whether the object has actually been released and come to rest.
    return bool(inner_x > 0 and inner_y > 0 and
                abs(x - bin_xy[0]) < inner_x and abs(y - bin_xy[1]) < inner_y and
                table_z + .003 < z < table_z + .35)


def rim_bracket(object_xyz, pad_centers, radius):
    """One pad center projects inside the vessel opening, the other outside its rim."""
    radial = [hypot(pad[0]-object_xyz[0], pad[1]-object_xyz[1])
              for pad in pad_centers]
    return min(radial) < .9*radius and max(radial) > .95*radius


def release_geometry(object_xyz, pad_centers, radius, bin_xy, dimensions, table_z):
    """Conservative proxy for a held object positioned to clear the bin opening."""
    x, y, z = object_xyz
    clearance = min(dimensions[0]/2-radius-abs(x-bin_xy[0]),
                    dimensions[1]/2-radius-abs(y-bin_xy[1]))
    nearest_pad = min(dist(object_xyz, pad) for pad in pad_centers)
    above_rim = z >= table_z+dimensions[2]-.005
    near_gripper = nearest_pad <= radius+.07
    return {"pre_release_footprint_clearance_m": clearance,
            "pre_release_nearest_pad_distance_m": nearest_pad,
            "pre_release_above_rim": above_rim,
            "pre_release_near_gripper": near_gripper,
            "release_geometry_ready": clearance > .005 and z > table_z+.01 and near_gripper}


def gripper_separated(object_xyz, pad_centers, radius):
    """Detect a likely object still caught by a nominally opened gripper."""
    return min(dist(object_xyz, pad) for pad in pad_centers) > radius+.07


def success_checks(initial, after_descend, after_close, after_lift, final,
                   finger_joints_lift, final_speed, radius, bin_xy, dimensions, table_z,
                   rim_bracket_at_close=None, held_through_alignment=True,
                   release_geometry_ready=True, gripper_clear_after_release=True):
    """Check contact-driven placement; approach motion is a review diagnostic.

    An approach can nudge a vessel before closure and still finish a valid
    contact grasp. The later grip, carry, release, separation, and settling
    evidence decides task success; report the early motion separately.
    """
    preclose_stable = bool(hypot(after_descend[0]-initial[0],
                                 after_descend[1]-initial[1]) < .025 and
                           abs(after_descend[2]-initial[2]) < .01)
    blocked_closure = all(q < -.005 for q in finger_joints_lift)
    lifted = bool(after_lift[2] - after_close[2] > .06)
    contained = inside_bin(final, radius, bin_xy, dimensions, table_z)
    settled = final_speed < .1
    rim_ok = rim_bracket_at_close is None or rim_bracket_at_close
    return {"preclose_object_stable": preclose_stable,
            "finger_closure_blocked_during_lift": blocked_closure,
            "rim_bracket_at_close": rim_bracket_at_close,
            "lifted_by_contact": lifted,
            "held_through_alignment": bool(held_through_alignment),
            "release_geometry_ready": bool(release_geometry_ready),
            "gripper_clear_after_release": bool(gripper_clear_after_release),
            "inside_bin": contained,
            "settled_speed_m_s": final_speed,
            "settled_inside_bin": contained and settled,
            "success": all((blocked_closure, lifted, contained, settled,
                            rim_ok, held_through_alignment, release_geometry_ready,
                            gripper_clear_after_release))}


def grasp_checks(initial, after_descend, after_close, after_lift, after_hold,
                 finger_joints_lift, radius, pad_centers_close):
    """Check a held inner/outer rim grasp without claiming a placement."""
    preclose_stable = bool(hypot(after_descend[0]-initial[0],
                                 after_descend[1]-initial[1]) < .025 and
                           abs(after_descend[2]-initial[2]) < .01)
    blocked_closure = all(q < -.005 for q in finger_joints_lift)
    bracket = bool(rim_bracket(after_close, pad_centers_close, radius))
    lifted = bool(after_lift[2]-after_close[2] > .06)
    held = bool(after_hold[2]-initial[2] > .06)
    return {"preclose_object_stable":preclose_stable,
            "finger_closure_blocked_during_lift":blocked_closure,
            "rim_bracket_at_close":bracket,
            "lifted_by_contact":lifted,
            "held_after_lift":held,
            "success":all((preclose_stable,blocked_closure,bracket,lifted,held))}
