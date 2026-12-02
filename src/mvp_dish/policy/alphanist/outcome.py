"""GPU implementation of the existing final-outcome checks, for one dish.

No grasp/lift condition or task-progress reward is introduced. Contact support
is measured against the bin; stable history covers at least two seconds.
Optionally the active arm must also settle over that history and the gripper
fingers must not touch the plate. With release_hold, once the fingers let go of
the plate over the bin every active arm joint must stay within release_hold of
its pose at that moment; a joint that moves further ends the attempt.
"""
import torch


def quaternion_apply(q, v):
    xyz = q[..., 1:]
    t = 2*torch.linalg.cross(xyz, v)
    return v + q[..., :1]*t + torch.linalg.cross(xyz, t)


def quaternion_inverse_apply(q, v):
    return quaternion_apply(torch.cat((q[..., :1], -q[..., 1:]), -1), v)


class DishOutcome:
    def __init__(self, num_envs, dt, device, *, dwell_seconds=2., speed_limit=.10,
                 displacement_limit=.012, gripper_clearance=.10, support_force=.05,
                 containment_margin=.01, orientation_cosine=-.5, arm_speed_limit=None,
                 arm_joint_speed_limit=None, release_force=None, release_hold=None):
        self.dt, self.window = dt, round(dwell_seconds/dt)+1
        self.speed_limit, self.displacement_limit = speed_limit, displacement_limit
        self.gripper_clearance, self.support_force = gripper_clearance, support_force
        self.containment_margin, self.orientation_cosine = containment_margin, orientation_cosine
        if any(v is not None and not v > 0 for v in (arm_speed_limit, arm_joint_speed_limit, release_force, release_hold)):
            raise ValueError('arm speed limits, release_force and release_hold must be positive')
        if release_hold is not None and release_force is None:
            raise ValueError('release_hold needs release_force: finger contact defines the release')
        self.arm_speed_limit, self.arm_joint_speed_limit = arm_speed_limit, arm_joint_speed_limit
        self.release_force, self.release_hold = release_force, release_hold
        self.positions = torch.zeros(num_envs, self.window, 3, device=device)
        self.speeds = torch.zeros(num_envs, self.window, device=device)
        self.arm_positions = torch.zeros(num_envs, self.window, 6, device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.cursor = 0
        # Release hold: fingers have gripped the plate; they then let go over the bin; a joint left its release pose.
        self.gripped = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.let_go = torch.zeros_like(self.gripped)
        self.arm_moved = torch.zeros_like(self.gripped)
        self.release_pose = torch.zeros(num_envs, 6, device=device)

    def reset(self, ids):
        self.count[ids] = 0
        self.positions[ids] = 0
        self.speeds[ids] = 0
        self.arm_positions[ids] = 0
        self.gripped[ids] = self.let_go[ids] = self.arm_moved[ids] = False
        self.release_pose[ids] = 0

    def update(self, state, footprint_bounds, bin_position, bin_bounds, grippers, support,
               *, arm_joint_pos=None, grip_force=None):
        pos, quat = state[:, :3], state[:, 3:7]
        # Exact extrema of the asset's mesh, including its current rotation.
        # Rotating the catalog box would include empty corners of round dishes.
        low, high = footprint_bounds
        bin_low, bin_high = bin_position+bin_bounds[...,0,:], bin_position+bin_bounds[...,1,:]
        full = ((low[:,:2] >= bin_low[:,:2]+self.containment_margin) &
                (high[:,:2] <= bin_high[:,:2]-self.containment_margin)).all(-1)
        inside = full & (pos[:,2] > bin_position[:,2]+.002) & (pos[:,2] < bin_position[:,2]+.4)
        clear = (torch.linalg.vector_norm(grippers-pos[:,None], dim=-1) > self.gripper_clearance).all(-1)
        upright = 1-2*(quat[:,1].square()+quat[:,2].square()) >= self.orientation_cosine
        supported = support > self.support_force
        if self.release_force is not None:
            if grip_force is None:
                raise ValueError('release_force needs grip_force, the finger-plate contact force')
            clear = clear & (grip_force < self.release_force)
        speed = torch.linalg.vector_norm(state[:,7:10], dim=-1)
        self.positions[:,self.cursor] = pos
        self.speeds[:,self.cursor] = speed
        settle = self.arm_speed_limit is not None or self.arm_joint_speed_limit is not None
        if (settle or self.release_hold is not None) and arm_joint_pos is None:
            raise ValueError('arm speed limits and release_hold need arm_joint_pos, the active arm joint positions')
        if settle:
            self.arm_positions[:,self.cursor] = arm_joint_pos
        self.count.add_(1).clamp_max_(self.window)
        self.cursor = (self.cursor+1) % self.window
        full = self.count == self.window
        stable = full & (self.speeds.amax(-1) < self.speed_limit) & (
            torch.linalg.vector_norm(self.positions-pos[:,None], dim=-1).amax(-1) < self.displacement_limit)
        settled = torch.ones_like(full)
        if settle:
            # Net joint motion over the dwell: zero-mean exploration noise
            # cancels, a steady raise or swing does not.
            velocity = (arm_joint_pos-self.arm_positions[:,self.cursor])/((self.window-1)*self.dt)
            settled = full
            if self.arm_speed_limit is not None:
                settled = settled & (torch.linalg.vector_norm(velocity, dim=-1) < self.arm_speed_limit)
            if self.arm_joint_speed_limit is not None:
                settled = settled & (velocity.abs().amax(-1) < self.arm_joint_speed_limit)
        if self.release_hold is not None:
            touching = grip_force >= self.release_force
            self.gripped |= touching
            # Contact reads zero before the first grip, so only a grip followed by no contact is a release.
            release = self.gripped & ~touching & inside & ~self.let_go
            self.release_pose[release] = arm_joint_pos[release]
            self.let_go |= release
            self.arm_moved |= self.let_go & ((arm_joint_pos-self.release_pose).abs() > self.release_hold).any(-1)
            settled = settled & self.let_go & ~self.arm_moved
        checks = dict(inside=inside, released=clear, supported=supported, stable=stable,
                      orientation=upright, settled=settled)
        return inside & clear & supported & stable & upright & settled, checks
