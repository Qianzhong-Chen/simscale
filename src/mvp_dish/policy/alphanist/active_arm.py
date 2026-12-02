"""A per-environment view of the selected YAM arm; actions remain seven dimensional."""
from __future__ import annotations
import torch


class _Data:
    def __init__(self,view):
        self.view = view

    def __getattr__(self,name):
        left,right = (getattr(arm.data,name) for arm in self.view.arms)
        mask = self.view.indices.bool().reshape((-1,)+(1,)*(left.ndim-1))
        return torch.where(mask,right,left)


class _Physics:
    def __init__(self,view):
        self.view = view

    def get_jacobians(self):
        left,right = (arm.root_physx_view.get_jacobians() for arm in self.view.arms)
        mask = self.view.indices.bool().reshape((-1,)+(1,)*(left.ndim-1))
        return torch.where(mask,right,left)


class ActiveArm:
    def __init__(self,left,right,indices):
        if left.joint_names!=right.joint_names or left.body_names!=right.body_names:
            raise ValueError('shared policy requires matching arm joint/body ordering')
        self.arms,self.indices = (left,right),indices
        self.joint_names,self.body_names = left.joint_names,left.body_names
        self.is_fixed_base = left.is_fixed_base
        self.data,self.root_physx_view = _Data(self),_Physics(self)

    def _write(self,method,*values,env_ids=None):
        ids = torch.arange(len(self.indices),device=self.indices.device) if env_ids is None else env_ids
        for side,arm in enumerate(self.arms):
            mask = self.indices[ids]==side
            selected = ids[mask]
            if len(selected):
                getattr(arm,method)(*[value[mask] for value in values],env_ids=selected)

    def write_joint_state_to_sim(self,q,qd,env_ids=None):
        self._write('write_joint_state_to_sim',q,qd,env_ids=env_ids)

    def set_joint_position_target(self,target,env_ids=None):
        self._write('set_joint_position_target',target,env_ids=env_ids)

    def reset(self,env_ids=None):
        ids = torch.arange(len(self.indices),device=self.indices.device) if env_ids is None else env_ids
        for side,arm in enumerate(self.arms):
            selected = ids[self.indices[ids]==side]
            if len(selected):
                arm.reset(selected)
