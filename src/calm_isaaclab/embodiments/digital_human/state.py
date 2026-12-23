"""CALM's joint and body order at the Isaac Lab articulation boundary."""

import math
from dataclasses import dataclass

import torch
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

from .mjcf import Link


@dataclass(frozen=True)
class HumanoidState:
    """Poses are environment-local, in meters and xyzw; velocities are world-aligned at the COM."""

    root_pose: torch.Tensor
    root_velocity: torch.Tensor
    body_pose: torch.Tensor
    body_velocity: torch.Tensor
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor


class HumanoidStateAdapter:
    def __init__(self, articulation, links: tuple[Link, ...], origins: torch.Tensor):
        self.articulation = articulation
        self.origins = origins
        self.body_names = tuple(link.name for link in links)
        self.dof_names = tuple(joint.name for link in links for joint in link.joints)
        backend_names = tuple(name for link in links for name in link.backend_dof_names)
        if set(self.body_names) != set(articulation.body_names) or set(backend_names) != set(articulation.joint_names):
            raise ValueError(
                f"The loaded articulation differs from CALM's topology: {articulation.body_names}, "
                f"{articulation.joint_names}"
            )
        self.body_indices = torch.tensor([articulation.body_names.index(name) for name in self.body_names], device=origins.device)
        self.dof_indices = torch.tensor([articulation.joint_names.index(name) for name in backend_names], device=origins.device)
        self.backend_indices = self.dof_indices.argsort()

    def read(self) -> HumanoidState:
        data = self.articulation.data
        root_pose = data.root_link_pose_w.torch.clone()
        root_pose[:, :3] -= self.origins
        body_pose = data.body_link_pose_w.torch.index_select(1, self.body_indices)
        body_pose[..., :3] -= self.origins[:, None, :]
        return HumanoidState(
            root_pose=root_pose,
            root_velocity=data.root_com_vel_w.torch.clone(),
            body_pose=body_pose,
            body_velocity=data.body_com_vel_w.torch.index_select(1, self.body_indices),
            joint_position=data.joint_pos.torch.index_select(1, self.dof_indices),
            joint_velocity=data.joint_vel.torch.index_select(1, self.dof_indices),
        )

    def write(self, env_ids, root_pose, root_velocity, joint_position, joint_velocity):
        root_pose_w = root_pose.clone()
        root_pose_w[:, :3] += self.origins[env_ids]
        asset = self.articulation
        asset.write_root_link_pose_to_sim_index(root_pose=root_pose_w, env_ids=env_ids, skip_forward=True)
        asset.write_root_com_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids, skip_forward=True)
        asset.write_joint_state_to_sim_index(
            position=joint_position.index_select(1, self.backend_indices),
            velocity=joint_velocity.index_select(1, self.backend_indices),
            env_ids=env_ids,
        )


def pd_action_parameters(links: tuple[Link, ...], device: str):
    """Turn the source limits into CALM's joint-group-specific PD offset and scale."""
    offsets, scales = [], []
    for link in links:
        if len(link.joints) == 3:
            group_limit = max(abs(bound) for joint in link.joints for bound in joint.limits_deg)
            offsets.extend((0.0,) * 3)
            scales.extend((min(math.radians(group_limit) * 1.2, math.pi),) * 3)
        elif link.joints:
            low, high = map(math.radians, link.joints[0].limits_deg)
            offsets.append(0.5 * (high + low))
            scales.append(0.7 * (high - low))
    return torch.tensor(offsets, device=device), torch.tensor(scales, device=device)


def inverse_heading(root_quat):
    root_forward = quat_apply(root_quat, root_quat.new_tensor((1.0, 0.0, 0.0)))
    yaw = torch.atan2(root_forward[:, 1], root_forward[:, 0])
    return quat_from_angle_axis(-yaw, root_quat.new_tensor((0.0, 0.0, 1.0)))


def heading_forward(quaternion):
    inverse_forward = quat_apply(inverse_heading(quaternion), quaternion.new_tensor([1.0, 0.0, 0.0]))[:, :2]
    return inverse_forward * quaternion.new_tensor([1.0, -1.0])


def heading_observations(quaternion, move_direction, speed, facing_direction):
    heading = inverse_heading(quaternion)
    local_move = quat_apply(heading, torch.nn.functional.pad(move_direction, (0, 1)))
    local_facing = quat_apply(heading, torch.nn.functional.pad(facing_direction, (0, 1)))
    return torch.cat((local_move[:, :2], speed[:, None], local_facing[:, :2]), dim=-1)


def reach_observations(quaternion, target):
    return quat_apply(inverse_heading(quaternion), target)


def location_observations(quaternion, root_position, target):
    displacement = torch.nn.functional.pad(target - root_position[:, :2], (0, 1))
    return quat_apply(inverse_heading(quaternion), displacement)[:, :2]


def tangent_normal(quat):
    return torch.cat(
        (quat_apply(quat, quat.new_tensor((1.0, 0.0, 0.0))), quat_apply(quat, quat.new_tensor((0.0, 0.0, 1.0)))),
        dim=-1,
    )


def policy_observation(body_pose, body_velocity, local_root: bool, root_height: bool):
    """CALM's maximal-body observation in the original feature order."""
    positions = body_pose[..., :3]
    orientation = body_pose[..., 3:]
    root_quat = orientation[:, 0]
    heading_inv = inverse_heading(root_quat).unsqueeze(1)

    local_pos = quat_apply(heading_inv, positions[:, 1:] - positions[:, :1])
    local_rot = quat_mul(heading_inv.expand_as(orientation), orientation)
    if not local_root:
        local_rot[:, 0] = root_quat
    rotation_obs = tangent_normal(local_rot)
    height = positions[:, 0, 2:3]
    if not root_height:
        height = torch.zeros_like(height)
    linear_velocity = quat_apply(heading_inv, body_velocity[..., :3])
    angular_velocity = quat_apply(heading_inv, body_velocity[..., 3:])
    return torch.cat(
        (height, local_pos.flatten(1), rotation_obs.flatten(1), linear_velocity.flatten(1), angular_velocity.flatten(1)),
        dim=-1,
    )
