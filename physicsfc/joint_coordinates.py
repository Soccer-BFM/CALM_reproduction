"""Convert between intrinsic XYZ hinges and CALM's rotation-vector coordinates."""

import torch

from utils.rotations import quat_from_euler_xyz
from utils.torch_utils import exp_map_to_quat, quat_to_exp_map


def hinge_to_rotation(angles):
    x, y, z = angles.unbind(-1)
    # CALM's XYZ helper composes Rz Ry Rx. Reversing/negating and then
    # conjugating gives the Rx Ry Rz rotation of a serial MJCF joint.
    inverse = quat_from_euler_xyz(-x, -y, -z)
    return quat_to_exp_map(torch.cat((-inverse[..., :3], inverse[..., 3:]), dim=-1))


def rotation_to_hinge(vectors):
    x, y, z, w = exp_map_to_quat(vectors).unbind(-1)
    sin_y = (2 * (w * y + x * z)).clamp(-1, 1)
    angle_x = torch.atan2(2 * (w * x - y * z), 1 - 2 * (x.square() + y.square()))
    angle_z = torch.atan2(2 * (w * z - x * y), 1 - 2 * (y.square() + z.square()))
    singular = sin_y.abs() >= 1.0 - 1e-7
    angle_x = torch.where(singular, 2 * torch.atan2(x, w), angle_x)
    angle_z = torch.where(singular, 0.0, angle_z)
    return torch.stack((angle_x, sin_y.asin(), angle_z), dim=-1)


def hinge_to_local_velocity(angles, velocities):
    _, y, z = angles.unbind(-1)
    dx, dy, dz = velocities.unbind(-1)
    return torch.stack((
        y.cos() * z.cos() * dx + z.sin() * dy,
        -y.cos() * z.sin() * dx + z.cos() * dy,
        y.sin() * dx + dz,
    ), dim=-1)


def local_to_hinge_velocity(angles, velocities):
    _, y, z = angles.unbind(-1)
    wx, wy, wz = velocities.unbind(-1)
    dx = (z.cos() * wx - z.sin() * wy) / y.cos().clamp_min(1e-3)
    dy = z.sin() * wx + z.cos() * wy
    return torch.stack((dx, dy, wz - y.sin() * dx), dim=-1)


def local_to_hinge_effort(angles, efforts):
    _, y, z = angles.unbind(-1)
    tx, ty, tz = efforts.unbind(-1)
    return torch.stack((
        y.cos() * (z.cos() * tx - z.sin() * ty) + y.sin() * tz,
        z.sin() * tx + z.cos() * ty,
        tz,
    ), dim=-1)
