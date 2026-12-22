"""Isaac Gym-compatible tensor operations using XYZW quaternions."""

from typing import Tuple

import torch
from torch import Tensor


def to_torch(value, dtype=torch.float32, device="cuda:0", requires_grad=False):
    return torch.as_tensor(value, dtype=dtype, device=device).clone().detach().requires_grad_(requires_grad)


@torch.jit.script
def normalize(x: Tensor, eps: float = 1e-9) -> Tensor:
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)


@torch.jit.script
def quat_conjugate(q: Tensor) -> Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


@torch.jit.script
def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    x, w = a[..., :3], a[..., 3:]
    y, v = b[..., :3], b[..., 3:]
    return torch.cat((w * y + v * x + torch.cross(x, y, dim=-1), w * v - (x * y).sum(-1, keepdim=True)), -1)


@torch.jit.script
def quat_rotate(q: Tensor, v: Tensor) -> Tensor:
    axis = q[..., :3]
    cross = 2.0 * torch.cross(axis, v, dim=-1)
    return v + q[..., 3:] * cross + torch.cross(axis, cross, dim=-1)


quat_apply = quat_rotate


@torch.jit.script
def quat_rotate_inverse(q: Tensor, v: Tensor) -> Tensor:
    return quat_rotate(quat_conjugate(q), v)


@torch.jit.script
def quat_from_angle_axis(angle: Tensor, axis: Tensor) -> Tensor:
    half = angle.unsqueeze(-1) * 0.5
    return normalize(torch.cat((normalize(axis) * half.sin(), half.cos()), dim=-1))


@torch.jit.script
def quat_from_euler_xyz(roll: Tensor, pitch: Tensor, yaw: Tensor) -> Tensor:
    cr, sr = (roll * 0.5).cos(), (roll * 0.5).sin()
    cp, sp = (pitch * 0.5).cos(), (pitch * 0.5).sin()
    cy, sy = (yaw * 0.5).cos(), (yaw * 0.5).sin()
    return torch.stack((
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ), dim=-1)


@torch.jit.script
def get_euler_xyz(q: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    x, y, z, w = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square()))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1.0, 1.0))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    return roll, pitch, yaw


@torch.jit.script
def torch_rand_float(lower: float, upper: float, shape: Tuple[int, int], device: str) -> Tensor:
    return (upper - lower) * torch.rand(shape, device=device) + lower


@torch.jit.script
def normalize_angle(x: Tensor) -> Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def get_axis_params(value, axis, default=0.0):
    result = [default] * 3
    result[axis] = value
    return result
