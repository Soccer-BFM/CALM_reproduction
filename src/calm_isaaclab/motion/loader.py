"""Original CALM Poselib clips and tensor sampling on the policy device."""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from calm.poselib.poselib.core.rotation3d import quat_angle_axis, quat_inverse, quat_mul_norm
from calm.poselib.poselib.skeleton.skeleton3d import SkeletonMotion
from calm_isaaclab.embodiments.digital_human.mjcf import Link


@dataclass(frozen=True)
class ClipMetadata:
    path: Path
    weight: float
    fps: float
    num_frames: int

    @property
    def duration(self) -> float:
        return (self.num_frames - 1) / self.fps


@dataclass(frozen=True)
class MotionSample:
    root_pose: torch.Tensor
    root_velocity: torch.Tensor
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    key_body_position: torch.Tensor


def _entries(path: Path) -> list[tuple[Path, float]]:
    if path.suffix == ".npy":
        return [(path, 1.0)]
    if path.suffix not in (".yaml", ".yml"):
        raise ValueError(f"Expected a CALM .npy motion or YAML motion list, got {path}.")
    with path.open(encoding="utf-8") as file:
        entries = yaml.safe_load(file)["motions"]
    return [(path.parent / entry["file"], float(entry["weight"])) for entry in entries]


def _slerp(first: torch.Tensor, second: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
    # Retain CALM's shortest-arc sign choice and near-angle midpoint behavior.
    dot = (first * second).sum(dim=-1, keepdim=True)
    second = torch.where(dot < 0, -second, second)
    cosine = dot.abs().clamp(max=1.0)
    half_angle = cosine.acos()
    sine = (1.0 - cosine.square()).sqrt()
    safe_sine = sine.clamp(min=0.001)
    result = (((1.0 - blend) * half_angle).sin() * first + (blend * half_angle).sin() * second) / safe_sine
    result = torch.where(sine < 0.001, 0.5 * (first + second), result)
    return torch.where(cosine >= 1.0, first, result)


class MotionLibrary:
    """Reads trusted CALM Poselib files in manifest order and samples the original state convention."""

    def __init__(
        self,
        path: Path,
        links: tuple[Link, ...],
        key_bodies: tuple[str, ...],
        *,
        device: str = "cpu",
        equal_weights: bool = False,
    ):
        self.device = torch.device(device)
        self.body_names = tuple(link.name for link in links)
        self.key_body_indices = torch.tensor([self.body_names.index(name) for name in key_bodies], device=self.device)
        parent_indices = torch.tensor([-1 if link.parent is None else self.body_names.index(link.parent) for link in links])
        offsets = torch.tensor([link.offset for link in links])
        # Unroll the CALM groups: a spherical joint contributes XYZ, a hinge contributes Y.
        dof_indices = [3 * body + joint.axis.index(1.0) for body, link in enumerate(links) for joint in link.joints]
        dof_indices_cpu = torch.tensor(dof_indices)
        self._dof_indices = dof_indices_cpu.to(self.device)
        self._is_hinge = torch.tensor([len(link.joints) == 1 for link in links for _ in link.joints], device=self.device)

        entries = _entries(path.resolve())
        if not entries or any(not math.isfinite(weight) or weight < 0.0 for _, weight in entries):
            raise ValueError(f"Expected a non-empty motion list with finite, nonnegative weights in {path}.")
        self.weights = torch.tensor([1.0 if equal_weights else weight for _, weight in entries], device=self.device)
        if not self.weights.sum().item() > 0.0:
            raise ValueError(f"Motion weights sum to zero in {path}.")
        self.weights /= self.weights.sum()

        metadata, positions, rotations, local_rotations, root_velocities, dof_velocities = [], [], [], [], [], []
        for filename, weight in entries:
            motion = SkeletonMotion.from_file(str(filename))
            tree = motion.skeleton_tree
            if (
                tuple(tree.node_names) != self.body_names
                or not torch.equal(tree.parent_indices, parent_indices)
                or not torch.allclose(tree.local_translation[1:], offsets[1:].to(tree.local_translation.dtype), atol=1e-6)
            ):
                raise ValueError(f"Motion skeleton does not match the CALM articulation: {filename}")
            frames = motion.tensor.shape[0]
            fps = float(motion.fps)
            if not math.isfinite(fps) or fps <= 0.0 or frames == 0:
                raise ValueError(f"Invalid frame rate or frame count in {filename}.")
            metadata.append(ClipMetadata(filename, weight, fps, frames))
            positions.append(motion.global_translation)
            rotations.append(motion.global_rotation)
            local_rotations.append(motion.local_rotation)
            root_velocities.append(torch.cat((motion.global_root_velocity, motion.global_root_angular_velocity), dim=-1))

            # Match Poselib's quaternion delta on the source precision, then cache FP32.
            local = motion.local_rotation
            if frames > 1:
                relative = quat_mul_norm(quat_inverse(local[:-1]), local[1:])
                angle, axis = quat_angle_axis(relative)
                velocity = axis * angle[..., None] * fps
                velocity = torch.cat((velocity, velocity[-1:]), dim=0)
            else:
                velocity = torch.zeros_like(local[..., :3])
            dof_velocities.append(velocity.flatten(1).index_select(1, dof_indices_cpu))

        self.metadata = tuple(metadata)
        self.motion_files = tuple(str(clip.path) for clip in self.metadata)
        self.fps = torch.tensor([clip.fps for clip in metadata], device=self.device)
        self.dt = torch.tensor([1.0 / clip.fps for clip in metadata], device=self.device)
        self.lengths = torch.tensor([clip.duration for clip in metadata], device=self.device)
        self.num_frames = torch.tensor([clip.num_frames for clip in metadata], device=self.device)
        self._offsets = self.num_frames.cumsum(0) - self.num_frames
        self._positions = torch.cat(positions).to(device=self.device, dtype=torch.float32)
        self._rotations = torch.cat(rotations).to(device=self.device, dtype=torch.float32)
        self._local_rotations = torch.cat(local_rotations).to(device=self.device, dtype=torch.float32)
        self._root_velocities = torch.cat(root_velocities).to(device=self.device, dtype=torch.float32)
        self._dof_velocities = torch.cat(dof_velocities).to(device=self.device, dtype=torch.float32)

    def num_motions(self) -> int:
        return len(self.metadata)

    def sample_motions(self, count: int) -> torch.Tensor:
        return torch.multinomial(self.weights, count, replacement=True)

    def sample_time(self, ids: torch.Tensor, truncate_time: float = 0.0) -> torch.Tensor:
        if truncate_time < 0.0:
            raise ValueError("truncate_time must be nonnegative.")
        return torch.rand(ids.shape, device=self.device) * (self.lengths[ids] - truncate_time).clamp_min(0.0)

    def get_motion_length(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lengths[ids]

    def mean_planar_speed(self, motion_id: int) -> float:
        """Measure the average XY path speed of a recorded motion in m/s."""
        clip = self.metadata[motion_id]
        if clip.num_frames < 2:
            return 0.0
        start = int(self._offsets[motion_id])
        positions = self._positions[start:start + clip.num_frames, 0, :2]
        return float(positions.diff(dim=0).norm(dim=-1).sum() / clip.duration)

    def _frames(self, ids: torch.Tensor, times: torch.Tensor):
        last_frame = self.num_frames[ids] - 1
        length, dt = self.lengths[ids], self.dt[ids]
        phase = (times / length.clamp_min(torch.finfo(length.dtype).tiny)).clamp(0.0, 1.0)
        first = (phase * last_frame).long()
        second = torch.minimum(first + 1, last_frame)
        blend = (times - first * dt) / dt
        return first + self._offsets[ids], second + self._offsets[ids], blend

    def sample(self, ids: torch.Tensor, times: torch.Tensor) -> MotionSample:
        first, second, blend = self._frames(ids, times)
        weights = blend[..., None]
        root_pos = (1.0 - weights) * self._positions[first, 0] + weights * self._positions[second, 0]
        root_rot = _slerp(self._rotations[first, 0], self._rotations[second, 0], weights)
        local = _slerp(self._local_rotations[first], self._local_rotations[second], weights[..., None])
        w = local[..., 3].clamp(-1.0, 1.0)
        sine = (1.0 - w.square()).sqrt()
        angle = 2.0 * w.acos()
        angle = torch.atan2(angle.sin(), angle.cos())
        factor = torch.where(sine > 1e-5, angle / sine.clamp_min(1e-5), 0.0)
        dof = (local[..., :3] * factor[..., None]).flatten(-2).index_select(-1, self._dof_indices)
        dof = torch.where(self._is_hinge, torch.atan2(dof.sin(), dof.cos()), dof)
        key_first = self._positions[first[..., None], self.key_body_indices]
        key_second = self._positions[second[..., None], self.key_body_indices]
        keys = (1.0 - weights[..., None]) * key_first + weights[..., None] * key_second
        return MotionSample(
            root_pose=torch.cat((root_pos, root_rot), dim=-1),
            root_velocity=self._root_velocities[first],
            joint_position=dof,
            joint_velocity=self._dof_velocities[first],
            key_body_position=keys,
        )

    def sample_body_pose(self, ids: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """Interpolate recorded world body poses for comparison and visualization."""
        first, second, blend = self._frames(ids, times)
        weights = blend[..., None, None]
        positions = (1.0 - weights) * self._positions[first] + weights * self._positions[second]
        rotations = _slerp(self._rotations[first], self._rotations[second], weights)
        return torch.cat((positions, rotations), dim=-1)
