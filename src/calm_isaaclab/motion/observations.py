"""Original CALM AMP features and demonstration window sampling."""

import torch
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

from calm_isaaclab.embodiments.digital_human.state import inverse_heading, tangent_normal

from .loader import MotionLibrary, MotionSample


class MotionObservations:
    def __init__(self, motion_lib: MotionLibrary, links, step_dt, amp_steps, enc_steps, local_root, root_height):
        self.motion_lib = motion_lib
        self.dt = step_dt
        self.amp_steps = amp_steps
        self.enc_steps = enc_steps
        self.local_root = local_root
        self.root_height = root_height
        # Scatter CALM's 1/3-axis groups into XYZ slots, retaining the original group order.
        indices = []
        group = 0
        for link in links:
            if link.joints:
                indices.extend(3 * group + joint.axis.index(1.0) for joint in link.joints)
                group += 1
        self._joint_slots = torch.tensor(indices, device=motion_lib.device)
        self._num_groups = group
        self.feature_size = 13 + 6 * group + len(indices) + 3 * motion_lib.key_body_indices.numel()

    def features(self, sample: MotionSample) -> torch.Tensor:
        root_pos, root_quat = sample.root_pose[..., :3], sample.root_pose[..., 3:]
        heading = inverse_heading(root_quat)
        root_rotation = quat_mul(heading, root_quat) if self.local_root else root_quat
        height = root_pos[..., 2:3] if self.root_height else torch.zeros_like(root_pos[..., 2:3])
        root_linear = quat_apply(heading, sample.root_velocity[..., :3])
        root_angular = quat_apply(heading, sample.root_velocity[..., 3:])
        local_keys = quat_apply(heading[:, None], sample.key_body_position - root_pos[:, None])

        pose = sample.joint_position
        axes = pose.new_zeros((pose.shape[0], self._num_groups * 3))
        axes.index_copy_(1, self._joint_slots, pose)
        axes = axes.reshape(pose.shape[0], self._num_groups, 3)
        angle = axes.norm(dim=-1)
        rotation = quat_from_angle_axis(torch.where(angle > 1e-5, angle, 0.0), axes)
        joint_rotation = tangent_normal(rotation).flatten(1)
        return torch.cat((height, tangent_normal(root_rotation), root_linear, root_angular,
                          joint_rotation, sample.joint_velocity, local_keys.flatten(1)), dim=-1)

    def history(self, ids, times, steps, *, first_step=0, clamp_start=True):
        offsets = self.dt * torch.arange(first_step, first_step + steps, device=self.motion_lib.device)
        frames = times[:, None] - offsets[None]
        if clamp_start:
            frames = frames.clamp_min(0.0)
        sample = self.motion_lib.sample(ids[:, None].expand_as(frames).reshape(-1), frames.reshape(-1))
        return self.features(sample).reshape(ids.numel(), steps, self.feature_size)

    def _sample_encoder_times(self, ids):
        window = self.dt * (self.enc_steps - 1)
        duration = self.motion_lib.get_motion_length(ids)
        return self.motion_lib.sample_time(ids, truncate_time=window) + duration.clamp_max(window)

    def encoder_window(self, ids, start_times):
        """Build the encoder history ending one window after the reference start."""
        window = self.dt * (self.enc_steps - 1)
        end = torch.minimum(start_times + window, self.motion_lib.get_motion_length(ids))
        return self.history(ids, end, self.enc_steps).flatten(1)

    def fetch_amp_obs_demo(self, count):
        ids = self.motion_lib.sample_motions(count)
        window = self.dt * (self.amp_steps - 1)
        times = self.motion_lib.sample_time(ids, truncate_time=window) + window
        return self.history(ids, times, self.amp_steps).flatten(1)

    def fetch_amp_obs_demo_per_id(self, count, motion_id):
        ids = torch.full((count,), motion_id, dtype=torch.long, device=self.motion_lib.device)
        times = self._sample_encoder_times(ids)
        return ids, times, self.history(ids, times, self.enc_steps).flatten(1)

    def fetch_amp_obs_demo_enc_pair(self, count):
        ids = self.motion_lib.sample_motions(count)
        enc_times = self._sample_encoder_times(ids)
        duration = self.motion_lib.get_motion_length(ids)
        window = duration.clamp_max(self.dt * (self.enc_steps - 1)) - self.dt * self.amp_steps
        amp_times = enc_times - torch.rand_like(enc_times) * window
        return (ids, enc_times, self.history(ids, enc_times, self.enc_steps).flatten(1),
                amp_times, self.history(ids, amp_times, self.amp_steps).flatten(1))

    def fetch_amp_obs_demo_pair(self, count):
        ids = self.motion_lib.sample_motions(count)
        first = self._sample_encoder_times(ids)
        second = torch.minimum(first + 0.5 * torch.rand_like(first), self.motion_lib.get_motion_length(ids))
        return (ids, first, self.history(ids, first, self.enc_steps).flatten(1),
                second, self.history(ids, second, self.enc_steps).flatten(1))
