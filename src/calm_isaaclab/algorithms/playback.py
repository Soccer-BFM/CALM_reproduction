"""Checkpoint, motion and high-level scheduling shared by the playback backends."""

import math
from pathlib import Path

import numpy as np
import torch
import yaml
from isaaclab.utils.math import quat_apply

from calm_isaaclab.embodiments.digital_human.state import (
    heading_observations, inverse_heading, location_observations, pd_action_parameters, reach_observations,
)
from calm_isaaclab.motion.loader import MotionLibrary
from calm_isaaclab.motion.observations import MotionObservations

from .models import Policy, read_params


SCENE_TASK_SIZES = {"block": 18, "strike": 15}


class Playback:
    def __init__(
        self, profile, links, *, device, control_dt, hierarchical=False, checkpoint=None, motion=None, onnx_bundle=None,
    ):
        data = yaml.safe_load(profile.read_text(encoding="utf-8"))
        self.device = torch.device(device)
        self.hierarchical = hierarchical
        self.direct_control = not hierarchical
        self.env_config = yaml.safe_load((profile.parent / data["humanoid"]).read_text(encoding="utf-8"))["env"]
        self.motion_id = int(data["motion_id"])
        self.motion_time = float(data["motion_time"])
        motion_path = motion if motion is not None else profile.parent / data["motion"]
        self.library = MotionLibrary(motion_path, links, tuple(self.env_config["keyBodies"]), device=device)
        if not 0 <= self.motion_id < self.library.num_motions():
            raise ValueError(f"Motion ID {self.motion_id} is outside {profile}.")
        if not 0 <= self.motion_time <= self.library.metadata[self.motion_id].duration:
            raise ValueError(f"Motion time {self.motion_time} is outside the selected clip.")
        self.features = MotionObservations(
            self.library, links, control_dt, self.env_config["numAMPObsSteps"], self.env_config["numAMPEncObsSteps"],
            self.env_config["localRootObs"], self.env_config.get("rootHeightObs", True),
        )
        self.onnx = None
        if onnx_bundle is None:
            self.llc = Policy(checkpoint or profile.parent / data["llc_checkpoint"],
                              read_params(profile.parent / data["llc_config"]), device=device)
            self.llc_observation_size = self.llc.obs_norm.running_mean.numel()
            self.latent_size = self.llc.latent_size
        else:
            from calm_isaaclab.deployment.onnx_policy import OnnxCalmPolicy
            if self.device.type != "cpu" or checkpoint is not None:
                raise ValueError("ONNX playback runs on CPU and takes its weights from the bundle.")
            self.onnx = OnnxCalmPolicy(onnx_bundle, hierarchical=hierarchical)
            self.llc_observation_size = self.onnx.observation_size
            self.latent_size = self.onnx.latent_size
            joints = [joint.name for link in links for joint in link.joints]
            offset, scale = pd_action_parameters(links, "cpu")
            metadata = self.onnx.metadata
            if (metadata["joint_order"] != joints or self.onnx.action_size != len(joints)
                    or metadata["pd_offset_rad"] != offset.tolist() or metadata["pd_scale_rad"] != scale.tolist()):
                raise ValueError(f"ONNX joint order and PD parameters do not match {profile}.")
            if self.onnx.history_size != self.features.feature_size * self.features.enc_steps:
                raise ValueError(f"ONNX encoder history does not match {profile}.")
        self.transition = data.get("latent_transition")
        if self.transition is not None:
            if hierarchical:
                raise ValueError("A fixed latent transition requires low-level playback.")
            self.transition_motion_id = int(self.transition["motion_id"])
            self.transition_motion_time = float(self.transition.get("motion_time", 0.0))
            self.transition_step = int(self.transition["step"])
            self.interpolation_steps = int(self.transition.get("interpolation_steps", 0))
            if not 0 <= self.transition_motion_id < self.library.num_motions():
                raise ValueError(f"Transition motion ID is outside {profile}.")
            if not 0 <= self.transition_motion_time <= self.library.metadata[self.transition_motion_id].duration:
                raise ValueError(f"Transition motion time is outside the selected clip in {profile}.")
            if min(self.transition_step, self.interpolation_steps) < 0:
                raise ValueError(f"Transition step and length must be nonnegative in {profile}.")
        self.hlc = None
        self.scene_observation = False
        if hierarchical:
            self.hlc_task = data.get("task", "heading-conditioned")
            if self.onnx is None:
                params = read_params(profile.parent / data["hlc_config"])
                self.hlc = Policy(profile.parent / data["hlc_checkpoint"], params, device=device, level="hlc")
                self.llc_steps = int(params["config"]["llc_steps"])
                high_observation_size = self.hlc.obs_norm.running_mean.numel()
                if self.hlc.latent_size != self.latent_size:
                    raise ValueError(f"HLC and LLC latent dimensions differ in {profile}.")
            else:
                if self.onnx.metadata["hlc_task"] != self.hlc_task:
                    raise ValueError(f"ONNX HLC task does not match {profile}.")
                self.llc_steps = int(self.onnx.metadata["llc_steps_per_hlc_step"])
                high_observation_size = self.onnx.high_observation_size
            if self.hlc_task in ("heading", "heading-conditioned"):
                direction = math.radians(data["heading_deg"])
                self.heading = (math.cos(direction), math.sin(direction))
            if self.hlc_task == "heading":
                facing = math.radians(data["facing_deg"])
                self.facing = (math.cos(facing), math.sin(facing))
                self.speed = float(data["speed"])
                task_size = 5
            elif self.hlc_task == "heading-conditioned":
                self.style = int(data["style"])
                if not 0 <= self.style <= 2:
                    raise ValueError(f"Invalid style index in {profile}.")
                task_size = 3
            elif self.hlc_task in ("reach", "location"):
                task_size = 3 if self.hlc_task == "reach" else 2
                self.target_position = tuple(map(float, data["target_position"]))
                if len(self.target_position) != task_size or not all(map(math.isfinite, self.target_position)):
                    raise ValueError(f"Expected {task_size} finite target coordinates in {profile}.")
            elif self.hlc_task in SCENE_TASK_SIZES:
                task_size = SCENE_TASK_SIZES[self.hlc_task]
                self.scene_observation = True
            else:
                raise ValueError(f"Unknown hierarchical playback task {self.hlc_task!r} in {profile}.")
            expected_obs = self.llc_observation_size + task_size
            if high_observation_size != expected_obs:
                raise ValueError(f"HLC observation dimension does not match the task in {profile}.")
            if self.llc_steps < 1:
                raise ValueError(f"Invalid LLC step count in {profile}.")
        self.latent = None
        self.remaining_steps = None
        self.hlc_updated = None
        self.skill_blend = None
        self.capture_latent = False
        self.latent_before_normalization = None

    @torch.inference_mode()
    def swap_weights(self, *, llc=None, hlc=None, direct_control=None):
        """Stage compatible Torch weights and commit them at a playback step boundary."""
        if self.onnx is not None or self.latent is None:
            raise ValueError("Weight switching requires initialized Torch playback.")
        if direct_control is None:
            direct_control = self.direct_control
        if hlc is not None and not self.hierarchical:
            raise ValueError("This scene has no HLC task.")
        if not direct_control and not self.hierarchical:
            raise ValueError("This scene only supports direct LLC control.")
        candidate_llc = self.llc
        candidate_hlc = self.hlc
        cadence = getattr(self, "llc_steps", None)
        if llc is not None:
            checkpoint, config = llc
            candidate_llc = Policy(checkpoint, read_params(config), device=self.device)
            if (candidate_llc.obs_norm.running_mean.numel() != self.llc_observation_size
                    or candidate_llc.latent_size != self.latent_size
                    or candidate_llc.action_size != self.llc.action_size
                    or candidate_llc.amp_norm.running_mean.shape != self.llc.amp_norm.running_mean.shape):
                raise ValueError("LLC observation, action, latent or encoder dimensions are incompatible.")
        if hlc is not None:
            checkpoint, config = hlc
            params = read_params(config)
            candidate_hlc = Policy(checkpoint, params, device=self.device, level="hlc")
            cadence = int(params["config"]["llc_steps"])
            if (candidate_hlc.obs_norm.running_mean.shape != self.hlc.obs_norm.running_mean.shape
                    or candidate_hlc.latent_size != self.latent_size or cadence < 1):
                raise ValueError("HLC observation, latent or timing configuration is incompatible with this task.")

        selected_latent = self.latent
        if direct_control and (llc is not None or not self.direct_control):
            ids = torch.tensor([self.motion_id], device=self.device)
            times = torch.tensor([self.motion_time], device=self.device)
            selected_latent = candidate_llc.encode(self.features.encoder_window(ids, times))
            if not selected_latent.isfinite().all():
                raise ValueError("The selected LLC produced a nonfinite motion latent.")
            selected_latent = selected_latent.expand_as(self.latent).clone()
        if llc is not None:
            observation = selected_latent.new_zeros((1, self.llc_observation_size))
            if not candidate_llc.action(observation, selected_latent[:1]).isfinite().all():
                raise ValueError("The selected LLC produced nonfinite actions.")
        if hlc is not None:
            observation = self.latent.new_zeros((1, candidate_hlc.obs_norm.running_mean.numel()))
            if not candidate_hlc.action(observation).isfinite().all():
                raise ValueError("The selected HLC produced a nonfinite latent.")

        mode_changed = direct_control != self.direct_control
        self.llc, self.hlc = candidate_llc, candidate_hlc
        self.direct_control = direct_control
        self.latent = selected_latent
        if self.hierarchical:
            self.llc_steps = cadence
        if not direct_control and (mode_changed or llc is not None or hlc is not None):
            self.remaining_steps = torch.zeros(self.latent.shape[0], dtype=torch.long, device=self.device)
        if mode_changed or llc is not None:
            self.transition = None
            self.skill_blend = None
        self.latent_before_normalization = None

    @torch.inference_mode()
    def motion_state(self, count):
        ids = torch.full((count,), self.motion_id, device=self.device, dtype=torch.long)
        times = torch.full((count,), self.motion_time, device=self.device)
        return self.library.sample(ids, times)

    @torch.inference_mode()
    def encode_motion(self, ids, start_times):
        history = self.features.encoder_window(ids, start_times)
        if self.onnx is not None:
            return torch.from_numpy(self.onnx.encode(history.numpy()))
        return self.llc.encode(history)

    @torch.inference_mode()
    def reset(self, count):
        device = self.device
        self.skill_blend = None
        self.latent_before_normalization = None
        if self.direct_control:
            ids = torch.tensor([self.motion_id], device=device)
            self.latent = self.encode_motion(ids, torch.tensor([self.motion_time], device=device)).expand(count, -1).clone()
            if self.transition is not None:
                self.initial_latent = self.latent[:1].clone()
                target_ids = torch.tensor([self.transition_motion_id], device=device)
                target_times = torch.tensor([self.transition_motion_time], device=device)
                self.target_latent = self.encode_motion(target_ids, target_times)
                self.episode_step = torch.zeros(count, dtype=torch.long, device=device)
        else:
            self.latent = torch.zeros((count, self.latent_size), device=device)
            self.remaining_steps = torch.zeros(count, dtype=torch.long, device=device)

    def set_heading_command(self, heading_deg, *, style=None, facing_deg=None, speed=None):
        """Change the command consumed on the next scheduled HLC update."""
        if not self.hierarchical or self.hlc_task not in ("heading", "heading-conditioned"):
            raise ValueError("This policy does not accept heading commands.")
        if not math.isfinite(heading_deg):
            raise ValueError("Heading must be finite.")
        if self.hlc_task == "heading-conditioned":
            if style not in range(3):
                raise ValueError("Style must be 0, 1 or 2.")
            self.style = style
        else:
            if facing_deg is None or speed is None or not math.isfinite(facing_deg) or not math.isfinite(speed) or speed < 0:
                raise ValueError("Facing must be finite and speed must be finite and nonnegative.")
            facing = math.radians(facing_deg)
            self.facing = (math.cos(facing), math.sin(facing))
            self.speed = speed
        heading = math.radians(heading_deg)
        self.heading = (math.cos(heading), math.sin(heading))

    def set_target_position(self, position):
        if not self.hierarchical or self.hlc_task not in ("location", "reach"):
            raise ValueError("This policy does not accept position commands.")
        position = tuple(map(float, position))
        if len(position) != len(self.target_position) or not all(map(math.isfinite, position)):
            raise ValueError(f"Expected {len(self.target_position)} finite target coordinates.")
        self.target_position = position

    @torch.inference_mode()
    def select_skill(self, motion_id, interpolation_steps=0):
        """Select an existing motion's latent without changing the humanoid's state."""
        if not self.direct_control or self.latent is None:
            raise ValueError("Skill selection requires an initialized low-level player.")
        if not 0 <= motion_id < self.library.num_motions() or interpolation_steps < 0:
            raise ValueError("Invalid motion index or transition length.")
        ids = torch.tensor([motion_id], device=self.device)
        target = self.encode_motion(ids, torch.zeros(1, device=self.device)).expand_as(self.latent)
        self.motion_id, self.motion_time = motion_id, 0.0
        self.transition = None
        if interpolation_steps:
            self.skill_blend = (self.latent, target, 0, interpolation_steps)
        else:
            self.latent = target.clone()
            self.skill_blend = None

    @torch.inference_mode()
    def action(self, observation, root_quaternion, done=None, *, root_position=None):
        if self.direct_control:
            self.latent_before_normalization = None
        if not self.direct_control:
            if done is not None:
                self.remaining_steps[done] = 0
            update = self.remaining_steps == 0
            self.hlc_updated = update
            if update.any():
                high_obs = observation[update]
                if not self.scene_observation:
                    positions = None if root_position is None else root_position[update]
                    task_obs = self._task_observations(root_quaternion[update], positions)
                    high_obs = torch.cat((high_obs, task_obs), dim=-1)
                if self.onnx is None:
                    action = self.hlc.action(high_obs)
                    if self.capture_latent:
                        if self.latent_before_normalization is None:
                            self.latent_before_normalization = action.new_zeros(self.latent.shape[0])
                        self.latent_before_normalization[update] = action.norm(dim=-1)
                    self.latent[update] = torch.nn.functional.normalize(action, dim=-1)
                else:
                    self.latent[update] = torch.from_numpy(self.onnx.high_level_latent(high_obs.numpy()))
                self.remaining_steps[update] = self.llc_steps
            self.remaining_steps.sub_(1)
        elif self.skill_blend is not None:
            source, target, step, duration = self.skill_blend
            step += 1
            if step == duration:
                self.latent = target.clone()
                self.skill_blend = None
            else:
                blended = torch.lerp(source, target, step / duration)
                if self.capture_latent:
                    self.latent_before_normalization = blended.norm(dim=-1)
                self.latent = torch.nn.functional.normalize(blended, dim=-1)
                self.skill_blend = (source, target, step, duration)
        elif self.transition is not None:
            if done is not None:
                self.episode_step[done] = 0
            if self.interpolation_steps:
                alpha = ((self.episode_step - self.transition_step) / self.interpolation_steps).clamp(0.0, 1.0)
            else:
                alpha = (self.episode_step >= self.transition_step).to(self.latent.dtype)
            blended = torch.lerp(self.initial_latent, self.target_latent, alpha[:, None])
            if self.capture_latent:
                self.latent_before_normalization = blended.norm(dim=-1)
            self.latent = torch.nn.functional.normalize(blended, dim=-1)
            self.episode_step.add_(1)
        if self.scene_observation:
            observation = observation[:, :self.llc_observation_size]
        if self.onnx is not None:
            return torch.from_numpy(self.onnx.action(observation.numpy(), self.latent.numpy()))
        return self.llc.action(observation, self.latent)

    def _task_observations(self, quaternion, root_position):
        count = quaternion.shape[0]
        if self.hlc_task == "location":
            if root_position is None:
                raise ValueError("Location playback requires environment-local root positions.")
            target = quaternion.new_tensor(self.target_position).expand(count, -1)
            return location_observations(quaternion, root_position, target)
        if self.hlc_task == "reach":
            target = quaternion.new_tensor(self.target_position).expand(count, -1)
            return reach_observations(quaternion, target)
        if self.hlc_task == "heading":
            move = quaternion.new_tensor(self.heading).expand(count, -1)
            facing = quaternion.new_tensor(self.facing).expand(count, -1)
            return heading_observations(quaternion, move, quaternion.new_full((count,), self.speed), facing)
        heading = quaternion.new_tensor((*self.heading, 0.0))
        local = quat_apply(inverse_heading(quaternion), heading)[:, :2]
        return torch.cat((local, local.new_full((count, 1), self.style)), dim=-1)


def write_trace(path: Path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name: np.stack(values) for name, values in frames.items()})
