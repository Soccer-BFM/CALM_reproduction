"""CALM's style-conditioned heading task using native Isaac Lab steps and resets."""

import math

import torch
import yaml
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from calm_isaaclab.embodiments.digital_human.state import inverse_heading

from .humanoid_amp import make_amp_humanoid_cfg
from .humanoid_amp_task import HumanoidAmpTaskEnv, HumanoidAmpTaskEnvCfg


@configclass
class HumanoidHeadingConditionedCfg(HumanoidAmpTaskEnvCfg):
    heading_steps_min: int = 100
    heading_steps_max: int = 200


def make_heading_conditioned_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    base = make_amp_humanoid_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    options = yaml.safe_load(humanoid.read_text(encoding="utf-8"))["env"]
    cfg = HumanoidHeadingConditionedCfg(
        **vars(base), heading_steps_min=options["headingChangeStepsMin"],
        heading_steps_max=options["headingChangeStepsMax"], enable_task_obs=options["enableTaskObs"],
    )
    if cfg.enable_task_obs:
        cfg.observation_space += HumanoidHeadingConditionedEnv.task_observation_size
    return cfg


def heading_observation(root_quaternion, direction, style):
    local_direction = quat_apply(
        inverse_heading(root_quaternion), torch.nn.functional.pad(direction, (0, 1))
    )
    return torch.cat((local_direction[:, :2], style[:, None]), dim=-1)


def heading_reward(displacement, direction, speed, dt):
    planar_vel = displacement[:, :2] / dt
    forward_speed = (direction * planar_vel).sum(dim=-1)
    speed_reward = torch.where(forward_speed > 0, torch.exp(-0.25 * (speed - forward_speed).square()), 0.0)
    direction_error = (direction - torch.nn.functional.normalize(planar_vel, dim=-1)).norm(dim=-1)
    return 0.4 * speed_reward + 0.6 * torch.exp(-2.0 * direction_error)


class HumanoidHeadingConditionedEnv(HumanoidAmpTaskEnv):
    task_observation_size = 3

    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.direction = torch.zeros((self.num_envs, 2), device=self.device)
        self.style = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.change_step = torch.zeros_like(self.style)
        self.speeds = torch.tensor([6.0, 3.5, 3.5], device=self.device)

    def _reset_target(self, ids):
        heading = 2.0 * math.pi * torch.rand(ids.shape, device=self.device) - math.pi
        self.direction[ids] = torch.stack((heading.cos(), heading.sin()), dim=-1)
        self.style[ids] = torch.randint(3, ids.shape, device=self.device)
        self.change_step[ids] = self.episode_length_buf[ids] + torch.randint(
            self.cfg.heading_steps_min, self.cfg.heading_steps_max, ids.shape, device=self.device,
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_target(env_ids)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        ids = (self.episode_length_buf >= self.change_step).nonzero().flatten()
        self._reset_target(ids)
        data = self.humanoid.data
        self.previous_position = data.root_link_pose_w.torch[:, :3].clone()

    def _get_task_observations(self):
        quat = self.humanoid.data.root_link_pose_w.torch[:, 3:]
        return heading_observation(quat, self.direction, self.style)

    def _get_task_rewards(self):
        position = self.humanoid.data.root_link_pose_w.torch[:, :3]
        # The base environment may change the target during automatic reset.
        self.extras["target_style"] = self.style.clone()
        return heading_reward(position - self.previous_position, self.direction, self.speeds[self.style], self.step_dt)
