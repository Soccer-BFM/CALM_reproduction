"""CALM's original speed, movement direction and facing task."""

import math

import torch
import yaml
from isaaclab.utils import configclass

from calm_isaaclab.embodiments.digital_human.state import heading_forward, heading_observations

from .humanoid_amp import make_amp_humanoid_cfg
from .humanoid_amp_task import HumanoidAmpTaskEnv, HumanoidAmpTaskEnvCfg


@configclass
class HumanoidHeadingEnvCfg(HumanoidAmpTaskEnvCfg):
    speed_min: float = 1.5
    speed_max: float = 1.6
    heading_steps_min: int = 100
    heading_steps_max: int = 200
    random_heading: bool = True


def make_heading_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    base = make_amp_humanoid_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    options = yaml.safe_load(humanoid.read_text(encoding="utf-8"))["env"]
    cfg = HumanoidHeadingEnvCfg(
        **vars(base),
        speed_min=options["tarSpeedMin"], speed_max=options["tarSpeedMax"],
        heading_steps_min=options["headingChangeStepsMin"], heading_steps_max=options["headingChangeStepsMax"],
        random_heading=options["enableRandHeading"], enable_task_obs=options["enableTaskObs"],
    )
    if cfg.enable_task_obs:
        cfg.observation_space += HumanoidHeadingEnv.task_observation_size
    return cfg


def heading_rewards(displacement, quaternion, move_direction, speed, facing_direction, dt):
    velocity = displacement[:, :2] / dt
    projection = (velocity * move_direction).sum(dim=-1)
    tangent = velocity - projection[:, None] * move_direction
    error = (speed - projection).square() + 0.1 * tangent.sum(dim=-1).square()
    moving = torch.where(projection > 0, torch.exp(-0.25 * error), 0.0)
    facing = (facing_direction * heading_forward(quaternion)).sum(dim=-1).clamp_min(0.0)
    return 0.7 * moving + 0.3 * facing


class HumanoidHeadingEnv(HumanoidAmpTaskEnv):
    task_observation_size = 5

    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.move_direction = torch.zeros((self.num_envs, 2), device=self.device)
        self.facing_direction = torch.zeros_like(self.move_direction)
        self.target_speed = torch.ones(self.num_envs, device=self.device)
        self.change_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _reset_target(self, ids):
        cfg = self.cfg
        if cfg.random_heading:
            move = 2.0 * math.pi * torch.rand(ids.shape, device=self.device) - math.pi
            facing = 2.0 * math.pi * torch.rand(ids.shape, device=self.device) - math.pi
        else:
            move = torch.zeros(ids.shape, device=self.device)
            facing = move
        self.move_direction[ids] = torch.stack((move.cos(), move.sin()), dim=-1)
        self.facing_direction[ids] = torch.stack((facing.cos(), facing.sin()), dim=-1)
        self.target_speed[ids] = torch.rand(ids.shape, device=self.device) * (cfg.speed_max - cfg.speed_min) + cfg.speed_min
        self.change_step[ids] = self.episode_length_buf[ids] + torch.randint(
            cfg.heading_steps_min, cfg.heading_steps_max, ids.shape, device=self.device,
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_target(env_ids)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        ids = (self.episode_length_buf >= self.change_step).nonzero().flatten()
        self._reset_target(ids)
        self.previous_position = self.humanoid.data.root_link_pose_w.torch[:, :3].clone()

    def _get_task_observations(self):
        quat = self.humanoid.data.root_link_pose_w.torch[:, 3:]
        return heading_observations(quat, self.move_direction, self.target_speed, self.facing_direction)

    def _get_task_rewards(self):
        pose = self.humanoid.data.root_link_pose_w.torch
        return heading_rewards(
            pose[:, :3] - self.previous_position, pose[:, 3:],
            self.move_direction, self.target_speed, self.facing_direction, self.step_dt,
        )
