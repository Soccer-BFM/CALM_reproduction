"""Original CALM tasks for reaching a point and moving to a ground location."""

import torch
import yaml
from isaaclab.utils import configclass

from calm_isaaclab.embodiments.digital_human.state import heading_forward, location_observations, reach_observations

from .humanoid_amp import make_amp_humanoid_cfg
from .humanoid_amp_task import HumanoidAmpTaskEnv, HumanoidAmpTaskEnvCfg


@configclass
class PositionTargetEnvCfg(HumanoidAmpTaskEnvCfg):
    target_steps_min: int = 100
    target_steps_max: int = 200
    target_distance_max: float = 10.0


@configclass
class HumanoidReachEnvCfg(PositionTargetEnvCfg):
    target_height_min: float = 0.2
    target_height_max: float = 2.0
    reach_body_name: str = "sword"


@configclass
class HumanoidLocationEnvCfg(PositionTargetEnvCfg):
    target_speed: float = 1.0


def _position_cfg_options(project, humanoid, settings, motion, num_envs, seed):
    base = make_amp_humanoid_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    source = yaml.safe_load(humanoid.read_text(encoding="utf-8"))["env"]
    options = dict(
        **vars(base), enable_task_obs=source["enableTaskObs"], target_steps_min=source["tarChangeStepsMin"],
        target_steps_max=source["tarChangeStepsMax"], target_distance_max=source["tarDistMax"],
    )
    return options, source


def make_reach_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    options, source = _position_cfg_options(project, humanoid, settings, motion, num_envs, seed)
    cfg = HumanoidReachEnvCfg(
        **options, target_height_min=source["tarHeightMin"], target_height_max=source["tarHeightMax"],
        reach_body_name=source["reachBodyName"],
    )
    if cfg.enable_task_obs:
        cfg.observation_space += HumanoidReachEnv.task_observation_size
    return cfg


def make_location_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    options, source = _position_cfg_options(project, humanoid, settings, motion, num_envs, seed)
    cfg = HumanoidLocationEnvCfg(**options, target_speed=source["tarSpeed"])
    if cfg.enable_task_obs:
        cfg.observation_space += HumanoidLocationEnv.task_observation_size
    return cfg


def reach_rewards(body_position, target):
    return torch.exp(-4.0 * (target - body_position).square().sum(dim=-1))


def location_rewards(root_position, previous_position, quaternion, target, target_speed, dt):
    delta = target - root_position[:, :2]
    error = delta.square().sum(dim=-1)
    position = torch.exp(-0.5 * error)
    direction = torch.nn.functional.normalize(delta, dim=-1)
    velocity = (root_position[:, :2] - previous_position[:, :2]) / dt
    progress = (direction * velocity).sum(dim=-1)
    speed_error = (target_speed - progress).clamp_min(0.0)
    speed = torch.where(progress > 0.0, torch.exp(-4.0 * speed_error.square()), 0.0)
    facing = (direction * heading_forward(quaternion)).sum(dim=-1).clamp_min(0.0)
    near = error < 0.5
    return 0.5 * position + 0.4 * torch.where(near, 1.0, speed) + 0.1 * torch.where(near, 1.0, facing)


class PositionTargetEnv(HumanoidAmpTaskEnv):
    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.target_position = torch.zeros((self.num_envs, self.target_position_size), device=self.device)
        self.change_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _sample_target(self, ids):
        raise NotImplementedError

    def _reset_target(self, ids):
        cfg = self.cfg
        self.target_position[ids] = self._sample_target(ids)
        self.change_step[ids] = self.episode_length_buf[ids] + torch.randint(
            cfg.target_steps_min, cfg.target_steps_max, ids.shape, device=self.device,
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_target(env_ids)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        ids = (self.episode_length_buf >= self.change_step).nonzero().flatten()
        self._reset_target(ids)


class HumanoidReachEnv(PositionTargetEnv):
    task_observation_size = 3
    target_position_size = 3

    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.reach_body_index = self.humanoid.body_names.index(cfg.reach_body_name)

    def _sample_target(self, ids):
        cfg = self.cfg
        samples = torch.rand((ids.numel(), 3), device=self.device)
        samples[:, :2] = cfg.target_distance_max * (2.0 * samples[:, :2] - 1.0)
        samples[:, 2] = cfg.target_height_min + (cfg.target_height_max - cfg.target_height_min) * samples[:, 2]
        return samples

    def _get_task_observations(self):
        quaternion = self.humanoid.data.root_link_pose_w.torch[:, 3:]
        return reach_observations(quaternion, self.target_position)

    def _get_task_rewards(self):
        body = self.humanoid.data.body_link_pos_w.torch[:, self.reach_body_index] - self.scene.env_origins
        return reach_rewards(body, self.target_position)


class HumanoidLocationEnv(PositionTargetEnv):
    task_observation_size = 2
    target_position_size = 2

    def _sample_target(self, ids):
        root = self.humanoid.data.root_link_pose_w.torch[ids, :2] - self.scene.env_origins[ids, :2]
        offset = self.cfg.target_distance_max * (2.0 * torch.rand((ids.numel(), 2), device=self.device) - 1.0)
        return root + offset

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self.previous_position = self.humanoid.data.root_link_pose_w.torch[:, :3] - self.scene.env_origins

    def _get_task_observations(self):
        pose = self.humanoid.data.root_link_pose_w.torch
        return location_observations(pose[:, 3:], pose[:, :3] - self.scene.env_origins, self.target_position)

    def _get_task_rewards(self):
        pose = self.humanoid.data.root_link_pose_w.torch
        return location_rewards(
            pose[:, :3] - self.scene.env_origins, self.previous_position, pose[:, 3:], self.target_position,
            self.cfg.target_speed, self.step_dt,
        )
