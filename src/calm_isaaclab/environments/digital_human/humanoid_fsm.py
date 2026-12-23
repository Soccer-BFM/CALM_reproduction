"""Original CALM task-solving state machines for the digital human."""

import torch
import yaml
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from calm_isaaclab.embodiments.digital_human.state import inverse_heading

from .humanoid_position import HumanoidLocationEnv, HumanoidLocationEnvCfg, make_location_cfg
from .humanoid_strike import HumanoidStrikeEnv, HumanoidStrikeEnvCfg, make_strike_cfg


MOVEMENT = {"run": 0, "walk": 1, "crouch": 2}
IDLE = {"stand": 7, "roar": 8, "crouch": 9}
STRIKE = {"kick": 3, "sword_swipe": 4, "shield_swipe": 5, "shield_charge": 6}

LOCATION_THRESHOLDS = {7: (7, 3, 3), 8: (9, 3, 3), 9: (7, 3, 3)}
STRIKE_THRESHOLDS = {3: (50, 11, 9), 4: (22, 8, 5.5), 5: (22, 8, 5.5), 6: (15, 7, 7)}


def heading_to_target(root_quaternion, delta, style):
    yaw = torch.atan2(delta[:, 1], delta[:, 0])
    direction = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), dim=1)
    local = quat_apply(inverse_heading(root_quaternion), direction)
    return torch.cat((local[:, :2], style[:, None].to(local.dtype)), dim=1)


@configclass
class HumanoidLocationFsmCfg(HumanoidLocationEnvCfg):
    movement_id: int = 0
    idle_id: int = 8


@configclass
class HumanoidStrikeFsmCfg(HumanoidStrikeEnvCfg):
    movement_id: int = 0
    strike_id: int = 3
    idle_id: int = 7


def make_location_fsm_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    cfg = make_location_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    source = yaml.safe_load(humanoid.read_text(encoding="utf-8"))["env"]
    cfg.early_termination = False
    cfg.target_steps_min = 310
    cfg.target_steps_max = 320
    if cfg.enable_task_obs:
        cfg.observation_space += 1
    return HumanoidLocationFsmCfg(
        **vars(cfg), movement_id=MOVEMENT[source["movementType"].lower()], idle_id=IDLE[source["idleType"].lower()],
    )


def make_strike_fsm_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    cfg = make_strike_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    source = yaml.safe_load(humanoid.read_text(encoding="utf-8"))["env"]
    cfg.early_termination = False
    cfg.near_probability = 0.0
    cfg.target_distance_min = cfg.target_distance_max = 10.0
    if cfg.enable_task_obs:
        cfg.observation_space += 3 - HumanoidStrikeEnv.task_observation_size
    return HumanoidStrikeFsmCfg(
        **vars(cfg), movement_id=MOVEMENT[source["movementType"].lower()], strike_id=STRIKE[source["attackType"].lower()],
    )


class HumanoidLocationFsmEnv(HumanoidLocationEnv):
    task_observation_size = 3

    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.previous_position = torch.zeros((self.num_envs, 3), device=self.device)
        self.style = torch.full((self.num_envs,), cfg.movement_id, device=self.device, dtype=torch.long)
        self.skill_override = torch.full_like(self.style, -1)
        self.success = torch.zeros_like(self.style, dtype=torch.bool)

    def _reset_target(self, env_ids):
        super()._reset_target(env_ids)
        self.style[env_ids] = self.cfg.movement_id
        self.skill_override[env_ids] = -1
        self.success[env_ids] = False
        root = self.humanoid.data.root_link_pose_w.torch
        self.previous_position[env_ids] = root[env_ids, :3] - self.scene.env_origins[env_ids]

    def _heading_state(self):
        pose = self.humanoid.data.root_link_pose_w.torch
        position = pose[:, :2] - self.scene.env_origins[:, :2]
        delta = self.target_position - position
        distance_squared = delta.square().sum(dim=1)
        thresholds = LOCATION_THRESHOLDS[self.cfg.idle_id]
        movement = self.cfg.movement_id
        idle_threshold = thresholds[movement]
        if movement == MOVEMENT["run"]:
            self.style[distance_squared < idle_threshold] = MOVEMENT["walk"]
            idle_threshold = thresholds[MOVEMENT["walk"]]
        self.skill_override.copy_(torch.where(distance_squared < idle_threshold, self.cfg.idle_id, -1))
        speed_stat = (position - self.previous_position[:, :2]).square().sum(dim=1) / self.step_dt
        self.success |= (distance_squared < 1.0) & (speed_stat < 0.5)
        return pose[:, 3:], delta

    def _get_task_observations(self):
        quaternion, delta = self._heading_state()
        return heading_to_target(quaternion, delta, self.style)

    def _get_dones(self):
        self._heading_state()
        self.extras["fsm_success"] = self.success.clone()
        return super()._get_dones()


class HumanoidStrikeFsmEnv(HumanoidStrikeEnv):
    task_observation_size = 3

    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.style = torch.full((self.num_envs,), cfg.movement_id, device=self.device, dtype=torch.long)
        self.skill_override = torch.full_like(self.style, -1)
        self.stay_idle = torch.zeros_like(self.style, dtype=torch.bool)

    def _reset_target(self, env_ids):
        super()._reset_target(env_ids)
        self.style[env_ids] = self.cfg.movement_id
        self.skill_override[env_ids] = -1
        self.stay_idle[env_ids] = False

    def _get_task_observations(self):
        root = self.humanoid.data.root_link_pose_w.torch
        target = self.target.data.root_link_pose_w.torch
        delta = target[:, :2] - root[:, :2]
        distance_squared = delta.square().sum(dim=1)
        thresholds = STRIKE_THRESHOLDS[self.cfg.strike_id]
        movement = self.cfg.movement_id
        strike_threshold = thresholds[movement]
        if movement == MOVEMENT["run"]:
            self.style[distance_squared < strike_threshold] = MOVEMENT["walk"]
            strike_threshold = thresholds[MOVEMENT["walk"]]
        self.stay_idle |= self._target_up() < 0.7
        strike = torch.where(distance_squared < strike_threshold, self.cfg.strike_id, -1)
        self.skill_override.copy_(torch.where(self.stay_idle, self.cfg.idle_id, strike))
        return heading_to_target(root[:, 3:], delta, self.style)

    def _target_up(self):
        rotation = self.target.data.root_link_pose_w.torch[:, 3:]
        return quat_apply(rotation, rotation.new_tensor((0.0, 0.0, 1.0)))[:, 2]

    def _get_dones(self):
        self.extras["fsm_success"] = self._target_up() < 0.2
        return super()._get_dones()
