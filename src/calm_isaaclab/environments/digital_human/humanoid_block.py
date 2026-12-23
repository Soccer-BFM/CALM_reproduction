"""CALM's original shield-blocking task on the Direct Workflow."""

from dataclasses import MISSING

import torch
import yaml
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_mul

from calm_isaaclab.embodiments.digital_human.state import inverse_heading, tangent_normal

from .humanoid import HumanoidSceneCfg
from .humanoid_amp import make_amp_humanoid_cfg
from .humanoid_amp_task import HumanoidAmpTaskEnv, HumanoidAmpTaskEnvCfg
from .projectiles import projectile_spawner


@configclass
class HumanoidBlockSceneCfg(HumanoidSceneCfg):
    projectile: RigidObjectCfg = MISSING
    projectile_contact: ContactSensorCfg = MISSING


@configclass
class HumanoidBlockEnvCfg(HumanoidAmpTaskEnvCfg):
    block_body_names: tuple[str, ...] = MISSING
    target_body_names: tuple[str, ...] = MISSING


def make_block_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    base = make_amp_humanoid_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    options = yaml.safe_load(humanoid.read_text(encoding="utf-8"))["env"]
    asset = project / "calm/data/assets/mjcf/block_projectile.urdf"
    spawn = projectile_spawner(asset, 100.0, base.scene.ground.spawn.collision_props)
    spawn.activate_contact_sensors = True
    projectile = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/BlockProjectile",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.0)),
    )
    base.scene = HumanoidBlockSceneCfg(
        **vars(base.scene), projectile=projectile,
        projectile_contact=ContactSensorCfg(prim_path=projectile.prim_path, history_length=base.decimation),
    )
    base.scene.body_contact.history_length = base.decimation
    cfg = HumanoidBlockEnvCfg(
        **vars(base), block_body_names=tuple(options["blockBodyNames"]),
        target_body_names=tuple(options["tarBodyNames"]), enable_task_obs=options["enableTaskObs"],
    )
    if cfg.enable_task_obs:
        cfg.observation_space += HumanoidBlockEnv.task_observation_size
    return cfg


class HumanoidBlockEnv(HumanoidAmpTaskEnv):
    task_observation_size = 18
    projectile_period = 70
    warmup_steps = 40

    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.projectile = self.scene["projectile"]
        self.projectile_contact = self.scene["projectile_contact"]
        self.hit_outcome = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self._relative_position = torch.zeros((self.num_envs, 3), device=self.device)
        self._block_body = torch.tensor(
            [name in cfg.block_body_names for name in self.contact.body_names], device=self.device,
        )
        self._non_block_body = torch.tensor(
            [name not in cfg.block_body_names and name not in cfg.allow_contact for name in self.contact.body_names],
            device=self.device,
        )
        self._target_body = torch.tensor(
            [self.humanoid.body_names.index(name) for name in cfg.target_body_names], device=self.device,
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_projectile_cycle(env_ids)
        self._place_warmup_projectile(env_ids)

    def _reset_projectile_cycle(self, env_ids):
        draw = torch.rand((env_ids.numel(), 3), device=self.device)
        angle, radius, height = 2.0 * torch.pi * draw[:, 0], 1.5 + 1.5 * draw[:, 1], 0.25 + 1.75 * draw[:, 2]
        self._relative_position[env_ids] = torch.stack((radius * angle.cos(), radius * angle.sin(), height), dim=-1)
        self.hit_outcome[env_ids] = 0

    def _place_warmup_projectile(self, env_ids):
        root = self.humanoid.data.root_link_pose_w.torch[env_ids, :2]
        pose = self.projectile.data.default_root_pose.torch[env_ids]
        pose[:, :3] = self._relative_position[env_ids]
        pose[:, :2] += root
        pose[:, 2] += self.scene.env_origins[env_ids, 2]
        self.projectile.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.projectile.write_root_com_velocity_to_sim_index(root_velocity=pose.new_zeros((len(env_ids), 6)), env_ids=env_ids)

    def _launch_projectile(self, env_ids):
        choice = torch.randint(self._target_body.numel(), (len(env_ids),), device=self.device)
        target = self.humanoid.data.body_link_pos_w.torch[env_ids, self._target_body[choice]]
        position = self.projectile.data.root_link_pose_w.torch[env_ids, :3]
        delta = target - position
        direction = torch.nn.functional.normalize(delta + 0.1 * torch.randn_like(delta), dim=-1)
        velocity = delta.new_zeros((len(env_ids), 6))
        velocity[:, :3] = direction * (30.0 + 10.0 * torch.rand((len(env_ids), 1), device=self.device))
        self.projectile.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)

    def _record_first_hit(self):
        contacts = (self.contact.data.net_forces_w_history.torch.abs() > 1.0).any(dim=-1)
        projectile = (self.projectile_contact.data.net_forces_w_history.torch[:, :, 0].abs() > 1.0).any(dim=-1)
        block = (contacts & self._block_body).any(dim=-1)
        other = (contacts & self._non_block_body).any(dim=-1)
        # Match the source classifier in physics-step order. Sensor histories are newest first.
        hit = (projectile & (block | other)).flip(dims=(1,))
        first = hit.to(torch.int32).argmax(dim=1, keepdim=True)
        failure = other.flip(dims=(1,)).gather(1, first).squeeze(1)
        outcome = torch.where(failure, -1, 1)
        self.hit_outcome.copy_(torch.where(hit.any(dim=1) & (self.hit_outcome == 0), outcome, self.hit_outcome))

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        self._record_first_hit()
        if self.cfg.early_termination:
            root_xy = self.humanoid.data.root_link_pose_w.torch[:, :2] - self.scene.env_origins[:, :2]
            fail = (self.hit_outcome == -1) | (root_xy.square().sum(dim=1) > 4.0)
            terminated |= (self.episode_length_buf > 1) & fail

        previous_step = self.episode_length_buf - 1
        phase = previous_step.remainder(self.projectile_period)
        active = ~(terminated | timed_out)
        restart = active & (phase == 0) & (previous_step > 0)
        warmup_ids = (active & (phase < self.warmup_steps)).nonzero().flatten()
        launch_ids = (active & (phase == self.warmup_steps)).nonzero().flatten()
        restart_ids = restart.nonzero().flatten()
        if restart_ids.numel():
            self._reset_projectile_cycle(restart_ids)
        if warmup_ids.numel():
            self._place_warmup_projectile(warmup_ids)
        if launch_ids.numel():
            self._launch_projectile(launch_ids)
        self.extras["block_outcome"] = self.hit_outcome.clone()
        self.extras["block_launch"] = active & (phase == self.warmup_steps)
        self.extras["terminate"] = terminated
        return terminated, timed_out

    def _get_task_rewards(self):
        return (self.hit_outcome == 1).to(torch.float32)

    def _get_task_observations(self):
        root = self.humanoid.data.root_link_pose_w.torch
        projectile = self.projectile.data.root_link_pose_w.torch
        velocity = self.projectile.data.root_com_vel_w.torch
        phase = self.episode_length_buf.remainder(self.projectile_period) / self.projectile_period
        heading = inverse_heading(root[:, 3:])
        return torch.cat((
            phase[:, None],
            quat_apply(heading, self.scene.env_origins - root[:, :3])[:, :2],
            quat_apply(heading, projectile[:, :3] - root[:, :3]),
            tangent_normal(quat_mul(heading, projectile[:, 3:])),
            quat_apply(heading, velocity[:, :3]),
            quat_apply(heading, velocity[:, 3:]),
        ), dim=1)

    def _invalid_physics(self, live_amp):
        return (
            super()._invalid_physics(live_amp)
            | ~self.projectile.data.root_link_pose_w.torch.isfinite().all(dim=1)
            | ~self.projectile.data.root_com_vel_w.torch.isfinite().all(dim=1)
        )
