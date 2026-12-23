"""Digital-human Strike task and its original rigid practice target."""

from dataclasses import MISSING
from math import degrees
from pathlib import Path
from xml.etree import ElementTree

import torch
import yaml
from isaaclab import sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from scipy.spatial.transform import Rotation

from calm_isaaclab.embodiments.digital_human.state import inverse_heading, tangent_normal

from .humanoid import HumanoidSceneCfg
from .humanoid_amp import make_amp_humanoid_cfg
from .humanoid_amp_task import HumanoidAmpTaskEnv, HumanoidAmpTaskEnvCfg


@clone
def spawn_strike_target(prim_path, cfg, translation=None, orientation=None):
    target = sim_utils.spawn_cuboid(prim_path, cfg, translation, orientation)
    source = ElementTree.parse(cfg.asset_path).find("link")
    for index, visual in enumerate(source.findall("visual")[1:]):
        geometry = visual.find("geometry/box")
        origin = visual.find("origin")
        color = visual.find("material/color")
        shape = sim_utils.CuboidCfg(
            size=tuple(map(float, geometry.attrib["size"].split())),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(map(float, color.attrib["rgba"].split()[:3]))),
        )
        translation = tuple(map(float, origin.attrib["xyz"].split()))
        angles = tuple(map(float, origin.get("rpy", "0 0 0").split()))
        quaternion = tuple(Rotation.from_euler("xyz", angles).as_quat())
        sim_utils.spawn_cuboid(f"{prim_path}/Detail_{index}", shape, translation, quaternion)
    return target


@configclass
class StrikeTargetSpawnerCfg(sim_utils.CuboidCfg):
    func = spawn_strike_target
    asset_path: Path = MISSING


@configclass
class HumanoidStrikeSceneCfg(HumanoidSceneCfg):
    target: RigidObjectCfg = MISSING
    target_contact: ContactSensorCfg = MISSING


@configclass
class HumanoidStrikeEnvCfg(HumanoidAmpTaskEnvCfg):
    strike_body_names: tuple[str, ...] = MISSING
    target_distance_min: float = 0.5
    target_distance_max: float = 10.0
    near_distance: float = 1.5
    near_probability: float = 0.5


def make_strike_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42):
    base = make_amp_humanoid_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    options = yaml.safe_load(humanoid.read_text(encoding="utf-8"))["env"]
    asset = project / "calm/data/assets/mjcf/strike_target.urdf"
    source = ElementTree.parse(asset).find("link")
    geometry = source.find("collision/geometry/box")
    color = source.find("visual/material/color")
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/StrikeTarget",
        spawn=StrikeTargetSpawnerCfg(
            asset_path=asset, size=tuple(map(float, geometry.attrib["size"].split())),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(map(float, color.attrib["rgba"].split()[:3]))),
            rigid_props=[
                sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                PhysxRigidBodyCfg(linear_damping=0.01, angular_damping=0.01, max_angular_velocity=degrees(100.0)),
            ],
            collision_props=base.scene.ground.spawn.collision_props,
            mass_props=[sim_utils.MassCfg(density=30.0)],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.9)),
    )
    base.scene = HumanoidStrikeSceneCfg(
        **vars(base.scene), target=target, target_contact=ContactSensorCfg(prim_path=target.prim_path),
    )
    cfg = HumanoidStrikeEnvCfg(
        **vars(base), strike_body_names=tuple(options["strikeBodyNames"]), enable_task_obs=options["enableTaskObs"],
    )
    if cfg.enable_task_obs:
        cfg.observation_space += HumanoidStrikeEnv.task_observation_size
    return cfg


def strike_observations(root, target, target_velocity, origins):
    heading = inverse_heading(root[:, 3:])
    delta = target[:, :3] - root[:, :3]
    delta[:, 2] = target[:, 2] - origins[:, 2]
    rotation = quat_mul(heading, target[:, 3:])
    return torch.cat((
        quat_apply(heading, delta), tangent_normal(rotation),
        quat_apply(heading, target_velocity[:, :3]), quat_apply(heading, target_velocity[:, 3:]),
    ), dim=1)


def strike_reward(root_position, previous_position, target, dt):
    up = quat_apply(target[:, 3:], target.new_tensor((0.0, 0.0, 1.0)))[:, 2]
    direction = torch.nn.functional.normalize(target[:, :2] - root_position[:, :2], dim=1)
    velocity = (root_position[:, :2] - previous_position[:, :2]) / dt
    speed = (direction * velocity).sum(dim=1)
    approach = torch.where(speed > 0, torch.exp(-4.0 * (1.0 - speed).clamp_min(0.0).square()), 0.0)
    reward = 0.6 * (1.0 - up).clamp_min(0.0) + 0.4 * approach
    return torch.where(up < 0.2, 1.0, reward)


class HumanoidStrikeEnv(HumanoidAmpTaskEnv):
    task_observation_size = 15

    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.target = self.scene["target"]
        self.target_contact = self.scene["target_contact"]
        self._non_strike_body = torch.tensor(
            [name not in cfg.strike_body_names for name in self.state.body_names], device=self.device,
        ) & self._forbidden_contact
        self.previous_position = torch.zeros((self.num_envs, 3), device=self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_target(env_ids)

    def _reset_target(self, env_ids):
        root = self.humanoid.data.root_link_pose_w.torch[env_ids, :3]
        draw = torch.rand((env_ids.numel(), 4), device=self.device)
        cfg = self.cfg
        distance_limit = torch.where(draw[:, 0] < cfg.near_probability, cfg.near_distance, cfg.target_distance_max)
        radius = cfg.target_distance_min + (distance_limit - cfg.target_distance_min) * draw[:, 1]
        angle = 2.0 * torch.pi * draw[:, 2]
        xy = root[:, :2] + radius[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)
        height = self.scene.env_origins[env_ids, 2:3] + 0.9
        quaternion = quat_from_angle_axis(2.0 * torch.pi * draw[:, 3], root.new_tensor((0.0, 0.0, 1.0)))
        self.target.write_root_link_pose_to_sim_index(root_pose=torch.cat((xy, height, quaternion), dim=1), env_ids=env_ids)
        self.target.write_root_com_velocity_to_sim_index(root_velocity=root.new_zeros((len(env_ids), 6)), env_ids=env_ids)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self.previous_position.copy_(self.humanoid.data.root_link_pose_w.torch[:, :3])

    def _get_task_observations(self):
        return strike_observations(
            self.humanoid.data.root_link_pose_w.torch, self.target.data.root_link_pose_w.torch,
            self.target.data.root_com_vel_w.torch, self.scene.env_origins,
        )

    def _get_task_rewards(self):
        return strike_reward(
            self.humanoid.data.root_link_pose_w.torch[:, :3], self.previous_position,
            self.target.data.root_link_pose_w.torch, self.step_dt,
        )

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        if self.cfg.early_termination:
            target_contact = (self.target_contact.data.net_forces_w.torch[:, 0, :2].abs() > 1.0).any(dim=1)
            forces = self.contact.data.net_forces_w.torch.index_select(1, self._contact_order)
            non_strike_contact = ((forces.abs() > 1.0).any(dim=2) & self._non_strike_body).any(dim=1)
            terminated |= (self.episode_length_buf > 1) & target_contact & non_strike_contact
        self.extras["terminate"] = terminated
        return terminated, timed_out

    def _invalid_physics(self, live_amp):
        return (
            super()._invalid_physics(live_amp)
            | ~self.target.data.root_link_pose_w.torch.isfinite().all(dim=1)
            | ~self.target.data.root_com_vel_w.torch.isfinite().all(dim=1)
        )
