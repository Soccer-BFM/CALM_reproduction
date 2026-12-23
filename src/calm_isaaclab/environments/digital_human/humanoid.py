"""The CALM digital human on Isaac Lab's original Direct Workflow."""

import math
import re
from dataclasses import MISSING
from pathlib import Path

import torch
import yaml
from isaaclab import sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxCollisionCfg

from calm_isaaclab.embodiments.digital_human.mjcf import CalmHumanoidSpawnerCfg, load_links
from calm_isaaclab.embodiments.digital_human.state import HumanoidStateAdapter, pd_action_parameters, policy_observation
from calm_isaaclab.simulation import OvPhysxSettings


@configclass
class HumanoidSceneCfg(InteractiveSceneCfg):
    ground: AssetBaseCfg = MISSING
    humanoid: ArticulationCfg = MISSING
    body_contact: ContactSensorCfg = MISSING


@configclass
class HumanoidEnvCfg(DirectRLEnvCfg):
    scene: HumanoidSceneCfg = MISSING
    state_space = 0
    compute_final_obs = True
    local_root_obs: bool = False
    root_height_obs: bool = True
    allow_contact: tuple[str, ...] = ("right_foot", "left_foot")
    termination_height: float = 0.15
    early_termination: bool = True
    pd_control: bool = True
    power_scale: float = 1.0


def make_humanoid_cfg(
    project_root: Path,
    humanoid_yaml: Path,
    settings: OvPhysxSettings,
    *,
    num_envs: int | None = None,
    seed: int = 42,
) -> HumanoidEnvCfg:
    """Read the existing CALM YAML and bind the corresponding USD/PhysX scene."""
    with humanoid_yaml.open(encoding="utf-8") as file:
        source = yaml.safe_load(file)
    env = source["env"]
    physics = source["sim"]["physx"]
    asset = env["asset"]
    path = project_root / asset["assetRoot"] / asset["assetFileName"]
    links = load_links(path)
    env_count = env["numEnvs"] if num_envs is None else num_envs
    if env_count < 1:
        raise ValueError("CALM requires at least one environment.")
    spacing = float(env["envSpacing"])
    step_dt = settings.simulation.dt * settings.decimation
    substep_dt = 1 / (60 * source["sim"]["substeps"])
    if not math.isclose(settings.simulation.dt, substep_dt, rel_tol=1e-6):
        raise ValueError("Simulation dt must match the CALM physics substep.")
    if not math.isclose(step_dt, env["controlFrequencyInv"] / 60, rel_tol=1e-6):
        raise ValueError("Simulation decimation must preserve the CALM control period.")

    joint_properties = {
        re.escape(name): joint
        for link in links
        for name, joint in zip(link.backend_dof_names, link.joints, strict=True)
    }
    pd_control = env["pdControl"]
    gains = ImplicitActuatorCfg(
        joint_names_expr=list(joint_properties),
        stiffness={name: joint.stiffness for name, joint in joint_properties.items()} if pd_control else 0.0,
        damping={name: joint.damping for name, joint in joint_properties.items()} if pd_control else 0.0,
        armature={name: joint.armature for name, joint in joint_properties.items()},
        joint_effort_limit={name: joint.motor_effort for name, joint in joint_properties.items()},
    )
    humanoid = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Humanoid",
        spawn=CalmHumanoidSpawnerCfg(
            mjcf_path=path,
            pd_control=pd_control,
            contact_offset=physics["contact_offset"],
            rest_offset=physics["rest_offset"],
            max_depenetration_velocity=physics["max_depenetration_velocity"],
            position_iterations=physics["num_position_iterations"],
            velocity_iterations=physics["num_velocity_iterations"],
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.89)),
        actuators={"calm": gains},
    )
    ground_width = 2 * (math.ceil(math.sqrt(env_count)) + 2) * spacing
    plane = env["plane"]
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        collision_group=-1,
        spawn=sim_utils.CuboidCfg(
            size=(ground_width, ground_width, 0.1),
            collision_props=PhysxCollisionCfg(contact_offset=physics["contact_offset"], rest_offset=physics["rest_offset"]),
            physics_material=UsdPhysicsRigidBodyMaterialCfg(
                static_friction=plane["staticFriction"], dynamic_friction=plane["dynamicFriction"],
                restitution=plane["restitution"],
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    body_expr = "|".join(re.escape(link.name) for link in links)
    scene = HumanoidSceneCfg(
        num_envs=env_count,
        env_spacing=spacing,
        ground=ground,
        humanoid=humanoid,
        body_contact=ContactSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/Humanoid/({body_expr})"),
    )
    return HumanoidEnvCfg(
        scene=scene,
        sim=settings.simulation,
        decimation=settings.decimation,
        episode_length_s=env["episodeLength"] * step_dt,
        observation_space=len(links) * 15 - 2,
        action_space=len(joint_properties),
        local_root_obs=env["localRootObs"],
        root_height_obs=env.get("rootHeightObs", True),
        allow_contact=tuple(env["contactBodies"]),
        termination_height=env["terminationHeight"],
        early_termination=env["enableEarlyTermination"],
        pd_control=pd_control,
        power_scale=env["powerScale"],
        seed=seed,
    )


class HumanoidEnv(DirectRLEnv):
    def __init__(self, cfg: HumanoidEnvCfg, settings: OvPhysxSettings):
        self.settings = settings
        super().__init__(cfg)
        links = load_links(cfg.scene.humanoid.spawn.mjcf_path)
        self.state = HumanoidStateAdapter(self.humanoid, links, self.scene.env_origins)
        self.pd_offset, self.pd_scale = pd_action_parameters(links, self.device)
        self._motor_effort = self.pd_scale.new_tensor([joint.motor_effort for link in links for joint in link.joints])
        self._contact_order = torch.tensor(
            [self.contact.body_names.index(name) for name in self.state.body_names], device=self.device
        )
        body_names = self.state.body_names
        self._forbidden_contact = torch.tensor([name not in cfg.allow_contact for name in body_names], device=self.device)
        self._termination_heights = torch.full((len(body_names),), cfg.termination_height, device=self.device)
        self._termination_heights[body_names.index("head")] = max(cfg.termination_height, 0.3)
        if "shield" in body_names:
            self._termination_heights[body_names.index("left_lower_arm")] = max(cfg.termination_height, 0.32)

    def _setup_scene(self):
        self.settings.configure_physics_scene(self.sim.stage)
        self.humanoid = self.scene["humanoid"]
        self.contact = self.scene["body_contact"]

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-1.0, 1.0)
        if self.cfg.pd_control:
            command = self.pd_offset + self.pd_scale * self.actions
        else:
            command = self._motor_effort * self.cfg.power_scale * self.actions
        self._joint_command = command.index_select(1, self.state.backend_indices)

    def _apply_action(self):
        target = self.humanoid.actuators.target_command
        if self.cfg.pd_control:
            target.set_position_index(value=self._joint_command)
        else:
            target.set_effort_index(value=self._joint_command)

    def _get_observations(self):
        data = self.humanoid.data
        body_pose = data.body_link_pose_w.torch.index_select(1, self.state.body_indices)
        body_pose[..., :3] -= self.scene.env_origins[:, None, :]
        body_velocity = data.body_com_vel_w.torch.index_select(1, self.state.body_indices)
        obs = policy_observation(body_pose, body_velocity, self.cfg.local_root_obs, self.cfg.root_height_obs)
        return {"policy": obs}

    def _get_rewards(self):
        return torch.ones(self.num_envs, device=self.device)

    def _get_dones(self):
        timed_out = self.episode_length_buf >= self.max_episode_length - 1
        if self.cfg.early_termination:
            contacts = self.contact.data.net_forces_w.torch.index_select(1, self._contact_order)
            body_z = self.humanoid.data.body_link_pos_w.torch[:, :, 2].index_select(1, self.state.body_indices)
            body_z = body_z - self.scene.env_origins[:, 2:3]
            fall_contact = ((contacts.abs() > 0.1).any(dim=-1) & self._forbidden_contact).any(dim=-1)
            fall_height = ((body_z < self._termination_heights) & self._forbidden_contact).any(dim=-1)
            terminated = fall_contact & fall_height & (self.episode_length_buf > 1)
        else:
            terminated = torch.zeros_like(timed_out)
        return terminated, timed_out

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_state(env_ids)

    def _reset_state(self, env_ids):
        data = self.humanoid.data
        self.state.write(
            env_ids,
            data.default_root_pose.torch[env_ids],
            data.default_root_vel.torch[env_ids],
            data.default_joint_pos.torch[env_ids].index_select(1, self.state.dof_indices),
            data.default_joint_vel.torch[env_ids].index_select(1, self.state.dof_indices),
        )
