"""Isaac Lab 2.3.2 implementation of the PhysicsFC simulator state."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from isaaclab import sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg

from .isaaclab_assets import write_humanoid
from .scene import SceneState, wxyz_to_xyzw, xyzw_to_wxyz


class IsaacLabPhysics(SceneState):
    def __init__(self, task, skill):
        super().__init__(task, skill)
        env = task.cfg["env"]
        self._assets = TemporaryDirectory(prefix="physicsfc-lab-")
        root = Path(self._assets.name)
        path = root / "humanoid.usda"
        joint_names = write_humanoid(self, path)
        self._backend_names = dict(zip(joint_names, self.joints, strict=True))

        px = task.cfg.get("sim", {}).get("physx", {})
        self.context = sim.SimulationContext(sim.SimulationCfg(
            dt=self.physics_dt, render_interval=task.control_freq_inv * self.substeps, device=task.device,
            physx=sim.PhysxCfg(
                solver_type=px.get("solver_type", 1),
                bounce_threshold_velocity=px.get("bounce_threshold_velocity", 0.2),
            ),
        ))
        try:
            self._build_scene(task, env, px, path)
        except BaseException:
            self.close()
            raise

    def _build_scene(self, task, env, px, path):
        cfg = InteractiveSceneCfg(
            num_envs=self.num_envs, env_spacing=env["envSpacing"] * 2, replicate_physics=True,
            filter_collisions=True,
        )
        cfg.humanoid = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Humanoid",
            spawn=sim.UsdFileCfg(
                usd_path=str(path), activate_contact_sensors=True,
                rigid_props=sim.RigidBodyPropertiesCfg(
                    angular_damping=0.01, max_angular_velocity=5729.58,
                    max_depenetration_velocity=px.get("max_depenetration_velocity", 10.0),
                ),
                articulation_props=sim.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=task._get_humanoid_collision_filter() <= 0,
                    solver_position_iteration_count=px.get("num_position_iterations", 4),
                    solver_velocity_iteration_count=px.get("num_velocity_iterations", 0),
                ),
                collision_props=sim.CollisionPropertiesCfg(
                    contact_offset=px.get("contact_offset", 0.02), rest_offset=px.get("rest_offset", 0.0),
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.89), joint_pos={".*": 0.0}),
            actuators={"humanoid": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness={name: j.stiffness if task._pd_control else 0.0 for name, j in self._backend_names.items()},
                damping={name: j.damping if task._pd_control else 0.0 for name, j in self._backend_names.items()},
                armature={name: j.armature for name, j in self._backend_names.items()},
                effort_limit_sim={name: j.motor_effort for name, j in self._backend_names.items()},
            )},
        )
        cfg.contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Humanoid/.*")
        plane = env["plane"]
        ground = sim.CuboidCfg(
            size=(1000.0, 1000.0, 0.5), collision_props=sim.CollisionPropertiesCfg(),
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=plane["staticFriction"], dynamic_friction=plane["dynamicFriction"],
                restitution=plane["restitution"],
            ),
        )
        ground.func("/World/Ground", ground, translation=(0.0, 0.0, -0.25))
        if self.ball is not None:
            ball = self.ball
            cfg.ball = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Ball",
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, ball.radius)),
                spawn=sim.SphereCfg(
                    radius=ball.radius, activate_contact_sensors=True,
                    mass_props=sim.MassPropertiesCfg(mass=ball.mass),
                    rigid_props=sim.RigidBodyPropertiesCfg(
                        linear_damping=ball.linear_damping, angular_damping=ball.angular_damping,
                        max_angular_velocity=5729.58,
                    ),
                    collision_props=sim.CollisionPropertiesCfg(),
                    physics_material=sim.RigidBodyMaterialCfg(
                        static_friction=ball.friction, dynamic_friction=ball.friction,
                        restitution=ball.restitution, restitution_combine_mode="max",
                    ),
                ),
            )
            cfg.ball_contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Ball")
        self.scene = InteractiveScene(cfg)
        self.scene.filter_collisions(global_prim_paths=["/World/Ground"])
        self.context.reset()
        self.scene.update(self.physics_dt)
        self.robot = self.scene["humanoid"]
        self._origins = self.scene.env_origins
        self._joints = [self.robot.joint_names.index(name) for name in self._backend_names]
        self._bodies = [self.robot.body_names.index(name) for name in self.body_names]
        sensor = self.scene["contacts"]
        self._contacts = [sensor.body_names.index(name) for name in self.body_names]
        self._ball_actor = self.scene["ball"] if self.ball else None
        self.refresh()

    def refresh(self):
        robot = self.robot.data
        roots = self.roots[:, 0]
        roots[:, :3] = robot.root_link_pos_w - self._origins
        roots[:, 3:7] = wxyz_to_xyzw(robot.root_link_quat_w)
        roots[:, 7:13] = robot.root_link_vel_w
        self.bodies[..., :3] = robot.body_link_pos_w[:, self._bodies] - self._origins[:, None]
        self.bodies[..., 3:7] = wxyz_to_xyzw(robot.body_link_quat_w[:, self._bodies])
        self.bodies[..., 7:13] = robot.body_link_vel_w[:, self._bodies]
        self.joint_pos.copy_(robot.joint_pos[:, self._joints])
        self.joint_vel.copy_(robot.joint_vel[:, self._joints])
        self.contact_forces.copy_(self.scene["contacts"].data.net_forces_w[:, self._contacts])
        if self._ball_actor is not None:
            ball = self._ball_actor.data
            state = self.roots[:, self.ball.slot]
            state[:, :3] = ball.root_link_pos_w - self._origins
            state[:, 3:7] = wxyz_to_xyzw(ball.root_link_quat_w)
            state[:, 7:13] = ball.root_link_vel_w
            self.ball_contact_forces.copy_(self.scene["ball_contacts"].data.net_forces_w[:, 0])

    def _write_root(self, asset, rows, slot):
        if rows.numel():
            state = self.roots[rows, slot]
            pose = torch.cat((state[:, :3] + self._origins[rows], xyzw_to_wxyz(state[:, 3:7])), dim=-1)
            asset.write_root_link_pose_to_sim(pose, env_ids=rows)
            asset.write_root_link_velocity_to_sim(state[:, 7:13], env_ids=rows)

    def write_actor_roots(self, actor_ids):
        self._write_root(self.robot, self.actor_rows(actor_ids, 0), 0)
        if self._ball_actor is not None:
            self._write_root(self._ball_actor, self.actor_rows(actor_ids, self.ball.slot), self.ball.slot)

    def write_joints(self, env_ids):
        self.robot.write_joint_state_to_sim(
            self.joint_pos[env_ids], self.joint_vel[env_ids], joint_ids=self._joints, env_ids=env_ids
        )

    def set_position_target(self, targets):
        self.robot.set_joint_position_target(targets, joint_ids=self._joints)

    def set_effort_target(self, efforts):
        self.robot.set_joint_effort_target(efforts, joint_ids=self._joints)

    def step(self, intervals):
        for _ in range(intervals * self.substeps):
            self.scene.write_data_to_sim()
            self.context.step(render=False)
            self.scene.update(self.physics_dt)

    def close(self):
        # Detach Isaac Lab 2.3.2's STOP callback before ending the timeline.
        self.context.clear_instance()
        self.context.stop()
        self._assets.cleanup()
