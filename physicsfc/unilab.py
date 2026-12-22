"""UniLab environment lifecycle backed by UniSim's batched MuJoCo adapter."""

from dataclasses import dataclass
from functools import partial
from math import hypot, log, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import gymnasium as gym
import numpy as np
import torch

from unilab.base import registry
from unilab.base.backend_factory import create_backend
from unilab.base.base import EnvCfg
from unilab.base.scene import SceneCfg
from unilab.base.torch_env import TorchEnv
from unisim.backend.base import TensorIOSpec
from unisim.dr.types import RESET_TERM_DOF_DAMPING, TensorResetRandomizationPayload

from .scene import SceneState, wxyz_to_xyzw, xyzw_to_wxyz
from .tasks import SKILLS, load_task_config, make_task
from .joint_coordinates import (
    hinge_to_local_velocity,
    hinge_to_rotation,
    local_to_hinge_effort,
    local_to_hinge_velocity,
    rotation_to_hinge,
)
from utils.rotations import quat_rotate_inverse


class UniLabPhysics(SceneState):
    def __init__(self, task, skill):
        super().__init__(task, skill)
        # Preserve the 30 Hz task clock and subdivide the contact solve.
        self.substeps *= 2
        self.physics_dt /= 2
        self._assets = TemporaryDirectory(prefix="physicsfc-unilab-")
        self._body_order = self.body_names + (["soccer_ball"] if self.ball else [])
        self.control = torch.zeros_like(self.joint_pos)
        indices = {joint.name: i for i, joint in enumerate(self.joints)}
        self._triples = torch.tensor([
            [indices[joint.attrib["name"]] for joint in node.findall("joint")]
            for node in self.character.iter("body") if len(node.findall("joint")) == 3
        ], dtype=torch.long, device=self.device)
        self._hinge_angles = torch.zeros((self.num_envs, len(self._triples), 3), device=self.device)
        self.model_file = str(Path(self._assets.name) / "soccer.xml")
        self._write_model(task)
        self.backend = create_backend(
            "mujoco", SceneCfg(model_file=self.model_file), self.num_envs, self.physics_dt,
            body_state_required=True, tracked_body_names=self._body_order,
        )
        try:
            self.backend.materialize()
            names = [joint.name for joint in self.joints]
            if tuple(names) != self.backend.get_actuator_joint_names():
                raise ValueError("MuJoCo actuator order differs from the original PhysicsFC action order")
            self._joint_q = self.backend.get_joint_state_qpos_indices(names).tolist()
            self._joint_v = self.backend.get_joint_state_qvel_indices(names).tolist()
            self._root_layouts = {0: self.backend.get_root_state_layout(self.body_names[0])}
            if self.ball:
                self._root_layouts[self.ball.slot] = self.backend.get_root_state_layout("soccer_ball")
            fields = ("pos", "quat", "linvel", "angvel")
            self._kinematic_sensors = {
                field: [f"track_{field}_w_{name}" for name in self._body_order] for field in fields
            }
            self._contact_sensors = [f"contact_{name}" for name in self._body_order]
            sensors = tuple(name for group in self._kinematic_sensors.values() for name in group)
            self.io = self.backend.bind_host_bridge_io(TensorIOSpec(
                state_fields=("qpos", "qvel"), sensor_names=sensors + tuple(self._contact_sensors),
                device=self.device,
            ))
            rows = torch.arange(self.num_envs, device=self.device)
            ball_damping = self._ball_damping_payload() if self.ball else None
            self._write_state(rows, randomization=ball_damping)
            self.refresh()
        except BaseException:
            self.close()
            raise

    def _write_model(self, task):
        compiler = self.xml.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(self.xml, "compiler")
        compiler.set("meshdir", str(self.asset.resolve().parent))
        # MuJoCo expects positive scale on imported OBJ meshes. Mirror vertices and
        # reverse the face winding for the original left shoe.
        for mesh in self.xml.findall("./asset/mesh"):
            scale = mesh.get("scale", "1 1 1").split()
            if scale == ["1", "-1", "1"]:
                lines = (self.asset.parent / mesh.get("file")).read_text().splitlines()
                mirrored = []
                for line in lines:
                    parts = line.split()
                    if parts and parts[0] in ("v", "vn"):
                        parts[2] = str(-float(parts[2]))
                    if parts and parts[0] == "f":
                        parts[1:] = reversed(parts[1:])
                    mirrored.append(" ".join(parts))
                target = Path(self._assets.name) / "left_shoe.obj"
                target.write_text("\n".join(mirrored) + "\n")
                mesh.set("file", str(target))
                mesh.set("scale", "1 1 1")

        self.xml.find("option").set("integrator", "implicit")
        world = self.xml.find("worldbody")
        for geom in world.findall("geom"):
            world.remove(geom)
        plane = task.cfg["env"]["plane"]
        ET.SubElement(
            world, "geom", name="floor", type="plane", size="100 100 .2",
            friction=f'{plane["dynamicFriction"]} 0.005 0.0001', condim="3", rgba=".19 .28 .22 1",
        )
        self.character.set("pos", "0 0 0.89")
        if task._get_humanoid_collision_filter() > 0:
            # Character geoms collide with the floor and ball (type 1).
            for geom in self.character.iter("geom"):
                geom.set("contype", "2")
                geom.set("conaffinity", "1")
        actuators = self.xml.find("actuator")
        actuators.clear()
        joints = {element.attrib["name"]: element for element in self.character.iter("joint")}
        for joint in self.joints:
            joints[joint.name].set("stiffness", "0")
            joints[joint.name].set("damping", "0")
            common = dict(name=joint.name, joint=joint.name, forcelimited="true",
                          forcerange=f"{-joint.motor_effort} {joint.motor_effort}")
            if task._pd_control:
                ET.SubElement(actuators, "position", **common, kp=str(joint.stiffness), kv=str(joint.damping))
            else:
                ET.SubElement(actuators, "motor", **common, ctrllimited="false", gear="1")
        if self.ball:
            ball = ET.SubElement(world, "body", name="soccer_ball", pos=f"0 0 {self.ball.radius}")
            ET.SubElement(ball, "freejoint", name="soccer_ball_free")
            ET.SubElement(
                ball, "geom", name="soccer_ball", type="sphere", size=str(self.ball.radius), mass=str(self.ball.mass),
                rgba=".94 .9 .76 1",
            )
            self._write_ball_contacts()
        sensors = self.xml.find("sensor")
        if sensors is None:
            sensors = ET.SubElement(self.xml, "sensor")
        for name in self._body_order:
            # body2 receives the MuJoCo contact force in world coordinates.
            ET.SubElement(sensors, "contact", name=f"contact_{name}", body2=name, data="force", reduce="netforce")
        ET.ElementTree(self.xml).write(self.model_file)

    def _write_ball_contacts(self):
        # Match the normal bounce using MuJoCo's direct spring and damper. A
        # constant impedance avoids a stiffness jump as the ball penetrates.
        # 15000 keeps the spring resolved at the 240 Hz physics step.
        stiffness = 15000
        log_restitution = log(self.ball.restitution)
        damping = -2 * sqrt(stiffness) * log_restitution / hypot(pi, log_restitution)
        # Use a separate tangential reference so an elastic ball still rolls
        # when it hits the floor or a moving foot.
        self.xml.find("option").set("cone", "elliptic")
        contacts = self.xml.find("contact")
        if contacts is None:
            contacts = ET.SubElement(self.xml, "contact")
        friction = self.ball.friction
        surfaces = ["floor", *(geom.attrib["name"] for geom in self.character.iter("geom"))]
        for surface in surfaces:
            ET.SubElement(
                contacts, "pair", geom1=surface, geom2="soccer_ball", condim="6",
                friction=f"{friction} {friction} 0.005 0.005 0.005",
                solimp="0.95 0.95 0.001", solref=f"{-stiffness} {-damping}", solreffriction="0.015 1",
            )

    def _ball_damping_payload(self):
        ball = self.ball
        dofs = self._root_layouts[ball.slot].qvel_indices
        defaults = self.backend.get_reset_term_default(RESET_TERM_DOF_DAMPING)
        damping = torch.tensor(defaults, device=self.device, dtype=torch.float32)
        damping = damping.expand(self.num_envs, -1).clone()
        # PhysX damps velocities at rates in s^-1. MuJoCo damps generalized
        # forces, so translation scales by mass and spin by sphere inertia.
        inertia = 0.4 * ball.mass * ball.radius ** 2
        damping[:, dofs[:3]] = ball.mass * ball.linear_damping
        damping[:, dofs[3:]] = inertia * ball.angular_damping
        return TensorResetRandomizationPayload(dof_damping=damping)

    def refresh(self):
        data = self.io.read_state_sensors()
        self.joint_pos.copy_(data["qpos"][:, self._joint_q])
        self.joint_vel.copy_(data["qvel"][:, self._joint_v])
        self._hinge_angles.copy_(self.joint_pos[:, self._triples])
        self.joint_pos[:, self._triples] = hinge_to_rotation(self._hinge_angles)
        self.joint_vel[:, self._triples] = hinge_to_local_velocity(
            self._hinge_angles, self.joint_vel[:, self._triples],
        )
        count = len(self.body_names)
        for field, target in (
            ("pos", slice(0, 3)), ("quat", slice(3, 7)), ("linvel", slice(7, 10)), ("angvel", slice(10, 13)),
        ):
            values = torch.stack([data[name] for name in self._kinematic_sensors[field]], dim=1)
            if field == "quat":
                values = wxyz_to_xyzw(values)
            self.bodies[..., target].copy_(values[:, :count])
            self.roots[:, 0, target].copy_(values[:, 0])
            if self.ball:
                self.roots[:, self.ball.slot, target].copy_(values[:, -1])
        self.contact_forces.copy_(torch.stack([data[name] for name in self._contact_sensors[:count]], dim=1))
        if self.ball:
            self.ball_contact_forces.copy_(data[self._contact_sensors[-1]])

    def _write_state(self, rows, *, slot=None, joints=False, randomization=None):
        if rows.numel() == 0:
            return
        data = self.io.read_state_sensors()
        qpos, qvel = data["qpos"][rows], data["qvel"][rows]
        slots = self._root_layouts.items() if slot is None and not joints else ()
        if slot is not None:
            slots = ((slot, self._root_layouts[slot]),)
        for index, layout in slots:
            state = self.roots[rows, index]
            qpos[:, layout.qpos_indices] = torch.cat((state[:, :3], xyzw_to_wxyz(state[:, 3:7])), dim=-1)
            av = quat_rotate_inverse(state[:, 3:7], state[:, 10:13])
            qvel[:, layout.qvel_indices] = torch.cat((state[:, 7:10], av), dim=-1)
        if joints:
            angles, velocities = self.joint_pos[rows], self.joint_vel[rows]
            hinge_angles = rotation_to_hinge(angles[:, self._triples])
            angles[:, self._triples] = hinge_angles
            velocities[:, self._triples] = local_to_hinge_velocity(hinge_angles, velocities[:, self._triples])
            qpos[:, self._joint_q] = angles
            qvel[:, self._joint_v] = velocities
        self.io.apply_reset(rows.contiguous(), qpos, qvel, randomization)

    def write_actor_roots(self, actor_ids):
        for slot in self._root_layouts:
            self._write_state(self.actor_rows(actor_ids, slot), slot=slot)

    def write_joints(self, env_ids):
        self._write_state(env_ids, joints=True)

    def set_position_target(self, targets):
        self.control.copy_(targets)
        self.control[:, self._triples] = rotation_to_hinge(targets[:, self._triples])

    def set_effort_target(self, efforts):
        self.control.copy_(efforts)
        self.control[:, self._triples] = local_to_hinge_effort(self._hinge_angles, efforts[:, self._triples])

    def step(self, intervals):
        self.io.write_control(self.control)
        self.io.step(intervals * self.substeps)

    def close(self):
        self.backend.cleanup_scene_assets()
        self._assets.cleanup()


@dataclass
class PhysicsFCConfig(EnvCfg):
    skill: str = "llc"
    motion: str = ""
    device: str = "cpu"
    sti_file: str | None = None


class PhysicsFCEnv(TorchEnv):
    def __init__(self, cfg, num_envs, backend_type):
        task_cfg = load_task_config(cfg.skill, num_envs, cfg.motion, cfg.sti_file)
        self.task = make_task(cfg.skill, task_cfg, cfg.device, partial(UniLabPhysics, skill=cfg.skill))
        cfg.sim_dt = self.task.physics.physics_dt
        cfg.ctrl_dt = self.task.dt
        cfg.scene = SceneCfg(model_file=self.task.physics.model_file)
        super().__init__(cfg, self.task.physics.backend, num_envs, device=self.task.device)
        # CALM/HRL bootstrap on the terminal observation and reset selected rows at
        # the learner boundary, including after an HRL action spans several LLC steps.
        self.set_autoreset(False)

    @property
    def obs_groups_spec(self):
        return {"policy": self.task.num_obs}

    @property
    def action_space(self):
        return gym.spaces.Box(-1.0, 1.0, (self.task.num_actions,), dtype=np.float32)

    def reset(self, env_ids=None):
        self.task.reset(env_ids)
        if self._state is not None:
            if env_ids is None:
                self._state.info["steps"].zero_()
            else:
                self._state.info["steps"][env_ids] = 0
        return {"policy": self.task.obs_buf.clone()}, {}

    def apply_action(self, actions, state):
        self.task.pre_physics_step(actions)
        return self.task.physics.control

    def update_state(self, state):
        self.task.post_physics_step()
        terminated = self.task._terminate_buf.bool()
        return state.replace(
            obs={"policy": self.task.obs_buf.clone()}, reward=self.task.rew_buf.clone(),
            terminated=terminated, truncated=self.task.reset_buf.bool() & ~terminated,
            info={**state.info, "amp_obs": self.task.extras["amp_obs"].clone()},
        )

    def advance_physics(self, ctrl):
        self.task.physics.io.write_control(ctrl)
        return self.task.physics.io.step(self.cfg.sim_substeps)

    def close(self):
        try:
            super().close()
        finally:
            self.task.physics._assets.cleanup()


for _skill in SKILLS:
    _name = f"physicsfc_{_skill}"
    registry.register_env_config(_name, partial(PhysicsFCConfig, skill=_skill))
    registry.register_env(_name, PhysicsFCEnv, "mujoco")
