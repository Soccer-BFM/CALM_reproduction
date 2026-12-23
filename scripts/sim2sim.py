"""Play a CALM checkpoint or ONNX bundle in a standalone MuJoCo process."""

import argparse
import time
from contextlib import nullcontext
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from calm_isaaclab.algorithms.playback import SCENE_TASK_SIZES, Playback, write_trace
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.embodiments.digital_human.state import pd_action_parameters, policy_observation


class Humanoid:
    def __init__(self, source, links, env, sim):
        self.env = env
        self.step_dt = env["controlFrequencyInv"] / 60
        physics_dt = 1 / (60 * sim["substeps"])
        self.decimation = round(self.step_dt / physics_dt)
        xml = ET.parse(source).getroot()
        xml.remove(xml.find("actuator"))
        xml.find("./worldbody/geom[@name='floor']").attrib.pop("material", None)
        option = xml.find("option")
        option.set("timestep", str(physics_dt))
        option.set("integrator", "implicitfast")
        root = xml.find("./worldbody/body")
        root.set("pos", "0 0 0.89")
        bodies = {body.get("name"): body for body in xml.iter("body")}
        for link in links:
            body = bodies[link.name]
            joints = body.findall("joint")
            if len(joints) == 3:
                for joint in joints:
                    body.remove(joint)
                # A single spherical joint preserves CALM's rotation-vector kinematics.
                body.insert(0, ET.Element("joint", name=link.name + "_ball", type="ball", limited="false", stiffness="0"))
            elif joints:
                joints[0].set("stiffness", "0")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.bodies = [self.model.body(link.name).id for link in links]
        self.root_pos = int(self.model.joint("root").qposadr[0])
        self.root_vel = int(self.model.joint("root").dofadr[0])
        self.groups = []
        self.joints = tuple(joint for link in links for joint in link.joints)
        offset = 0
        for link in links:
            group = link.joints
            if group:
                joint = self.model.joint(link.name + "_ball" if len(group) == 3 else group[0].name)
                position, velocity = int(joint.qposadr[0]), int(joint.dofadr[0])
                self.groups.append((slice(offset, offset + len(group)), position, velocity, len(group) == 3))
                self.model.dof_armature[velocity:velocity + len(group)] = [axis.armature for axis in group]
                self.model.dof_damping[velocity:velocity + len(group)] = [axis.damping for axis in group]
                offset += len(group)
        self.offset, self.scale = (value.numpy() for value in pd_action_parameters(links, "cpu"))
        self.kp = np.array([joint.stiffness for joint in self.joints])
        self.kd = np.array([joint.damping for joint in self.joints])
        self.effort = np.array([joint.motor_effort for joint in self.joints])
        self.episode_steps = 0

    def reset(self, motion=None):
        mujoco.mj_resetData(self.model, self.data)
        self.episode_steps = 0
        if motion is not None:
            pose = motion.root_pose[0].numpy()
            rotation = Rotation.from_quat(pose[3:])
            self.data.qpos[self.root_pos:self.root_pos + 7] = np.r_[pose[:3], rotation.as_quat(scalar_first=True)]
            mujoco.mj_forward(self.model, self.data)
            linear, angular = np.split(motion.root_velocity[0].numpy(), 2)
            root_offset = self.data.xipos[self.bodies[0]] - self.data.xpos[self.bodies[0]]
            self.data.qvel[self.root_vel:self.root_vel + 6] = np.r_[linear - np.cross(angular, root_offset), rotation.inv().apply(angular)]
            for ids, pos, vel, ball in self.groups:
                q = motion.joint_position[0, ids].numpy()
                if ball:
                    self.data.qpos[pos:pos + 4] = Rotation.from_rotvec(q).as_quat(scalar_first=True)
                else:
                    self.data.qpos[pos] = q[0]
                self.data.qvel[vel:vel + q.size] = motion.joint_velocity[0, ids].numpy()
        mujoco.mj_forward(self.model, self.data)

    def observe(self):
        positions = self.data.xpos[self.bodies]
        rotations = self.data.xquat[self.bodies][:, [1, 2, 3, 0]]
        pose = torch.from_numpy(np.concatenate((positions, rotations), axis=-1)).float()[None]
        com_velocity = np.empty((len(self.bodies), 6))
        for index, body in enumerate(self.bodies):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, com_velocity[index], 0)
        velocity = torch.from_numpy(com_velocity[:, [3, 4, 5, 0, 1, 2]]).float()[None]
        joints = np.empty(len(self.joints), dtype=np.float32)
        for ids, pos, _, ball in self.groups:
            if ball:
                joints[ids] = Rotation.from_quat(self.data.qpos[pos:pos + 4], scalar_first=True).as_rotvec()
            else:
                joints[ids] = self.data.qpos[pos]
        obs = policy_observation(pose, velocity, self.env["localRootObs"], self.env.get("rootHeightObs", True))
        return pose, joints[None], obs

    def step(self, target):
        target_quat = {
            pos: Rotation.from_rotvec(target[ids]).as_quat(scalar_first=True)
            for ids, pos, _, ball in self.groups if ball
        }
        error = np.zeros(len(self.joints), dtype=np.float64)
        for _ in range(self.decimation):
            for ids, pos, vel, ball in self.groups:
                if ball:
                    mujoco.mju_subQuat(error[ids], target_quat[pos], self.data.qpos[pos:pos + 4])
                else:
                    error[ids] = target[ids] - self.data.qpos[pos]
                velocity_ids = slice(vel, vel + error[ids].size)
                damping = self.kd[ids] * self.data.qvel[velocity_ids]
                desired = self.kp[ids] * error[ids] - damping
                # Model damping takes part in the implicit integration.
                self.data.qfrc_applied[velocity_ids] = np.clip(desired, -self.effort[ids], self.effort[ids]) + damping
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("MuJoCo playback produced a nonfinite state.")
        self.episode_steps += 1

    def done(self):
        if self.episode_steps >= self.env["episodeLength"] - 1:
            return True
        if not self.env["enableEarlyTermination"] or self.episode_steps < 2:
            return False
        forbidden = {
            body for body in self.bodies
            if self.model.body(body).name not in self.env["contactBodies"]
        }
        low = {
            body for body in forbidden
            if self.data.xpos[body, 2] < max(
                self.env["terminationHeight"], {"head": 0.3, "left_lower_arm": 0.32}.get(self.model.body(body).name, 0.0)
            )
        }
        if not low:
            return False
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            bodies = {int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2])}
            if bodies & forbidden:
                mujoco.mj_contactForce(self.model, self.data, index, force)
                if np.linalg.norm(force[:3]) > 0.1:
                    return True
        return False


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=project / "playback/pretrained.yaml")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--onnx-bundle", type=Path, help="Directory exported by scripts/export_onnx.py.")
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")

    profile = yaml.safe_load(args.profile.read_text(encoding="utf-8"))
    if args.hierarchical and profile.get("task") in SCENE_TASK_SIZES:
        parser.error("Run Block and Strike task scenes with scripts/play.py.")
    config = yaml.safe_load((args.profile.parent / profile["humanoid"]).read_text(encoding="utf-8"))
    env = config["env"]
    source = project / env["asset"]["assetRoot"] / env["asset"]["assetFileName"]
    links = load_links(source)
    human = Humanoid(source, links, env, config["sim"])
    policy = Playback(args.profile, links, device="cpu", control_dt=human.step_dt,
                      hierarchical=args.hierarchical, checkpoint=args.checkpoint, onnx_bundle=args.onnx_bundle)
    policy.reset(1)
    human.reset(policy.motion_state(1))
    done = torch.zeros(1, dtype=torch.bool)
    endings = 0
    policy_fields = ("body_pose", "joint_pos", "observation", "latent", "action", "target")
    frames = {name: [] for name in policy_fields}
    if args.trace:
        frames["done"] = []
        if policy.hierarchical:
            frames["hlc_updated"] = []

    viewer_context = nullcontext()
    if args.viewer:
        from mujoco.viewer import launch_passive

        viewer_context = launch_passive(human.model, human.data)
    completed = 0
    with viewer_context as viewer:
        for _ in range(args.steps):
            if viewer is not None and not viewer.is_running():
                break
            start = time.monotonic()
            pose, joints, observation = human.observe()
            action = policy.action(observation, pose[:, 0, 3:], done, root_position=pose[:, 0, :3])
            if policy.onnx is None:
                target = human.offset + human.scale * action[0].numpy()
            else:
                target = policy.onnx.pd_target(action[0].numpy())
            if not np.isfinite(target).all():
                raise RuntimeError("MuJoCo playback produced a nonfinite action.")
            if args.trace:
                values = (pose.numpy(), joints, observation.numpy(), policy.latent.numpy(), action.numpy(), target[None])
                for name, value in zip(policy_fields, values, strict=True):
                    frames[name].append(value.copy())
                if policy.hierarchical:
                    frames["hlc_updated"].append(policy.hlc_updated.numpy().copy())
            human.step(target)
            completed += 1
            done[0] = human.done()
            if args.trace:
                frames["done"].append(done.numpy().copy())
            if done[0]:
                endings += 1
                human.reset()
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0.0, human.step_dt - (time.monotonic() - start)))

    if args.trace and frames["action"]:
        write_trace(args.trace, frames)
    backend = "ONNX Runtime" if args.onnx_bundle else "PyTorch"
    print(f"MuJoCo policy playback ({backend}) · {completed} control steps · {endings} episode endings")


if __name__ == "__main__":
    main()
