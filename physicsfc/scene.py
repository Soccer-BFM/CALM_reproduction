"""State layout shared by the original PhysicsFC task logic and modern simulators."""

from dataclasses import dataclass
from math import pi
from pathlib import Path
from xml.etree import ElementTree as ET

import torch


@dataclass(frozen=True)
class Joint:
    name: str
    axis: str
    limits_deg: tuple[float, float]
    stiffness: float
    damping: float
    armature: float
    motor_effort: float


@dataclass(frozen=True)
class Ball:
    slot: int
    mass: float
    friction: float
    restitution: float
    linear_damping: float
    angular_damping: float
    radius: float = 0.11


# Slot order matches the pre-existing skill observation and reset functions.
_SCENES = {
    "llc": (1, None),
    "move": (1, None),
    "dribble": (5, Ball(3, 5.575, 0.5, 1.0, 0.2, 0.5)),
    "trap": (5, Ball(3, 0.45, 0.2, 0.8, 0.1, 0.05)),
    "kick": (3, Ball(1, 5.575, 0.2, 0.8, 0.1, 0.05)),
}


class SceneState:
    """Persistent, environment-local state using PhysicsFC's XYZW convention."""

    def __init__(self, task, skill):
        env = task.cfg["env"]
        asset = env["asset"]
        self.asset = Path(asset["assetRoot"]) / asset["assetFileName"]
        self.xml = ET.parse(self.asset).getroot()
        worldbody = self.xml.find("worldbody")
        self.character = next(body for body in worldbody.findall("body") if body.find("freejoint") is not None)
        self.body_names = [body.attrib["name"] for body in self.character.iter("body")]
        self.joints = self._read_joints()
        self.ball = _SCENES[skill][1]
        num_actors = _SCENES[skill][0]
        self.num_envs = task.num_envs
        self.device = torch.device(task.device)
        self.substeps = task.cfg.get("sim", {}).get("substeps", 1)
        self.physics_dt = task.sim_params.dt / self.substeps
        self.roots = torch.zeros((self.num_envs, num_actors, 13), device=self.device)
        self.roots[..., 6] = 1.0
        self.roots[:, 0, 2] = 0.89
        if self.ball:
            self.roots[:, self.ball.slot, 2] = self.ball.radius
        self.bodies = torch.zeros((self.num_envs, len(self.body_names), 13), device=self.device)
        self.joint_pos = torch.zeros((self.num_envs, len(self.joints)), device=self.device)
        self.joint_vel = torch.zeros_like(self.joint_pos)
        self.contact_forces = torch.zeros_like(self.bodies[..., :3])
        self.ball_contact_forces = torch.zeros_like(self.roots[:, 0, :3])

    def _read_joints(self):
        defaults = self.xml.find("./default/default[@class='body']/joint").attrib
        gear = {node.get("joint"): float(node.get("gear")) for node in self.xml.findall("./actuator/motor")}
        angles = self.xml.find("compiler")
        radians = angles is not None and angles.get("angle") == "radian"
        joints = []
        for node in self.character.iter("joint"):
            settings = defaults | node.attrib
            limits = tuple(float(value) for value in settings["range"].split())
            if radians:
                limits = tuple(value * 180.0 / pi for value in limits)
            joints.append(Joint(
                node.attrib["name"], node.attrib["axis"], limits,
                float(settings["stiffness"]), float(settings["damping"]),
                float(settings["armature"]), gear[node.attrib["name"]],
            ))
        return joints

    def actor_rows(self, actor_ids, slot):
        width = self.roots.shape[1]
        return actor_ids[actor_ids.remainder(width) == slot].long() // width


def xyzw_to_wxyz(value):
    return value[..., (3, 0, 1, 2)]


def wxyz_to_xyzw(value):
    return value[..., (1, 2, 3, 0)]
