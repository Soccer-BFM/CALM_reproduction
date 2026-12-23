"""Author the existing CALM humanoid as an OpenUSD articulation for OvPhysX."""

import math
from dataclasses import MISSING, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from isaaclab.sim import SpawnerCfg
from isaaclab.sim.utils import clone, get_current_stage
from isaaclab.utils import configclass
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade


@dataclass(frozen=True)
class Joint:
    name: str
    axis: tuple[float, ...]
    limits_deg: tuple[float, ...]
    stiffness: float
    damping: float
    armature: float
    motor_effort: float


@dataclass(frozen=True)
class Link:
    name: str
    parent: str | None
    offset: tuple[float, ...]
    joints: tuple[Joint, ...]
    geometries: tuple[dict[str, str], ...]

    @property
    def backend_dof_names(self) -> tuple[str, ...]:
        if len(self.joints) == 3:
            # The OvPhysX tensor view exposes angular D6 DOFs in X/Y/Z order.
            return tuple(f"{self.name}_joint:{axis}" for axis in range(3))
        return tuple(joint.name for joint in self.joints)


def _values(text: str) -> tuple[float, ...]:
    return tuple(float(value) for value in text.split())


def load_links(path: Path) -> tuple[Link, ...]:
    """Read CALM's authored body and joint order, including inherited MJCF defaults."""
    model = ET.parse(path).getroot()
    defaults = model.find("./default/default[@class='body']")
    efforts = {motor.attrib["joint"]: float(motor.attrib["gear"]) for motor in model.findall("./actuator/motor")}
    root = model.find("./worldbody/body")
    if defaults is None or root is None or root.find("freejoint") is None:
        raise ValueError(f"Expected the CALM floating-base MJCF layout in {path}.")

    joint_defaults = defaults.find("joint").attrib
    geometry_defaults = defaults.find("geom").attrib
    links = []

    def add_link(body: ET.Element, parent: str | None):
        name = body.attrib["name"]
        joints = []
        for node in body.findall("joint"):
            attrs = joint_defaults | node.attrib
            if attrs["type"] != "hinge" or _values(attrs.get("pos", "0 0 0")) != (0.0, 0.0, 0.0):
                raise ValueError(f"Joint {attrs['name']} must be a hinge at the body origin.")
            joints.append(
                Joint(
                    name=attrs["name"], axis=_values(attrs["axis"]), limits_deg=_values(attrs["range"]),
                    stiffness=float(attrs["stiffness"]), damping=float(attrs["damping"]),
                    armature=float(attrs["armature"]), motor_effort=efforts[attrs["name"]],
                )
            )
        axes = [joint.axis for joint in joints]
        if axes not in ([], [(0.0, 1.0, 0.0)], [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]):
            raise ValueError(f"Unsupported joint axes on {name}: {axes}")
        offset = _values(body.get("pos", "0 0 0")) if parent else (0.0, 0.0, 0.0)
        geometries = tuple(geometry_defaults | node.attrib for node in body.findall("geom"))
        links.append(Link(name, parent, offset, tuple(joints), geometries))
        for child in body.findall("body"):
            add_link(child, name)

    add_link(root, None)
    return tuple(links)


def _bind_material(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def _spawn_geometry(stage, path, attrs, material, contact_offset, rest_offset):
    size = _values(attrs["size"])
    position = Gf.Vec3d(*_values(attrs.get("pos", "0 0 0")))
    kind = attrs["type"]
    if kind == "sphere":
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(size[0])
    elif kind == "box":
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.0)
        shape.AddScaleOp().Set(Gf.Vec3d(*size))
    elif kind in ("capsule", "cylinder"):
        endpoints = _values(attrs["fromto"])
        start, end = Gf.Vec3d(*endpoints[:3]), Gf.Vec3d(*endpoints[3:])
        axis = end - start
        position = (start + end) * 0.5
        schema = UsdGeom.Capsule if kind == "capsule" else UsdGeom.Cylinder
        shape = schema.Define(stage, path)
        shape.CreateAxisAttr("Z")
        shape.CreateRadiusAttr(size[0])
        shape.CreateHeightAttr(axis.GetLength())
        shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0, 0, 1), axis).GetQuat())
    else:
        raise ValueError(f"Unsupported CALM geometry {kind} at {path}.")

    # Translation precedes scale/orientation in USD's transform op order.
    translation = shape.AddTranslateOp()
    translation.Set(position)
    shape.SetXformOpOrder([translation, *shape.GetOrderedXformOps()[:-1]])
    shape.CreateDisplayColorAttr([(0.54, 0.85, 0.2)])
    prim = shape.GetPrim()
    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(float(attrs["density"]))
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(contact_offset)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(rest_offset)
    _bind_material(prim, material)


def _spawn_joint(stage, path, link, body_paths, pd_control):
    count = len(link.joints)
    if count == 0:
        joint = UsdPhysics.FixedJoint.Define(stage, path.AppendChild(f"{link.name}_joint"))
    elif count == 1:
        info = link.joints[0]
        joint = UsdPhysics.RevoluteJoint.Define(stage, path.AppendChild(info.name))
        joint.CreateAxisAttr("Y")
        joint.CreateLowerLimitAttr(info.limits_deg[0])
        joint.CreateUpperLimitAttr(info.limits_deg[1])
        _spawn_drive(joint.GetPrim(), "angular", info, pd_control)
    else:
        joint = UsdPhysics.Joint.Define(stage, path.AppendChild(f"{link.name}_joint"))
        for axis in ("transX", "transY", "transZ"):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(1.0)
            limit.CreateHighAttr(-1.0)
        for axis, info in zip(("rotX", "rotY", "rotZ"), link.joints, strict=True):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(info.limits_deg[0])
            limit.CreateHighAttr(info.limits_deg[1])
            _spawn_drive(joint.GetPrim(), axis, info, pd_control)
    joint.GetPrim().SetCustomDataByKey("calmJointNames", ",".join(info.name for info in link.joints))
    joint.CreateBody0Rel().SetTargets([body_paths[link.parent]])
    joint.CreateBody1Rel().SetTargets([body_paths[link.name]])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*link.offset))
    joint.CreateCollisionEnabledAttr(False)


def _spawn_drive(prim, axis, info, pd_control):
    # OvPhysX creates implicit drives from USD. DriveAPI angular gains are per degree.
    drive = UsdPhysics.DriveAPI.Apply(prim, axis)
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(math.radians(info.stiffness) if pd_control else 0.0)
    drive.CreateDampingAttr(math.radians(info.damping) if pd_control else 0.0)
    drive.CreateMaxForceAttr(info.motor_effort)


@clone
def spawn_humanoid(prim_path, cfg, translation=None, orientation=None):
    """Spawn the MJCF transforms, colliders and joints in the current Lab stage."""
    stage = get_current_stage()
    path = Sdf.Path(prim_path)
    model = UsdGeom.Xform.Define(stage, path)
    if translation is not None:
        model.AddTranslateOp().Set(Gf.Vec3d(*translation))
    if orientation is not None:
        model.AddOrientOp().Set(Gf.Quatf(orientation[3], Gf.Vec3f(*orientation[:3])))
    material = UsdShade.Material.Define(stage, path.AppendChild("PhysicsMaterial"))
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(1.0)
    physics_material.CreateDynamicFrictionAttr(1.0)
    physics_material.CreateRestitutionAttr(0.0)
    joints_path = path.AppendChild("Joints")
    UsdGeom.Scope.Define(stage, joints_path)
    body_paths = {}
    body_positions = {}
    for link in load_links(cfg.mjcf_path):
        body_path = path.AppendChild(link.name)
        body_paths[link.name] = body_path
        pos = body_positions.get(link.parent, Gf.Vec3d(0.0)) + Gf.Vec3d(*link.offset)
        body_positions[link.name] = pos
        body = UsdGeom.Xform.Define(stage, body_path)
        body.AddTranslateOp().Set(pos)
        body_prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        if link.parent is None:
            # Pin the floating articulation root to the source pelvis. The container
            # form lets the PhysX graph heuristic select a different root link.
            UsdPhysics.ArticulationRootAPI.Apply(body_prim)
            body_prim.AddAppliedSchema("PhysxArticulationAPI")
            body_prim.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(True)
            body_prim.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(
                cfg.position_iterations
            )
            body_prim.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(
                cfg.velocity_iterations
            )
        body_prim.AddAppliedSchema("PhysxRigidBodyAPI")
        body_prim.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.01)
        body_prim.CreateAttribute("physxRigidBody:maxAngularVelocity", Sdf.ValueTypeNames.Float).Set(math.degrees(100))
        body_prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(
            cfg.max_depenetration_velocity
        )
        for attrs in link.geometries:
            _spawn_geometry(stage, body_path.AppendChild(attrs["name"]), attrs, material, cfg.contact_offset, cfg.rest_offset)
        if link.parent is not None:
            _spawn_joint(stage, joints_path, link, body_paths, cfg.pd_control)
    return model.GetPrim()


@configclass
class CalmHumanoidSpawnerCfg(SpawnerCfg):
    func = spawn_humanoid
    mjcf_path: Path = MISSING
    activate_contact_sensors: bool = True
    pd_control: bool = True
    contact_offset: float = 0.02
    rest_offset: float = 0.0
    max_depenetration_velocity: float = 10.0
    position_iterations: int = 4
    velocity_iterations: int = 0
