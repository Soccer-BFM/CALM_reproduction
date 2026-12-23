"""Spawn CALM's existing URDF projectile boxes in OvPhysX scenes."""

from math import degrees
from xml.etree import ElementTree

from isaaclab import sim as sim_utils
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg


def projectile_spawner(asset, density, collision_props):
    source = ElementTree.parse(asset)
    box = source.find("./link/collision/geometry/box")
    color = source.find("./link/visual/material/color")
    return sim_utils.CuboidCfg(
        size=tuple(map(float, box.attrib["size"].split())),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(map(float, color.attrib["rgba"].split()[:3]))),
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(linear_damping=0.01, angular_damping=0.01, max_angular_velocity=degrees(100.0)),
        ],
        collision_props=collision_props,
        mass_props=[sim_utils.MassCfg(density=density)],
    )
