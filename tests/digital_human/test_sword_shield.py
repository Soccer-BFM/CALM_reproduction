"""Exercise the original attachment geometry and contact forces in OvPhysX."""

import math
from pathlib import Path

import torch
from isaaclab import sim as sim_utils
from isaaclab.app.sim_launcher import launch_simulation
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from pxr import UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, HumanoidSceneCfg, make_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[2]


@configclass
class ContactSceneCfg(HumanoidSceneCfg):
    probe = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Probe",
        spawn=sim_utils.SphereCfg(
            radius=0.1,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(), PhysxRigidBodyCfg(disable_gravity=True)],
            mass_props=sim_utils.MassCfg(mass=1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 2.0)),
    )
    shield_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Humanoid/shield",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Probe"],
    )


def test_sword_shield_physics_in_batched_direct_env():
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    source = PROJECT / "calm/data/cfg/humanoid_calm_sword_shield_getup.yaml"
    cfg = make_humanoid_cfg(PROJECT, source, settings, num_envs=4)
    cfg.scene = ContactSceneCfg(**vars(cfg.scene))
    cfg.early_termination = False
    links = {link.name: link for link in load_links(cfg.scene.humanoid.spawn.mjcf_path)}

    with launch_simulation(cfg):
        env = HumanoidEnv(cfg, settings)
        try:
            env.reset()
            _check_attachment_properties(env)
            state = env.state.read()
            root_pose = state.root_pose.clone()
            joints = state.joint_position.clone()
            ids = torch.arange(env.num_envs, device=env.device)

            # Start just above the plane with each attachment below the rest of its articulation.
            root_pose[:, 2] = root_pose.new_tensor([0.285, 0.869, 2.0, 2.0])
            rotations = Rotation.from_euler("yx", [[75, 75], [-30, -105]], degrees=True)
            root_pose[:2, 3:] = root_pose.new_tensor(rotations.as_quat())
            joints[0, env.state.dof_names.index("right_hand_y")] = 1.4
            joints[1, env.state.dof_names.index("left_shoulder_x")] = math.pi / 2
            joints[1, env.state.dof_names.index("left_elbow")] = math.radians(-100)
            env.state.write(ids, root_pose, state.root_velocity, joints, state.joint_velocity)
            shield_index = env.state.body_names.index("shield")
            shield = env.state.read().body_pose[2, shield_index]
            probe = env.scene["probe"]
            probe_pose = probe.data.root_link_pose_w.torch[2:3].clone()
            probe_pose[0, :3] = shield[:3] + env.scene.env_origins[2] + shield.new_tensor([0.0, 0.15, 0.0])
            # Place the probe from another clone at the same world coordinates.
            probe.write_root_link_pose_to_sim_index(root_pose=probe_pose.repeat(2, 1), env_ids=ids[2:])
            approach = root_pose.new_tensor([[0.0, -0.7, 0.0, 0.0, 0.0, 0.0]])
            probe.write_root_com_velocity_to_sim_index(root_velocity=approach, env_ids=ids[2:3])
            env.sim.forward()

            actions = (joints - env.pd_offset) / env.pd_scale
            sword_index = env.contact.body_names.index("sword")
            shield_sensor_index = env.contact.body_names.index("shield")
            upward_force = root_pose.new_zeros(2)
            probe_force = root_pose.new_zeros(4)
            for _ in range(6):
                observations, _, _, _, _ = env.step(actions)
                assert torch.isfinite(observations["policy"]).all()
                contacts = env.contact.data.net_forces_w.torch
                upward = contacts[[0, 1], [sword_index, shield_sensor_index], 2]
                upward_force = torch.maximum(upward_force, upward)
                pair_force = env.scene["shield_contact"].data.force_matrix_w.torch[:, 0, 0]
                probe_force = torch.maximum(probe_force, pair_force.norm(dim=-1))
                poses = env.state.read().body_pose
                for name in ("sword", "shield"):
                    part = links[name]
                    attached = poses[:, env.state.body_names.index(name)]
                    parent = poses[:, env.state.body_names.index(part.parent)]
                    offset = quat_apply(parent[:, 3:], parent.new_tensor(part.offset).expand(env.num_envs, -1))
                    torch.testing.assert_close(attached[:, :3], parent[:, :3] + offset, atol=2e-6, rtol=0)
                    dots = (attached[:, 3:] * parent[:, 3:]).sum(-1).abs()
                    torch.testing.assert_close(dots, torch.ones_like(dots), atol=2e-6, rtol=0)

            assert (upward_force > 1.0).all(), upward_force
            assert probe_force[2] > 1.0, probe_force
            assert (probe_force[[0, 1, 3]] == 0.0).all(), probe_force
            velocity = probe.data.root_com_lin_vel_w.torch
            assert (velocity[2] - approach[0, :3]).norm() > 0.01
            torch.testing.assert_close(velocity[3], torch.zeros_like(velocity[3]), atol=1e-6, rtol=0)
        finally:
            env.close()


def _check_attachment_properties(env):
    root = "/World/envs/env_0/Humanoid"
    stage = env.sim.stage
    for name, parent in (("sword", "right_hand"), ("shield", "left_lower_arm")):
        joint = UsdPhysics.FixedJoint.Get(stage, f"{root}/Joints/{name}_joint")
        assert tuple(map(str, joint.GetBody0Rel().GetTargets())) == (f"{root}/{parent}",)
        assert tuple(map(str, joint.GetBody1Rel().GetTargets())) == (f"{root}/{name}",)
        assert joint.GetCollisionEnabledAttr().Get() is False

    for path in ("sword/sword_hilt", "sword/sword_blade", "shield/shield"):
        prim = stage.GetPrimAtPath(f"{root}/{path}")
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
        material = UsdPhysics.MaterialAPI(binding.GetPrim())
        assert material.GetStaticFrictionAttr().Get() == 1.0
        assert material.GetDynamicFrictionAttr().Get() == 1.0
        assert material.GetRestitutionAttr().Get() == 0.0

    # Uniform-density primitives from the original MJCF, expressed about each COM.
    r, length = 0.023, 0.23
    hilt_cylinder_mass = 300 * math.pi * r**2 * length
    hilt_caps_mass = 300 * 4 / 3 * math.pi * r**3
    hilt_mass = hilt_cylinder_mass + hilt_caps_mass
    hilt_axial = (hilt_cylinder_mass / 2 + hilt_caps_mass * 2 / 5) * r**2
    hilt_transverse = hilt_cylinder_mass * (3 * r**2 + length**2) / 12 + hilt_caps_mass * (
        2 / 5 * r**2 + length**2 / 4 + 3 * length * r / 8
    )
    x, y, z = 0.68, 0.02, 0.07
    blade_mass = 600 * x * y * z
    sword_mass = hilt_mass + blade_mass
    sword_center = (-0.755 * hilt_mass - 0.34 * blade_mass) / sword_mass
    shift = hilt_mass * (sword_center + 0.755)**2 + blade_mass * (sword_center + 0.34)**2
    sword_inertia = (
        hilt_axial + blade_mass * (y**2 + z**2) / 12,
        hilt_transverse + shift + blade_mass * (x**2 + z**2) / 12,
        hilt_transverse + shift + blade_mass * (x**2 + y**2) / 12,
    )
    shield_radius, shield_thickness = 0.3, 0.03
    shield_mass = 250 * math.pi * shield_radius**2 * shield_thickness
    shield_axial = shield_mass * shield_radius**2 / 2
    shield_transverse = shield_mass * (3 * shield_radius**2 + shield_thickness**2) / 12
    indices = [env.humanoid.body_names.index(name) for name in ("sword", "shield")]
    data = env.humanoid.data
    mass = data.body_mass.torch[:, indices]
    center = data.body_com_pos_b.torch[:, indices]
    inertia = data.body_inertia.torch[:, indices].reshape(env.num_envs, 2, 3, 3)
    torch.testing.assert_close(mass, mass.new_tensor([sword_mass, shield_mass]).expand_as(mass), atol=1e-6, rtol=1e-5)
    expected_center = center.new_tensor([[sword_center, 0.0, 0.0], [0.0, shield_thickness / 2, 0.0]])
    torch.testing.assert_close(center, expected_center.expand_as(center), atol=1e-6, rtol=1e-5)
    expected_inertia = inertia.new_tensor([sword_inertia, (shield_transverse, shield_axial, shield_transverse)])
    torch.testing.assert_close(inertia, torch.diag_embed(expected_inertia).expand_as(inertia), atol=1e-6, rtol=1e-5)
