"""Regression tests for the CALM digital-human articulation and Direct Workflow."""

from pathlib import Path

import pytest
import torch
import warp
from isaaclab.app.sim_launcher import launch_simulation
from scipy.spatial.transform import Rotation

from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.embodiments.digital_human.state import policy_observation
from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, make_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[2]


def test_policy_observation_layout_and_heading_frame():
    xyzw = torch.tensor(Rotation.from_euler("z", 90, degrees=True).as_quat(), dtype=torch.float32)
    body_pose = torch.cat((torch.tensor([[[2.0, 3.0, 1.0], [2.0, 4.0, 2.0]]]), xyzw.expand(1, 2, 4)), dim=-1)
    body_velocity = torch.tensor([[[0., 2., 0., -1., 0., 0.], [0., 4., 0., 0., 0., 3.]]])
    obs = policy_observation(body_pose, body_velocity, local_root=True, root_height=True)
    expected = torch.tensor([[1., 1., 0., 1., 1., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 1.,
                              2., 0., 0., 4., 0., 0., 0., 1., 0., 0., 0., 3.]])
    torch.testing.assert_close(obs, expected, atol=1e-6, rtol=0)
    global_root = policy_observation(body_pose, body_velocity, local_root=False, root_height=False)
    assert global_root[0, 0] == 0
    torch.testing.assert_close(global_root[0, 4:10], torch.tensor([0., 1., 0., 0., 0., 1.]), atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    ("config_name", "num_bodies", "num_dofs", "num_obs"),
    [("humanoid.yaml", 15, 28, 223), ("humanoid_calm_sword_shield_getup.yaml", 17, 31, 253)],
)
def test_humanoid_kinematics_actions_and_autoreset(config_name, num_bodies, num_dofs, num_obs):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_humanoid_cfg(PROJECT, PROJECT / "calm/data/cfg" / config_name, settings, num_envs=4)
    links = load_links(cfg.scene.humanoid.spawn.mjcf_path)
    with launch_simulation(cfg):
        env = HumanoidEnv(cfg, settings)
        try:
            assert env.step_dt == pytest.approx(1 / 30)
            assert env.humanoid.num_bodies == num_bodies and env.humanoid.num_joints == num_dofs
            obs = env.reset()[0]["policy"]
            state = env.state.read()
            device = env.device
            assert obs.shape == (4, num_obs)
            torch.testing.assert_close(state.body_pose[:, 0], state.root_pose, atol=1e-5, rtol=0)
            torch.testing.assert_close(obs[:, 0], torch.full((4,), 0.89, device=device))

            # A target buffer write is insufficient if the stage never created the drives.
            actions = (-env.pd_offset / env.pd_scale).expand(4, num_dofs).clone()
            actions[0, 0] = 0.5
            actions[1, 0] = -0.5
            knee = env.state.dof_names.index("right_knee")
            actions[2, knee] = 0.5
            env.step(actions)
            driven = env.state.read()
            assert (driven.joint_position[0, 0] - driven.joint_position[1, 0]).item() > 0.02
            assert (driven.joint_position[2, knee] - driven.joint_position[3, knee]).item() > 0.02
            env.reset()
            state = env.state.read()

            reference = {None: torch.tensor([0., 0., 0.89], device=device)}
            for idx, link in enumerate(links):
                reference[link.name] = reference[link.parent] + torch.tensor(link.offset, device=device)
                torch.testing.assert_close(state.body_pose[:, idx, :3], reference[link.name].expand(4, 3), atol=1e-5, rtol=0)
            joint_specs = [joint for link in links for joint in link.joints]
            data = env.humanoid.data
            limits = data.joint_pos_limits.torch[0, env.state.dof_indices]
            torch.testing.assert_close(limits, torch.deg2rad(torch.tensor([j.limits_deg for j in joint_specs], device=device)))
            drive_fields = (
                ("stiffness", "joint_stiffness", "stiffness"),
                ("damping", "joint_damping", "damping"),
                ("armature", "joint_armature", "armature"),
                ("max_force", "joint_effort_limits", "motor_effort"),
            )
            for backend_name, field, source_name in drive_fields:
                expected = torch.tensor([getattr(joint, source_name) for joint in joint_specs], device=device)
                configured = getattr(data, field).torch.index_select(1, env.state.dof_indices)
                attribute = env.humanoid.root_view.get_attribute(f"articulation_dof_{backend_name}")
                actual = warp.to_torch(attribute).to(device).index_select(1, env.state.dof_indices)
                torch.testing.assert_close(configured, expected.expand_as(configured))
                torch.testing.assert_close(actual, expected.expand_as(actual))

            selected = torch.tensor([2], device=device)
            root_pose = state.root_pose[selected]
            root_pose[:, 2] += 0.5
            joint_pos = state.joint_position[selected]
            joint_vel = state.joint_velocity[selected]
            joint_pos[:, :3] = torch.tensor([0.22, -0.30, 0.41], device=device)
            joint_vel[:, :3] = torch.tensor([0.06, -0.04, 0.03], device=device)
            env.state.write(selected, root_pose, state.root_velocity[selected], joint_pos, joint_vel)
            updated = env.state.read()
            torch.testing.assert_close(updated.joint_position[selected], joint_pos)
            torch.testing.assert_close(updated.joint_velocity[selected], joint_vel)
            torch.testing.assert_close(updated.body_pose[1], state.body_pose[1])
            torso = updated.body_pose[2, env.state.body_names.index("torso"), 3:]
            expected = torch.tensor(Rotation.from_rotvec([0.22, -0.30, 0.41]).as_quat(), dtype=torso.dtype, device=device)
            torch.testing.assert_close(torso, expected, atol=1e-5, rtol=0)

            actions = (-env.pd_offset / env.pd_scale).expand(4, num_dofs).clone()
            env.episode_length_buf[0] = env.max_episode_length - 2
            next_obs, reward, terminated, truncated, extras = env.step(actions)
            assert truncated.tolist() == [True, False, False, False]
            assert not terminated.any()
            assert reward.tolist() == [1.0] * 4
            assert env.episode_length_buf.tolist() == [0, 1, 1, 1]
            assert next_obs["policy"][0, 0].item() == pytest.approx(0.89)
            assert extras["final_obs"]["policy"][0, 0] < next_obs["policy"][0, 0]

            max_contact = 0.0
            for _ in range(32):
                next_obs, _, _, _, _ = env.step(actions)
                assert torch.isfinite(next_obs["policy"]).all()
                max_contact = max(max_contact, env.contact.data.net_forces_w.torch.abs().amax().item())
            assert max_contact > 0.1

            # Set down a horizontal pelvis so a forbidden body contacts the floor.
            fallen = torch.tensor([1], device=device)
            fallen_pose = torch.tensor([[0., 0., 0.22, 2 ** -0.5, 0., 0., 2 ** -0.5]], device=device)
            env.state.write(
                fallen, fallen_pose, state.root_velocity[fallen], state.joint_position[fallen], state.joint_velocity[fallen]
            )
            env.episode_length_buf[1] = 2
            for _ in range(12):
                next_obs, _, terminated, truncated, _ = env.step(actions)
                if terminated[1]:
                    break
            assert terminated[1] and not truncated[1]
            assert next_obs["policy"][1, 0].item() == pytest.approx(0.89)
        finally:
            env.close()
