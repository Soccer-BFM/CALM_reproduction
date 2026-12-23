"""Cover the original perturbation schedule and physical block contacts."""

from pathlib import Path

import numpy as np
import pytest
import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.algorithms.perturb_evaluation import summarize_perturb_recovery
from calm_isaaclab.environments.digital_human.humanoid_perturb import HumanoidPerturbEnv, make_perturb_cfg
from calm_isaaclab.simulation import OvPhysxSettings


PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "calm/data"


def test_perturb_launch_collision_and_selective_reset():
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_perturb_cfg(
        PROJECT, DATA / "cfg/humanoid_calm_sword_shield_getup.yaml", settings,
        DATA / "motions/reallusion_sword_shield/RL_Avatar_Idle_Ready_Motion.npy", num_envs=2,
    )
    cfg.state_init = "Default"
    with launch_simulation(cfg):
        env = HumanoidPerturbEnv(cfg, settings)
        try:
            env.reset()
            projectiles = env.projectiles
            assert projectiles.num_bodies == 13
            assert env.contact.data.normal_force_matrix_w_history.torch.shape == (2, 4, len(env.humanoid.body_names), 13, 3)
            masses = projectiles.data.body_mass.torch
            assert masses[0, 0].item() == pytest.approx(1.6)
            assert masses[0, 11].item() == pytest.approx(12.5)

            action = (-env.pd_offset / env.pd_scale).expand(env.num_envs, -1)
            env.episode_length_buf[0] = 61
            observation, _, terminated, truncated, extras = env.step(action)
            assert extras["perturb_launch"].tolist() == [True, False]
            assert not (terminated | truncated).any()
            assert observation["policy"].isfinite().all()
            pose = projectiles.data.body_link_pose_w.torch
            local = pose[:, 0, :3] - env.scene.env_origins
            assert local[0, :2].norm().item() < 5.0
            assert local[1, 0].item() == pytest.approx(200.0)

            previous_velocity = projectiles.data.body_com_vel_w.torch[0, 0, :2].clone()
            env.episode_length_buf[:] = torch.tensor([68, 61], device=env.device)
            _, _, _, _, extras = env.step(action)
            assert extras["perturb_launch"].tolist() == [True, True]
            pose = projectiles.data.body_link_pose_w.torch
            local = pose[[0, 1], [1, 0], :3] - env.scene.env_origins
            assert (local[:, :2].norm(dim=1) < 5.0).all()
            torch.testing.assert_close(projectiles.data.body_com_vel_w.torch[0, 0, :2], previous_velocity, atol=0.03, rtol=0)

            # Arrange a deterministic collision with the same dynamic block and sensor.
            env.reset()
            torso_id = env.humanoid.body_names.index("torso")
            torso_sensor_id = env.contact.body_names.index("torso")
            pose = projectiles.data.default_body_pose.torch[:1, :1].clone()
            pose[0, 0, :3] = env.humanoid.data.body_com_pos_w.torch[0, torso_id]
            pose[0, 0, 0] += 0.28
            velocity = pose.new_tensor([[[-4.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
            projectiles.write_body_pose_to_sim_index(body_poses=pose, body_ids=[0], env_ids=[0])
            projectiles.write_body_velocity_to_sim_index(body_velocities=velocity, body_ids=[0], env_ids=[0])
            max_contact = 0.0
            max_projectile_contact = 0.0
            for _ in range(4):
                _, _, _, _, extras = env.step(action)
                contact = env.contact.data.net_forces_w.torch[0, torso_sensor_id].norm().item()
                max_contact = max(max_contact, contact)
                max_projectile_contact = max(max_projectile_contact, extras["projectile_force"][0].item())
                assert extras["projectile_force"][1].item() == 0.0
            assert max_contact > 0.1
            assert max_projectile_contact > 1.0

            env.episode_length_buf[0] = env.max_episode_length - 2
            _, _, terminated, truncated, _ = env.step(action)
            assert not terminated.any()
            assert truncated.tolist() == [True, False]
            pose = projectiles.data.body_link_pose_w.torch
            torch.testing.assert_close(
                pose[0, :, :3] - env.scene.env_origins[0],
                projectiles.data.default_body_pose.torch[0, :, :3],
            )
            assert env.invalid_transition_count.item() == 0
        finally:
            env.close()


def test_recovery_counts_only_post_contact_falls_and_pre_reset_standing():
    frames = {
        "projectile_force": np.zeros((22, 4)),
        "pelvis_height": np.full((22, 4), 0.8),
        "torso_up": np.ones((22, 4)),
        "terminated": np.zeros((22, 4), dtype=bool),
        "truncated": np.zeros((22, 4), dtype=bool),
    }
    frames["projectile_force"][1, :3] = 10.0
    frames["projectile_force"][1, 3] = np.inf
    frames["pelvis_height"][3:5] = 0.3
    frames["terminated"][5, 1] = True
    frames["torso_up"][3:, 2] = 0.25
    frames["truncated"][-1, 0] = True
    assert summarize_perturb_recovery(frames, 1.0 / 30) == {
        "completed": 2, "nonfinite": 1, "nonfinite_after_contact": 1,
        "amp_outliers": 0, "amp_outliers_after_contact": 0,
        "contacted": 3, "fell": 3, "recovered": 1, "unfinished_falls": 1,
    }

    frames["nonfinite_physics"] = np.zeros_like(frames["terminated"])
    frames["amp_outlier"] = frames["terminated"].copy()
    assert summarize_perturb_recovery(frames, 1.0 / 30) == {
        "completed": 2, "nonfinite": 0, "nonfinite_after_contact": 0,
        "amp_outliers": 1, "amp_outliers_after_contact": 1,
        "contacted": 3, "fell": 3, "recovered": 1, "unfinished_falls": 1,
    }
