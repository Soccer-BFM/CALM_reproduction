"""Verify original block observations, projectile timing, and shield contact outcomes."""

from pathlib import Path

import pytest
import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.environments.digital_human.humanoid_block import HumanoidBlockEnv, make_block_cfg
from calm_isaaclab.simulation import OvPhysxSettings


PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "calm/data"


def test_block_projectile_launch_and_first_hit():
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_block_cfg(
        PROJECT, DATA / "cfg/humanoid_sword_shield_block.yaml", settings,
        DATA / "motions/reallusion_sword_shield/RL_Avatar_Idle_Ready_Motion.npy", num_envs=2,
    )
    with launch_simulation(cfg):
        env = HumanoidBlockEnv(cfg, settings)
        try:
            obs, _ = env.reset()
            projectile = env.projectile
            assert obs["policy"].shape == (2, 271)
            assert projectile.data.body_mass.torch[0, 0].item() == pytest.approx(0.8)
            root = env.humanoid.data.root_link_pose_w.torch
            distance = (projectile.data.root_link_pose_w.torch[:, :2] - root[:, :2]).norm(dim=1)
            assert ((distance >= 1.5) & (distance <= 3.0)).all()

            actions = (-env.pd_offset / env.pd_scale).expand(env.num_envs, -1)
            env.episode_length_buf[0] = 40
            obs, _, terminated, truncated, extras = env.step(actions)
            assert extras["block_launch"].tolist() == [True, False]
            assert not (terminated | truncated).any()
            speed = projectile.data.root_com_lin_vel_w.torch.norm(dim=1)
            assert 30.0 <= speed[0] <= 40.0
            assert speed[1].item() == 0.0
            assert obs["policy"][0, 253].item() == pytest.approx(41 / 70)

            env.reset()
            env.episode_length_buf[:] = 45
            pose = projectile.data.default_root_pose.torch.clone()
            indices = [env.humanoid.body_names.index(name) for name in ("shield", "torso")]
            body = env.humanoid.data.body_com_pos_w.torch
            pose[:, :3] = body[[0, 1], indices] + body.new_tensor([[0.0, 0.23, 0.0], [0.25, 0.0, 0.0]])
            velocities = body.new_tensor([[0.0, -4.0, 0.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
            projectile.write_root_link_pose_to_sim_index(root_pose=pose)
            projectile.write_root_com_velocity_to_sim_index(root_velocity=velocities)
            hit = torch.zeros_like(env.hit_outcome)
            for _ in range(5):
                obs, reward, terminated, _, extras = env.step(actions)
                assert obs["policy"].isfinite().all()
                outcomes = extras["block_outcome"]
                assert torch.equal(reward, (outcomes == 1).float())
                assert torch.equal(terminated, outcomes == -1)
                hit = torch.where(hit == 0, outcomes, hit)
            assert hit.tolist() == [1, -1]
            assert env.hit_outcome.tolist() == [1, 0]
            assert env.invalid_transition_count.item() == 0
        finally:
            env.close()
