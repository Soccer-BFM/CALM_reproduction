"""Verify the practice target and original observations and rewards on OvPhysX."""

from pathlib import Path

import pytest
import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.environments.digital_human.humanoid_strike import HumanoidStrikeEnv, make_strike_cfg, strike_reward
from calm_isaaclab.simulation import OvPhysxSettings


PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "calm/data"


def test_strike_practice_target_and_autoreset():
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_strike_cfg(
        PROJECT, DATA / "cfg/humanoid_sword_shield_strike.yaml", settings,
        DATA / "motions/reallusion_sword_shield/RL_Avatar_Idle_Ready_Motion.npy", num_envs=3,
    )
    with launch_simulation(cfg):
        env = HumanoidStrikeEnv(cfg, settings)
        try:
            obs, _ = env.reset()
            assert obs["policy"].shape == (3, 253 + 15)
            assert env.target.data.body_mass.torch[0].item() == pytest.approx(8.64)
            target = env.target.data.root_link_pose_w.torch.clone()
            root = env.humanoid.data.root_link_pose_w.torch
            distances = (target[:, :2] - root[:, :2]).norm(dim=1)
            assert ((distances >= 0.5) & (distances <= 10.0)).all()
            torch.testing.assert_close(obs["policy"][:, 255], target[:, 2] - env.scene.env_origins[:, 2])
            torch.testing.assert_close(obs["policy"][:, -6:], torch.zeros_like(obs["policy"][:, -6:]))

            tipped = target.clone()
            tipped[:, 3:] = tipped.new_tensor((2 ** -0.5, 0.0, 0.0, 2 ** -0.5))
            torch.testing.assert_close(strike_reward(root[:, :3], root[:, :3], tipped, env.step_dt),
                                       torch.ones_like(distances))
            action = (-env.pd_offset / env.pd_scale).expand(env.num_envs, -1)
            env.episode_length_buf[1] = env.max_episode_length - 2
            obs, reward, terminated, truncated, extras = env.step(action)
            assert truncated.tolist() == [False, True, False] and not terminated.any()
            assert obs["policy"].isfinite().all() and reward.isfinite().all()
            assert not torch.equal(extras["final_obs"]["policy"][1, -15:], obs["policy"][1, -15:])
            assert env.target_contact.data.net_forces_w.torch.isfinite().all()
        finally:
            env.close()
