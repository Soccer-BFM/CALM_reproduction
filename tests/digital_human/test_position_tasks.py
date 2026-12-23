"""Regression checks for the original target position tasks and clone coordinates."""

import math
from pathlib import Path

import pytest
import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.embodiments.digital_human.state import location_observations, reach_observations
from calm_isaaclab.environments.digital_human.humanoid_position import (
    HumanoidLocationEnv,
    HumanoidReachEnv,
    location_rewards,
    make_location_cfg,
    make_reach_cfg,
    reach_rewards,
)
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "calm/data"


def test_position_task_observations_and_rewards():
    yaw = torch.tensor([[0.0, 0.0, 2 ** -0.5, 2 ** -0.5]])
    position = torch.tensor([[2.0, 3.0, 1.0]])
    reach_target = torch.tensor([[1.0, 2.0, 0.5]])
    location_target = torch.tensor([[4.0, 4.0]])
    torch.testing.assert_close(reach_observations(yaw, reach_target), torch.tensor([[2.0, -1.0, 0.5]]))
    torch.testing.assert_close(location_observations(yaw, position, location_target), torch.tensor([[1.0, -2.0]]))
    torch.testing.assert_close(reach_rewards(torch.zeros_like(position), torch.tensor([[0.5, 0.0, 0.0]])),
                               torch.tensor([math.exp(-1.0)]))

    position = torch.zeros((4, 3))
    previous = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    heading = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(4, 4)
    targets = torch.tensor([[2.0, 0.0], [2.0, 0.0], [-0.5, 0.0], [-0.8, 0.0]])
    reward = location_rewards(position, previous, heading, targets, 1.0, 1.0)
    expected = torch.tensor([
        0.5 * math.exp(-2.0) + 0.5,
        0.5 * math.exp(-2.0) + 0.1,
        0.5 * math.exp(-0.125) + 0.5,
        0.5 * math.exp(-0.32),
    ])
    torch.testing.assert_close(reward, expected)


@pytest.mark.parametrize(("task", "builder", "env_type", "features"), [
    ("reach", make_reach_cfg, HumanoidReachEnv, 3),
    ("location", make_location_cfg, HumanoidLocationEnv, 2),
])
def test_position_tasks_sample_and_reset_targets(task, builder, env_type, features):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    source = DATA / f"cfg/humanoid_sword_shield_{task}.yaml"
    motion = DATA / "motions/reallusion_sword_shield/RL_Avatar_Idle_Ready_Motion.npy"
    cfg = builder(PROJECT, source, settings, motion, num_envs=4)
    cfg.early_termination = False
    with launch_simulation(cfg):
        env = env_type(cfg, settings)
        try:
            observation = env.reset()[0]["policy"]
            assert observation.shape == (4, 253 + features)
            initial = env.state.read()
            ids = torch.arange(env.num_envs, device=env.device)
            target = env.target_position
            if task == "reach":
                assert env.humanoid.body_names[env.reach_body_index] == "sword"
                assert (target[:, :2].abs() <= cfg.target_distance_max).all()
                assert ((target[:, 2] >= cfg.target_height_min) & (target[:, 2] <= cfg.target_height_max)).all()
                target[:] = initial.body_pose[:, env.state.body_names.index("sword"), :3]
            else:
                assert ((target - initial.root_pose[:, :2]).abs() <= cfg.target_distance_max).all()
                target[:] = initial.root_pose[:, :2]
                env.previous_position = initial.root_pose[:, :3]
            reward = env._get_task_rewards()
            torch.testing.assert_close(reward, torch.ones_like(reward))

            previous_target = target.clone()
            env.change_step[1] = 0
            env.episode_length_buf[2] = env.max_episode_length - 2
            env.change_step[2] = env.max_episode_length + 1
            action = (-env.pd_offset / env.pd_scale).expand(env.num_envs, -1)
            next_obs, rewards, terminated, truncated, extras = env.step(action)
            assert truncated.tolist() == [False, False, True, False]
            assert not terminated.any()
            assert next_obs["policy"].isfinite().all() and rewards.isfinite().all()
            torch.testing.assert_close(target[ids[::3]], previous_target[ids[::3]])
            assert ((target[1:3] - previous_target[1:3]).norm(dim=-1) > 0.0).all()
            assert (env.change_step[1:3] >= cfg.target_steps_min).all()
            assert (env.change_step[1:3] < cfg.target_steps_max).all()
            assert not torch.equal(extras["final_obs"]["policy"][2, -features:], next_obs["policy"][2, -features:])
        finally:
            env.close()
