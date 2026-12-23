"""Exercise both original CALM FSMs and the released hierarchical policies."""

from pathlib import Path

import pytest
import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.algorithms.fsm_policy import FsmPolicy
from calm_isaaclab.environments.digital_human.humanoid_fsm import (
    HumanoidLocationFsmEnv, HumanoidStrikeFsmEnv, make_location_fsm_cfg, make_strike_fsm_cfg,
)
from calm_isaaclab.simulation import OvPhysxSettings


PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "calm/data"


@pytest.mark.parametrize(("name", "builder", "env_type", "distances", "requested"), [
    ("location", make_location_fsm_cfg, HumanoidLocationFsmEnv, (4.0, 2.5, 0.5), 8),
    ("strike", make_strike_fsm_cfg, HumanoidStrikeFsmEnv, (8.0, 5.0, 1.0), 3),
])
def test_fsm_switches_to_original_motion_latents(name, builder, env_type, distances, requested):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    motion = DATA / "motions/reallusion_sword_shield/dataset_reallusion_sword_shield_fsm_movements.yaml"
    cfg = builder(PROJECT, DATA / f"cfg/humanoid_sword_shield_{name}_fsm.yaml", settings, motion, num_envs=3)
    with launch_simulation(cfg):
        env = env_type(cfg, settings)
        try:
            env.reset()
            root = env.humanoid.data.root_link_pose_w.torch
            goal_xy = root[:, :2].clone()
            goal_xy[:, 0] += goal_xy.new_tensor(distances)
            if name == "strike":
                target = env.target.data.root_link_pose_w.torch.clone()
                torch.testing.assert_close((target[:, :2] - root[:, :2]).norm(dim=1), root.new_full((3,), 10.0))
                target[:, :2] = goal_xy
                env.target.write_root_link_pose_to_sim_index(root_pose=target)
            else:
                env.target_position.copy_(goal_xy - env.scene.env_origins[:, :2])

            obs = env._get_observations()["policy"]
            assert obs.shape == (3, 256)
            assert obs[:, -1].tolist() == [0.0, 1.0, 1.0]
            assert env.skill_override.tolist() == [-1, -1, requested]
            if name == "location":
                assert env.success.tolist() == [False, False, True]
            else:
                target[2, 3:] = root.new_tensor((2 ** -0.5, 0.0, 0.0, 2 ** -0.5))
                env.target.write_root_link_pose_to_sim_index(root_pose=target)
                obs = env._get_observations()["policy"]
                requested = 7
                assert env.skill_override.tolist() == [-1, -1, requested]
                env._get_dones()
                assert env.extras["fsm_success"].tolist() == [False, False, True]

            models = DATA / "models"
            policy = FsmPolicy(
                env, models / "calm_llc_reallusion_sword_shield.pth",
                models / "calm_hlc_precision_trained_reallusion_sword_shield.pth", DATA / "cfg/train/rlg",
            )
            action = policy.action(obs, env.skill_override, None)
            assert action.shape == (3, 31) and action.isfinite().all()
            assert policy.motion_id.tolist() == [-1, -1, requested]
            assert policy.remaining.tolist() == [4, 4, 4]
            torch.testing.assert_close(policy.latent[2], policy.motion_latents[requested])
            expected = torch.nn.functional.normalize(policy.hlc.action(obs[:2]), dim=-1)
            torch.testing.assert_close(policy.latent[:2], expected)
            override = torch.full_like(env.skill_override, 7)
            done = torch.tensor([True, False, False], device=env.device)
            policy.action(obs, override, done)
            assert policy.motion_id.tolist() == [7, -1, requested]
            for _ in range(3):
                policy.action(obs, override, None)
                assert policy.motion_id.tolist() == [7, -1, requested]
            policy.action(obs, override, None)
            assert policy.motion_id.tolist() == [7, 7, 7]
        finally:
            env.close()
