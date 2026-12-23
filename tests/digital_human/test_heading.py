"""Regression checks for original heading targets and five-step HLC transitions."""

import math
from pathlib import Path

import pytest
import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.algorithms.heading_trainer import HeadingRolloutEnv
from calm_isaaclab.algorithms.models import Policy, read_params
from calm_isaaclab.algorithms.playback import Playback
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.embodiments.digital_human.state import heading_observations
from calm_isaaclab.environments.digital_human.humanoid_heading import (
    HumanoidHeadingEnv,
    heading_rewards,
    make_heading_cfg,
)
from calm_isaaclab.environments.digital_human.humanoid_heading_conditioned import (
    HumanoidHeadingConditionedEnv,
    make_heading_conditioned_cfg,
)
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "calm/data"


def test_heading_observations_and_rewards_in_original_order():
    rotation = torch.tensor([[0.0, 0.0, 2 ** -0.5, 2 ** -0.5]]).expand(2, 4)
    move = torch.tensor([[1.0, 0.0]]).expand(2, 2)
    facing = torch.tensor([[0.0, 1.0], [0.0, -1.0]])
    speed = torch.tensor([1.5, 1.5])
    features = heading_observations(rotation, move, speed, facing)
    expected = torch.tensor([[0.0, -1.0, 1.5, 1.0, 0.0], [0.0, -1.0, 1.5, -1.0, 0.0]])
    torch.testing.assert_close(features, expected, atol=1e-6, rtol=0)
    dt = 1 / 30
    displacement = dt * torch.tensor([[1.5, 2.0, 0.0], [-1.5, 0.0, 0.0]])
    reward = heading_rewards(displacement, rotation, move, speed, facing, dt)
    torch.testing.assert_close(reward, torch.tensor([0.7 * math.exp(-0.1) + 0.3, 0.0]), atol=1e-6, rtol=0)


def test_hierarchical_playback_refreshes_each_environment_after_reset():
    links = load_links(DATA / "assets/mjcf/amp_humanoid_sword_shield.xml")
    policy = Playback(PROJECT / "playback/pretrained.yaml", links, device="cpu", control_dt=1 / 30, hierarchical=True)
    policy.reset(3)
    orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(3, -1)
    expected_refreshes = ({0, 3, 8}, {0, 5, 7}, {0, 5, 10})
    expected_latent = torch.zeros((3, 64))

    for step, style in enumerate((1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0)):
        # Change both live commands between decisions and reset environments independently.
        direction = 90.0 if step >= 2 else 0.0
        policy.set_heading_command(direction, style=style)
        observation = torch.full((3, 253), step / 100)
        done = torch.tensor([step == 3, step == 7, False])
        updated = torch.tensor([step in refreshes for refreshes in expected_refreshes])
        if updated.any():
            task_obs = torch.tensor([0.0, 1.0, style] if direction else [1.0, 0.0, style])
            task_obs = task_obs.expand(int(updated.sum()), -1)
            high_action = policy.hlc.action(torch.cat((observation[updated], task_obs), dim=1))
            expected_latent[updated] = torch.nn.functional.normalize(high_action, dim=-1)
        action = policy.action(observation, orientation, done)
        assert torch.equal(policy.hlc_updated, updated)
        torch.testing.assert_close(policy.latent, expected_latent, atol=1e-7, rtol=0)
        torch.testing.assert_close(action, policy.llc.action(observation, expected_latent), atol=1e-6, rtol=0)


def test_interactive_skill_switch_blends_from_the_current_latent_and_resets_to_selected_skill():
    links = load_links(DATA / "assets/mjcf/amp_humanoid_sword_shield.xml")
    policy = Playback(PROJECT / "playback/pretrained.yaml", links, device="cpu", control_dt=1 / 30)
    policy.reset(1)
    obs = torch.zeros((1, 253))
    orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    source = policy.latent.clone()
    target = policy.encode_motion(torch.tensor([0]), torch.zeros(1))

    policy.select_skill(0, interpolation_steps=4)
    for step in range(1, 5):
        expected = torch.nn.functional.normalize(torch.lerp(source, target, step / 4), dim=-1)
        action = policy.action(obs, orientation)
        torch.testing.assert_close(policy.latent, expected)
        torch.testing.assert_close(action, policy.llc.action(obs, expected), atol=1e-6, rtol=0)

    policy.select_skill(2)
    immediate = policy.encode_motion(torch.tensor([2]), torch.zeros(1))
    torch.testing.assert_close(policy.latent, immediate)
    policy.reset(1)
    torch.testing.assert_close(policy.latent, immediate)


def test_playback_switches_weights_at_step_boundary_and_can_bypass_hlc():
    links = load_links(DATA / "assets/mjcf/amp_humanoid_sword_shield.xml")
    profile = PROJECT / "playback/pretrained.yaml"
    models = DATA / "models"
    config = DATA / "cfg/train/rlg"
    valid_llc = (models / "calm_llc_reallusion_sword_shield.pth", config / "calm_humanoid.yaml")
    valid_hlc = (models / "calm_hlc_precision_trained_reallusion_sword_shield.pth",
                 config / "hrl_humanoid_style_control.yaml")
    invalid_hlc = (models / "missing.pth", config / "hrl_humanoid_style_control.yaml")
    policy = Playback(profile, links, device="cpu", control_dt=1 / 30, hierarchical=True)
    policy.reset(1)
    policy.capture_latent = True
    obs = torch.zeros((1, 253))
    orientation = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    policy.set_heading_command(90.0, style=2)
    policy.action(obs, orientation)
    expected = policy.hlc.action(torch.cat((obs, torch.tensor([[0., 1., 2.]])), dim=1))
    torch.testing.assert_close(policy.latent_before_normalization, expected.norm(dim=1))

    original = (policy.llc, policy.hlc, policy.latent, policy.remaining_steps)
    with pytest.raises(FileNotFoundError):
        policy.swap_weights(llc=valid_llc, hlc=invalid_hlc)
    assert (policy.llc, policy.hlc, policy.latent, policy.remaining_steps) == original

    policy.swap_weights(llc=valid_llc)
    assert policy.llc is not original[0] and policy.hlc is original[1]
    for updated in (True, False, False, False, False, True):
        policy.action(obs, orientation)
        assert policy.hlc_updated.item() == updated
    torch.testing.assert_close(policy.latent, torch.nn.functional.normalize(expected))

    policy.swap_weights(direct_control=True)
    policy.select_skill(0, interpolation_steps=12)
    assert policy.skill_blend is not None
    policy.swap_weights(llc=valid_llc, direct_control=True)
    assert policy.skill_blend is None
    selected = policy.encode_motion(torch.tensor([0]), torch.zeros(1))
    torch.testing.assert_close(policy.latent, selected)
    torch.testing.assert_close(policy.action(obs, orientation), policy.llc.action(obs, selected))
    policy.reset(1)
    torch.testing.assert_close(policy.latent, selected)
    policy.swap_weights(hlc=valid_hlc, direct_control=False)
    assert policy.hlc is not original[1]
    policy.action(obs, orientation)
    assert policy.hlc_updated.item()
    torch.testing.assert_close(policy.latent, torch.nn.functional.normalize(expected))


def test_heading_hlc_uses_first_terminal_observation_and_holds_latent(monkeypatch):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    source = DATA / "cfg/humanoid_sword_shield_heading.yaml"
    motion = DATA / "motions/reallusion_sword_shield/RL_Avatar_Idle_Ready_Motion.npy"
    cfg = make_heading_cfg(PROJECT, source, settings, motion, num_envs=4)
    cfg.early_termination = False
    with launch_simulation(cfg):
        env = HumanoidHeadingEnv(cfg, settings)
        try:
            params = read_params(DATA / "cfg/train/rlg/calm_humanoid.yaml")
            llc = Policy(DATA / "models/calm_llc_reallusion_sword_shield.pth", params, device=env.device)
            assert all(not parameter.requires_grad for parameter in llc.network.parameters())
            rollout = HeadingRolloutEnv(env, llc, 5, env.device, style_conditioned=False, disc_reward_scale=2.0)
            initial = rollout.reset()
            assert initial.shape == (4, 258)
            env.change_step[0] = 0
            env.episode_length_buf[1] = env.max_episode_length - 2
            env.change_step[1] = env.max_episode_length + 1
            saved_deadlines = env.change_step.clone()

            latents, rewards, terminals = [], [], []
            saved_action = llc.action
            saved_step = env.step

            def capture_action(observations, latent):
                assert observations.shape == (4, 253)
                latents.append(latent.clone())
                return saved_action(observations, latent)

            def capture_step(action):
                result = saved_step(action)
                rewards.append(result[1].clone())
                if "final_obs" in result[4]:
                    terminals.append(result[4]["final_obs"]["policy"].clone())
                return result

            monkeypatch.setattr(llc, "action", capture_action)
            monkeypatch.setattr(env, "step", capture_step)
            high_action = torch.ones((env.num_envs, 64), device=env.device)
            transition, reward, done, info = rollout.step(high_action)
            assert len(latents) == len(rewards) == 5 and len(terminals) == 1
            torch.testing.assert_close(torch.stack(latents), torch.full((5, 4, 64), 0.125, device=env.device))
            assert done.tolist() == [False, True, False, False]
            assert not info["terminate"].any()
            torch.testing.assert_close(transition[1], terminals[0][1])
            torch.testing.assert_close(transition[1, -3], initial[1, -3])
            assert not torch.equal(transition[1], rollout.next_observation[1])
            expected_reward = torch.stack(rewards).sum(dim=0) / 5
            expected_reward[1] = rewards[0][1] / 5
            torch.testing.assert_close(reward, expected_reward)
            assert env.change_step[0] >= cfg.heading_steps_min
            torch.testing.assert_close(env.change_step[2:], saved_deadlines[2:])
            assert info["disc_rewards"].isfinite().all() and info["style_rewards"].isfinite().all()
        finally:
            env.close()


def test_conditioned_heading_scores_raw_action_against_last_target_before_reset(monkeypatch):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_heading_conditioned_cfg(
        PROJECT, DATA / "cfg/humanoid_sword_shield_heading_conditioned.yaml", settings,
        DATA / "motions/reallusion_sword_shield/dataset_reallusion_sword_shield_fsm_movements.yaml", num_envs=2,
    )
    cfg.early_termination = False
    with launch_simulation(cfg):
        env = HumanoidHeadingConditionedEnv(cfg, settings)
        try:
            params = read_params(DATA / "cfg/train/rlg/calm_humanoid.yaml")
            llc = Policy(DATA / "models/calm_llc_reallusion_sword_shield.pth", params, device=env.device)
            rollout = HeadingRolloutEnv(env, llc, 5, env.device, style_conditioned=True, disc_reward_scale=2.0)
            rollout.reset()

            def switch_target(ids):
                env.style[ids] = 1
                env.change_step[ids] = env.episode_length_buf[ids] + 100

            monkeypatch.setattr(env, "_reset_target", switch_target)
            env.style[:] = torch.tensor([0, 2], device=env.device)
            env.change_step[0] = 4
            env.change_step[1] = env.max_episode_length + 1
            env.episode_length_buf[1] = env.max_episode_length - 2
            rollout.motion_encodings = torch.eye(llc.latent_size, device=env.device)[:3, None, :]
            raw = torch.zeros((2, llc.latent_size), device=env.device)
            raw[:, 0] = 1.0
            raw[0, 1] = 2.0
            raw[1, 2] = 2.0

            obs, _, done, info = rollout.step(raw.clamp(-1.0, 1.0), style_action=raw)
            assert done.tolist() == [False, True]
            assert obs[:, -1].tolist() == [1.0, 2.0]
            assert rollout.next_observation[:, -1].tolist() == [1.0, 1.0]
            torch.testing.assert_close(info["style_rewards"], torch.full_like(info["style_rewards"], (1 + 2 / math.sqrt(5)) / 2))
        finally:
            env.close()
