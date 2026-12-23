"""Regression checks for native CALM motion data, history and OvPhysX writes."""

from pathlib import Path

import pytest
import torch
import yaml
from isaaclab.app.sim_launcher import launch_simulation
from rl_games.common.tr_helpers import DefaultRewardsShaper
from scipy.spatial.transform import Rotation, Slerp

from calm.poselib.poselib.skeleton.skeleton3d import SkeletonMotion
from calm_isaaclab.algorithms.models import read_params
from calm_isaaclab.algorithms.trainer import CalmTrainer, RolloutEnv
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.environments.digital_human.humanoid_amp import HumanoidAmpEnv, make_amp_humanoid_cfg
from calm_isaaclab.environments.digital_human.humanoid_getup import HumanoidGetupEnv, make_getup_humanoid_cfg
from calm_isaaclab.motion.loader import MotionLibrary
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[2]
MOTIONS = PROJECT / "calm/data/motions"
ASSETS = PROJECT / "calm/data/assets/mjcf"
REALLUSION = MOTIONS / "reallusion_sword_shield"
DATASET = REALLUSION / "dataset_reallusion_sword_shield.yaml"
HUMANOID = PROJECT / "calm/data/cfg/humanoid_calm_sword_shield_getup.yaml"
KEYS = ("right_hand", "left_hand", "right_foot", "left_foot", "sword", "shield")


@pytest.mark.parametrize("manifest, count", [
    (DATASET, 87),
    (REALLUSION / "dataset_reallusion_sword_shield_fsm_movements.yaml", 10),
    (REALLUSION / "interpolate_run_to_stand_idle.yaml", 2),
])
def test_manifest_and_original_weighting(manifest, count):
    links = load_links(ASSETS / "amp_humanoid_sword_shield.xml")
    library = MotionLibrary(manifest, links, KEYS)
    entries = yaml.safe_load(manifest.read_text())["motions"]
    assert library.num_motions() == len(entries) == count
    assert [clip.path for clip in library.metadata] == [manifest.parent / entry["file"] for entry in entries]
    weights = torch.tensor([entry["weight"] for entry in entries], dtype=torch.float32)
    torch.testing.assert_close(library.weights, weights / weights.sum())
    generator_state = torch.random.get_rng_state()
    sampled = library.sample_motions(128)
    torch.random.set_rng_state(generator_state)
    expected = torch.multinomial(weights / weights.sum(), 128, replacement=True)
    torch.testing.assert_close(sampled, expected)


def test_fractional_frames_and_left_sampled_velocities():
    path = MOTIONS / "amp_humanoid_walk.npy"
    raw = SkeletonMotion.from_file(str(path))
    links = load_links(ASSETS / "amp_humanoid.xml")
    library = MotionLibrary(path, links, ("right_hand", "left_foot"))
    dt = 1 / raw.fps
    left, right = 8, 9
    ratio = 0.35
    times = torch.tensor([(left + ratio) * dt, 0.0, library.metadata[0].duration])
    ids = torch.zeros(times.shape, dtype=torch.long)
    motion = library.sample(ids, times)
    expected_position = (1 - ratio) * raw.global_translation[left] + ratio * raw.global_translation[right]
    keys = [raw.skeleton_tree.node_names.index(name) for name in ("right_hand", "left_foot")]
    torch.testing.assert_close(motion.root_pose[0, :3], expected_position[0].float(), atol=1e-6, rtol=0)
    torch.testing.assert_close(motion.key_body_position[0], expected_position[keys].float(), atol=1e-6, rtol=0)
    root_rotation = Slerp([0, 1], Rotation.from_quat(raw.global_rotation[[left, right], 0].numpy()))(ratio)
    expected_quat = torch.from_numpy(root_rotation.as_quat()).float()
    torch.testing.assert_close(motion.root_pose[0, 3:].dot(expected_quat).abs(), torch.tensor(1.), atol=1e-5, rtol=0)
    torch.testing.assert_close(motion.root_velocity[0, :3], raw.global_root_velocity[left].float())
    torch.testing.assert_close(motion.root_velocity[0, 3:], raw.global_root_angular_velocity[left].float())
    torch.testing.assert_close(motion.root_pose[1, :3], raw.global_translation[0, 0].float())
    torch.testing.assert_close(motion.root_pose[2, :3], raw.global_translation[-1, 0].float())

    vector = (Rotation.from_quat(raw.local_rotation[left].numpy()).inv()
              * Rotation.from_quat(raw.local_rotation[right].numpy())).as_rotvec() / dt
    expected_vel = torch.tensor([vector[i, joint.axis.index(1.0)] for i, link in enumerate(links)
                                 for joint in link.joints], dtype=torch.float32)
    torch.testing.assert_close(motion.joint_velocity[0], expected_vel, atol=1e-4, rtol=1e-4)
    assert (library.sample_time(ids, truncate_time=10.0) == 0).all()


def test_reference_reset_and_amp_transition_survive_native_autoreset():
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_amp_humanoid_cfg(PROJECT, HUMANOID, settings, DATASET, num_envs=4)
    cfg.state_init = "Start"
    cfg.early_termination = False
    with launch_simulation(cfg):
        env = HumanoidAmpEnv(cfg, settings)
        try:
            assert env.reset()[0]["policy"].shape == (4, 253)
            ids, times = env.reset_motion_ids, env.reset_motion_times
            assert (times == 0).all()
            motion = env.motion_lib.sample(ids, times)
            state = env.state.read()
            torch.testing.assert_close(state.root_pose, motion.root_pose, atol=1e-5, rtol=0)
            torch.testing.assert_close(state.root_velocity, motion.root_velocity, atol=1e-5, rtol=0)
            torch.testing.assert_close(state.joint_position, motion.joint_position, atol=1e-5, rtol=0)
            torch.testing.assert_close(state.joint_velocity, motion.joint_velocity, atol=1e-5, rtol=0)
            expected_body = env.motion_lib.sample_body_pose(ids, times)
            # Legacy near-angle slerp can choose the quaternion midpoint at t=0.
            torch.testing.assert_close(state.body_pose[..., :3], expected_body[..., :3], atol=1e-3, rtol=0)
            dots = (state.body_pose[..., 3:] * expected_body[..., 3:]).sum(dim=-1).abs()
            torch.testing.assert_close(dots, torch.ones_like(dots), atol=1e-5, rtol=0)
            torch.testing.assert_close(env.amp_history[:, 0], env._live_amp(), atol=3e-6, rtol=0)

            shortest = env.motion_lib.num_frames.argmin().item()
            clip_ids, enc_times, enc = env.fetch_amp_obs_demo_per_id(4, shortest)
            assert enc.shape == (4, 8400) and torch.isfinite(enc).all()
            assert (enc_times <= env.motion_lib.get_motion_length(clip_ids)).all()
            paired = env.fetch_amp_obs_demo_enc_pair(16)
            assert paired[2].shape == (16, 8400) and paired[4].shape == (16, 1400)
            assert torch.isfinite(paired[2]).all() and torch.isfinite(paired[4]).all()

            previous = env.amp_history.clone()
            env.episode_length_buf[0] = env.max_episode_length - 2
            actions = torch.zeros((4, 31), device=env.device)
            _, _, terminated, truncated, extras = env.step(actions)
            assert truncated.tolist() == [True, False, False, False] and not terminated.any()
            returned_history = extras["amp_obs"].reshape(4, 10, 140)
            torch.testing.assert_close(returned_history[:, 1:], previous[:, :-1])
            assert env.episode_length_buf.tolist() == [0, 1, 1, 1]
            assert not torch.equal(returned_history[0], env.amp_history[0])
        finally:
            env.close()


def test_llc_resamples_latent_after_timeout_on_the_rollout_boundary(tmp_path, monkeypatch):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_amp_humanoid_cfg(PROJECT, HUMANOID, settings, DATASET, num_envs=4)
    cfg.state_init = "Start"
    cfg.early_termination = False
    params = read_params(PROJECT / "calm/data/cfg/train/rlg/calm_humanoid.yaml")
    config = params["config"]

    with launch_simulation(cfg):
        env = HumanoidAmpEnv(cfg, settings)
        try:
            rollout = RolloutEnv(env)
            config.update(
                num_actors=env.num_envs, horizon_length=2, minibatch_size=8, amp_minibatch_size=4,
                low_memory=True, pack_encoder_history=True, device=env.device, train_dir=str(tmp_path),
                vec_env=rollout, env_info=rollout.get_env_info(),
                reward_shaper=DefaultRewardsShaper(**config["reward_shaper"]),
            )
            trainer = CalmTrainer(params)
            try:
                trainer.init_tensors()
                trainer.obs = trainer.env_reset()
                env.episode_length_buf[0] = env.max_episode_length - 3
                # Keep the regular latent switch far enough away to isolate the timeout.
                trainer._latent_reset_steps[0] = env.max_episode_length + 1
                with torch.no_grad():
                    trainer.play_steps()
                assert rollout.last_done.tolist() == [True, False, False, False]
                assert env.episode_length_buf.tolist() == [0, 2, 2, 2]

                reset_latents = trainer._reset_latents
                recorded = []

                def record_reset(ids):
                    recorded.append(ids.tolist())
                    reset_latents(ids)

                monkeypatch.setattr(trainer, "_reset_latents", record_reset)
                with torch.no_grad():
                    batch = trainer.play_steps()
                assert recorded == [[0]]
                assert env.episode_length_buf.tolist() == [2, 4, 4, 4]
                torch.testing.assert_close(batch["enc_amp_obs"][0], trainer._enc_amp_obs[0].cpu())
            finally:
                trainer.writer.close()
        finally:
            env.close()


@pytest.mark.parametrize("env_class, make_cfg", [
    (HumanoidAmpEnv, make_amp_humanoid_cfg),
    (HumanoidGetupEnv, make_getup_humanoid_cfg),
])
def test_diverging_amp_transition_preserves_the_previous_history(env_class, make_cfg, monkeypatch):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml")
    cfg = make_cfg(PROJECT, HUMANOID, settings, DATASET, num_envs=3)
    cfg.early_termination = False
    with launch_simulation(cfg):
        env = env_class(cfg, settings)
        try:
            env.reset()
            previous = env.amp_history.clone()
            live_amp = env._live_amp

            def inject_solver_error(env_ids=slice(None)):
                features = live_amp(env_ids)
                if isinstance(env_ids, slice):
                    features[0, 102] = 1e20
                    features[1, 102] = float("inf")
                return features

            monkeypatch.setattr(env, "_live_amp", inject_solver_error)
            _, _, terminated, truncated, extras = env.step(torch.zeros((3, 31), device=env.device))
            assert terminated.tolist() == [True, True, False]
            assert not truncated.any()
            assert env.episode_length_buf.tolist() == [0, 0, 1]
            assert env.amp_outlier_count.item() == env.invalid_transition_count.item() == 1
            assert extras["amp_outlier"].tolist() == [True, False, False]
            assert extras["nonfinite_physics"].tolist() == [False, True, False]

            history = extras["amp_obs"].reshape_as(previous)
            assert history.isfinite().all()
            torch.testing.assert_close(history[:2, 0], previous[:2, 0])
            torch.testing.assert_close(history[:, 1:], previous[:, :-1])
            torch.testing.assert_close(history[2, 0], live_amp()[2])
        finally:
            env.close()
