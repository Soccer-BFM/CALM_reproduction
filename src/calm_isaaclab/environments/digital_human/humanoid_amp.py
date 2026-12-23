"""Motion-initialized digital human with CALM's AMP observation history."""

from dataclasses import MISSING
from pathlib import Path

import gymnasium as gym
import torch
import yaml
from isaaclab.utils import configclass

from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.motion.loader import MotionLibrary, MotionSample
from calm_isaaclab.motion.observations import MotionObservations

from .humanoid import HumanoidEnv, HumanoidEnvCfg, make_humanoid_cfg


# AMP features use SI units. Values of this magnitude indicate solver divergence.
AMP_FEATURE_LIMIT = 1_000.0


@configclass
class HumanoidAmpEnvCfg(HumanoidEnvCfg):
    motion_file: Path = MISSING
    key_bodies: tuple[str, ...] = MISSING
    state_init: str = "Default"
    hybrid_init_probability: float = 0.5
    amp_steps: int = 10
    encoder_steps: int = 10
    equal_motion_weights: bool = False


def make_amp_humanoid_cfg(project_root, humanoid_yaml, settings, motion_file, *, num_envs=None, seed=42):
    base = make_humanoid_cfg(project_root, humanoid_yaml, settings, num_envs=num_envs, seed=seed)
    with humanoid_yaml.open(encoding="utf-8") as file:
        env = yaml.safe_load(file)["env"]
    return HumanoidAmpEnvCfg(
        **vars(base),
        motion_file=motion_file,
        key_bodies=tuple(env["keyBodies"]),
        state_init=env["stateInit"],
        hybrid_init_probability=env["hybridInitProb"],
        amp_steps=env["numAMPObsSteps"],
        encoder_steps=env.get("numAMPEncObsSteps", env["numAMPObsSteps"]),
        equal_motion_weights=env.get("equal_motion_weights", False),
    )


class HumanoidAmpEnv(HumanoidEnv):
    def __init__(self, cfg: HumanoidAmpEnvCfg, settings):
        if cfg.state_init not in ("Default", "Start", "Random", "Hybrid"):
            raise ValueError(f"Unknown CALM initialization mode {cfg.state_init}.")
        if cfg.amp_steps < 2 or cfg.encoder_steps < 1 or not 0.0 <= cfg.hybrid_init_probability <= 1.0:
            raise ValueError("Invalid CALM history length or hybrid initialization probability.")
        links = load_links(cfg.scene.humanoid.spawn.mjcf_path)
        self.motion_lib = MotionLibrary(
            cfg.motion_file, links, cfg.key_bodies, device=cfg.sim.device, equal_weights=cfg.equal_motion_weights,
        )
        super().__init__(cfg, settings)
        self.motion_obs = MotionObservations(
            self.motion_lib, links, self.step_dt, cfg.amp_steps, cfg.encoder_steps, cfg.local_root_obs, cfg.root_height_obs
        )
        feature_size = self.motion_obs.feature_size
        self.amp_observation_space = gym.spaces.Box(-float("inf"), float("inf"), (cfg.amp_steps * feature_size,))
        self.enc_amp_observation_space = gym.spaces.Box(-float("inf"), float("inf"), (cfg.encoder_steps * feature_size,))
        self.amp_history = torch.zeros((self.num_envs, cfg.amp_steps, feature_size), device=self.device)
        self.reset_motion_ids = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.reset_motion_times = torch.zeros(self.num_envs, device=self.device)
        self.invalid_transition_count = torch.zeros((), dtype=torch.long, device=self.device)
        self.amp_outlier_count = torch.zeros((), dtype=torch.long, device=self.device)

    def _live_amp(self, env_ids=slice(None)):
        state = self.state.read()
        keys = self.motion_lib.key_body_indices
        sample = MotionSample(
            state.root_pose[env_ids], state.root_velocity[env_ids], state.joint_position[env_ids],
            state.joint_velocity[env_ids], state.body_pose[env_ids][:, keys, :3],
        )
        return self.motion_obs.features(sample)

    def _reset_state(self, env_ids):
        cfg = self.cfg
        if cfg.state_init == "Default":
            default_ids, reference_ids = env_ids, env_ids[:0]
        elif cfg.state_init == "Hybrid":
            reference = torch.rand(env_ids.shape, device=self.device) < cfg.hybrid_init_probability
            default_ids, reference_ids = env_ids[~reference], env_ids[reference]
        else:
            default_ids, reference_ids = env_ids[:0], env_ids

        if default_ids.numel():
            super()._reset_state(default_ids)
            self.reset_motion_ids[default_ids] = -1
            self.reset_motion_times[default_ids] = 0.0
            self.amp_history[default_ids] = self._live_amp(default_ids)[:, None]
        if reference_ids.numel():
            ids = self.motion_lib.sample_motions(reference_ids.numel())
            times = torch.zeros_like(ids, dtype=torch.float32) if cfg.state_init == "Start" else self.motion_lib.sample_time(ids)
            motion = self.motion_lib.sample(ids, times)
            self.state.write(reference_ids, motion.root_pose, motion.root_velocity, motion.joint_position, motion.joint_velocity)
            self.reset_motion_ids[reference_ids] = ids
            self.reset_motion_times[reference_ids] = times
            self.amp_history[reference_ids, 0] = self._live_amp(reference_ids)
            self.amp_history[reference_ids, 1:] = self.motion_obs.history(
                ids, times, self.cfg.amp_steps - 1, first_step=1, clamp_start=False
            )

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        invalid = self._guard_amp_transition(self._live_amp())
        terminated = terminated | invalid
        self.extras["terminate"] = terminated
        return terminated, timed_out & ~invalid

    def _guard_amp_transition(self, live_amp):
        nonfinite = self._invalid_physics(live_amp)
        outlier = (live_amp.abs().amax(dim=1) > AMP_FEATURE_LIMIT) & ~nonfinite
        self.invalid_transition_count.add_(nonfinite.sum())
        self.amp_outlier_count.add_(outlier.sum())
        self.extras["nonfinite_physics"] = nonfinite
        self.extras["amp_outlier"] = outlier
        invalid = nonfinite | outlier
        # Keep diverging solver output out of the AMP history and running statistics.
        self._record_amp_transition(torch.where(invalid[:, None], self.amp_history[:, 0], live_amp))
        return invalid

    def _invalid_physics(self, live_amp):
        body_velocity = self.humanoid.data.body_com_vel_w.torch
        return ~live_amp.isfinite().all(dim=1) | ~body_velocity.isfinite().all(dim=(1, 2))

    def _get_observations(self):
        return self._finite_policy_observations(super()._get_observations()["policy"])

    def _finite_policy_observations(self, policy):
        previous = getattr(self, "obs_buf", {}).get("policy")
        if previous is not None:
            policy = torch.where(policy.isfinite().all(dim=1, keepdim=True), policy, previous)
        return {"policy": policy}

    def _record_amp_transition(self, live_amp):
        self.amp_history[:, 1:] = self.amp_history[:, :-1].clone()
        self.amp_history[:, 0] = live_amp
        # DirectRLEnv can initialize the next episode before returning the transition.
        self.extras["amp_obs"] = self.amp_history.flatten(1).clone()

    @property
    def progress_buf(self):
        return self.episode_length_buf

    @property
    def _num_amp_obs_steps(self):
        return self.cfg.amp_steps

    @property
    def viewer(self):
        return None

    def get_task_obs_size(self):
        return 0

    def fetch_amp_obs_demo(self, count):
        return self.motion_obs.fetch_amp_obs_demo(count)

    def fetch_amp_obs_demo_per_id(self, count, motion_id):
        return self.motion_obs.fetch_amp_obs_demo_per_id(count, motion_id)

    def fetch_amp_obs_demo_enc_pair(self, count):
        return self.motion_obs.fetch_amp_obs_demo_enc_pair(count)

    def fetch_amp_obs_demo_pair(self, count):
        return self.motion_obs.fetch_amp_obs_demo_pair(count)
