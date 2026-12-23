"""CALM fall initialization and recovery using the standard DirectRLEnv hooks."""

import torch
import yaml
from isaaclab.utils import configclass

from .humanoid import HumanoidEnv
from .humanoid_amp import HumanoidAmpEnv, HumanoidAmpEnvCfg, make_amp_humanoid_cfg


@configclass
class HumanoidGetupEnvCfg(HumanoidAmpEnvCfg):
    recovery_probability: float = 0.2
    recovery_steps: int = 60
    fall_probability: float = 0.1


def make_getup_humanoid_cfg(project_root, humanoid_yaml, settings, motion_file, *, num_envs=None, seed=42):
    base = make_amp_humanoid_cfg(project_root, humanoid_yaml, settings, motion_file, num_envs=num_envs, seed=seed)
    with humanoid_yaml.open(encoding="utf-8") as file:
        options = yaml.safe_load(file)["env"]
    return HumanoidGetupEnvCfg(
        **vars(base), recovery_probability=options["recoveryEpisodeProb"],
        recovery_steps=options["recoverySteps"], fall_probability=options["fallInitProb"],
    )


class HumanoidGetupEnv(HumanoidAmpEnv):
    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.recovery = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._last_termination = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._warming_up = True
        self._invalid_state = torch.zeros_like(self._last_termination)
        self._fall_state = self._generate_fall_states()
        self._warming_up = False

    def _generate_fall_states(self):
        # Original CALM runs 150 Isaac Gym frames at 60 Hz with a held random action.
        ids = torch.arange(self.num_envs, device=self.device)
        HumanoidEnv._reset_state(self, ids)
        state = self.state.read()
        root = state.root_pose.clone()
        root[:, 3:] = torch.nn.functional.normalize(torch.randn_like(root[:, 3:]), dim=-1)
        self.state.write(ids, root, state.root_velocity, state.joint_position, state.joint_velocity)
        self.scene.write_data_to_sim()
        self.sim.forward()
        steps = round((150 / 60) / self.step_dt)
        self.recovery.fill_(steps + 1)
        action = torch.rand(self.num_envs, self.cfg.action_space, device=self.device) - 0.5
        for _ in range(steps):
            self.step(action)
        self.recovery.zero_()
        fallen = self.state.read()
        finite = fallen.root_pose.isfinite().all(dim=1) & fallen.joint_position.isfinite().all(dim=1)
        self._fall_state_ids = finite.nonzero().flatten()
        if not self._fall_state_ids.numel():
            raise RuntimeError("OvPhysX did not produce any finite CALM fall initializations.")
        if self._fall_state_ids.numel() < self.num_envs:
            print(f"Finite CALM fall initializations: {self._fall_state_ids.numel()}/{self.num_envs}", flush=True)
        HumanoidEnv._reset_state(self, ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        return fallen

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self.recovery.sub_(1).clamp_min_(0)

    def _get_dones(self):
        terminated, timed_out = HumanoidEnv._get_dones(self)
        normal = self.recovery == 0
        if self._warming_up:
            return terminated & normal, timed_out & normal

        invalid = self._guard_amp_transition(self._live_amp())
        self._invalid_state = invalid
        terminated = (terminated & normal) | invalid
        self._last_termination = terminated & ~invalid
        self.extras["terminate"] = terminated
        return terminated, timed_out & normal & ~invalid

    def _get_observations(self):
        if self._warming_up:
            return HumanoidEnv._get_observations(self)
        return super()._get_observations()

    def _reset_state(self, env_ids):
        recover = self._last_termination[env_ids] & (
            torch.rand(env_ids.shape, device=self.device) < self.cfg.recovery_probability
        )
        fresh = env_ids[~recover]
        fall = (torch.rand(fresh.shape, device=self.device) < self.cfg.fall_probability) & ~self._invalid_state[fresh]
        fall_ids = fresh[fall]
        regular = fresh[~fall]
        self.recovery[regular] = 0
        self.recovery[env_ids[recover]] = self.cfg.recovery_steps
        self._last_termination[env_ids] = False
        if regular.numel():
            super()._reset_state(regular)
        if fall_ids.numel():
            state = self._fall_state
            sample = torch.randint(self._fall_state_ids.numel(), fall_ids.shape, device=self.device)
            selected = self._fall_state_ids[sample]
            self.state.write(
                fall_ids, state.root_pose[selected], torch.zeros_like(state.root_velocity[selected]),
                state.joint_position[selected], torch.zeros_like(state.joint_velocity[selected]),
            )
            self.recovery[fall_ids] = self.cfg.recovery_steps
            self.reset_motion_ids[fall_ids] = -1
            self.reset_motion_times[fall_ids] = 0.0
            self.amp_history[fall_ids] = self._live_amp(fall_ids)[:, None]
