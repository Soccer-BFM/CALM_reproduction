"""Expose PhysicsFC transitions to the original CALM and HRL learners."""

from contextlib import contextmanager
from functools import partial
import traceback

import gymnasium as gym
import numpy as np
import torch


class Rollout:
    def __init__(self, task, learner_device, env=None):
        self.env = self
        self.task = task
        self.engine_env = env
        self.device = torch.device(learner_device)
        self.amp_observation_space = self._space(task.get_num_amp_obs())
        self.enc_amp_observation_space = self._space(task.get_num_enc_amp_obs())

    @staticmethod
    def _space(size):
        return gym.spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)

    def get_env_info(self):
        return {
            "observation_space": self._space(self.task.num_obs),
            "action_space": gym.spaces.Box(-1.0, 1.0, (self.task.num_actions,), dtype=np.float32),
            "amp_observation_space": self.amp_observation_space,
            "enc_amp_observation_space": self.enc_amp_observation_space,
            "task_obs_size": self.task.get_task_obs_size(),
        }

    def get_number_of_agents(self):
        return 1

    def reset(self, ids=None):
        rows = None if ids is None else torch.as_tensor(ids, device=self.task.device, dtype=torch.long)
        if rows is None or len(rows):
            if self.engine_env is None:
                self.task.reset(rows)
            else:
                if self.engine_env.state is None:
                    self.engine_env.init_state()
                else:
                    self.engine_env.reset(rows)
        return self.task.obs_buf.to(self.device).clone()

    def step(self, actions):
        actions = actions.to(self.task.device).contiguous()
        if self.engine_env is None:
            self.task.step(actions)
            obs, reward, done = self.task.obs_buf, self.task.rew_buf, self.task.reset_buf
            terminate = self.task._terminate_buf
            amp = self.task.extras["amp_obs"]
        else:
            transition = self.engine_env.step(actions)
            obs, reward = transition.obs["policy"], transition.reward
            done = transition.terminated | transition.truncated
            terminate, amp = transition.terminated, transition.info["amp_obs"]
        return (
            obs.to(self.device).clone(), reward.to(self.device).clone(), done.to(self.device).to(torch.uint8),
            {"terminate": terminate.to(self.device).float(), "amp_obs": amp.to(self.device).clone()},
        )

    def fetch_amp_obs_demo_enc_pair(self, count):
        return tuple(item.to(self.device) for item in self.task.fetch_amp_obs_demo_enc_pair(count))

    def get_env_state(self):
        return None

    def set_env_state(self, state):
        return None


@contextmanager
def open_rollout(backend, skill, num_envs, motion, device, sti_file=None):
    from .tasks import load_task_config, make_task

    if backend == "unilab":
        from .unilab import registry

        env = registry.make(
            f"physicsfc_{skill}", sim_backend="mujoco", num_envs=num_envs,
            env_cfg_override={"motion": motion, "device": device, "sti_file": sti_file},
        )
        try:
            yield Rollout(env.task, device, env)
        finally:
            env.close()
    else:
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=True, device=device).app
        task = None
        try:
            from .isaaclab import IsaacLabPhysics

            cfg = load_task_config(skill, num_envs, motion, sti_file)
            task = make_task(skill, cfg, device, partial(IsaacLabPhysics, skill=skill))
            yield Rollout(task, device)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            if task is not None:
                task.physics.close()
            app.close(wait_for_replicator=False)
