"""Common Direct Workflow hooks for CALM's AMP tasks with task observations."""

import torch
from isaaclab.utils import configclass

from .humanoid import HumanoidEnv
from .humanoid_amp import HumanoidAmpEnv, HumanoidAmpEnvCfg


@configclass
class HumanoidAmpTaskEnvCfg(HumanoidAmpEnvCfg):
    enable_task_obs: bool = True


class HumanoidAmpTaskEnv(HumanoidAmpEnv):
    task_observation_size = 0

    def get_task_obs_size(self):
        return self.task_observation_size if self.cfg.enable_task_obs else 0

    def _get_observations(self):
        policy = HumanoidEnv._get_observations(self)["policy"]
        if self.cfg.enable_task_obs:
            policy = torch.cat((policy, self._get_task_observations()), dim=-1)
        return self._finite_policy_observations(policy)

    def _get_rewards(self):
        reward = self._get_task_rewards()
        return torch.where(reward.isfinite(), reward, 0.0)

    def _get_task_observations(self):
        raise NotImplementedError

    def _get_task_rewards(self):
        raise NotImplementedError
