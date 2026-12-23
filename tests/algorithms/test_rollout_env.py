"""Regression tests for the CALM to RL-Games environment adapter."""

from types import SimpleNamespace

import gymnasium
import torch
from rl_games.common.a2c_common import rescale_actions

from calm_isaaclab.algorithms.trainer import RolloutEnv


def test_rl_games_rescales_normalized_actions_from_an_unbounded_direct_env():
    unbounded_action = gymnasium.spaces.Box(-float("inf"), float("inf"), shape=(3,))
    observation = gymnasium.spaces.Box(-float("inf"), float("inf"), shape=(4,))
    task = SimpleNamespace(
        single_action_space=unbounded_action,
        single_observation_space={"policy": observation},
        amp_observation_space=observation,
        enc_amp_observation_space=observation,
        get_task_obs_size=lambda: 0,
    )
    rl_action = RolloutEnv(task, "cpu").get_env_info()["action_space"]
    actions = torch.tensor([[-1.0, 0.5, 1.0]])
    actual = rescale_actions(torch.from_numpy(rl_action.low), torch.from_numpy(rl_action.high), actions)
    torch.testing.assert_close(actual, actions)
