"""Original CALM hierarchical PPO with a frozen low-level controller."""

import gym
import torch
from rl_games.algos_torch.running_mean_std import RunningMeanStd
from rl_games.common.algo_observer import AlgoObserver

from .legacy import learning_module
from .models import Policy, build_hlc_model, read_params
from .trainer import RolloutEnv
from .training_run import TrainingRun

HRLAgent = learning_module("hrl_agent").HRLAgent
CommonAgent = learning_module("common_agent").CommonAgent


class HeadingRolloutEnv(RolloutEnv):
    def __init__(self, task, llc, llc_steps, policy_device, *, style_conditioned, disc_reward_scale):
        super().__init__(task, policy_device)
        self.llc = llc
        self.llc_steps = llc_steps
        self.style_conditioned = style_conditioned
        self.disc_reward_scale = disc_reward_scale
        self.observation_size = task.cfg.observation_space - task.get_task_obs_size()
        self.motion_encodings = self._compute_motion_encodings()

    def get_env_info(self):
        result = super().get_env_info()
        result["action_space"] = gym.spaces.Box(-1.0, 1.0, (self.llc.latent_size,))
        return result

    @torch.no_grad()
    def _compute_motion_encodings(self):
        if not self.style_conditioned:
            _, _, demo, _, _ = self.task.fetch_amp_obs_demo_enc_pair(128)
            return self.llc.encode(demo.to(self.device))
        encodings = []
        for motion_id in range(3):
            _, _, demo = self.task.fetch_amp_obs_demo_per_id(32, motion_id)
            encodings.append(self.llc.encode(demo.to(self.device)))
        return torch.stack(encodings)

    def step(self, action, *, style_action=None):
        z = torch.nn.functional.normalize(action, dim=-1)
        style = self.task.style.to(self.device) if self.style_conditioned else None
        shape = action.shape[:1]
        done = torch.zeros(shape, dtype=torch.bool, device=self.device)
        terminated = torch.zeros_like(done)
        task_reward = torch.zeros(shape, device=self.device)
        disc_reward = torch.zeros_like(task_reward)
        terminal = self.next_observation

        for _ in range(self.llc_steps):
            llc_obs = self.next_observation[:, :self.observation_size]
            llc_action = self.llc.action(llc_obs, z)
            transition, reward, sub_done, info = super().step(llc_action)
            alive = ~done
            ended = sub_done & alive
            if style is not None:
                transition_style = self.task.extras["target_style"].to(self.device)
                style = torch.where(alive, transition_style, style)
            terminal = torch.where(ended[:, None], transition, terminal)
            task_reward += torch.where(alive, reward, 0.0)
            disc_reward += torch.where(alive, self._disc_reward(info["amp_obs"]), 0.0)
            terminated |= alive & info["terminate"]
            done |= sub_done

        obs = torch.where(done[:, None], terminal, self.next_observation)
        # The original HRL agent scores the sampled action against the target after the low-level steps.
        style_z = z if style_action is None else torch.nn.functional.normalize(style_action, dim=-1)
        reference = self.motion_encodings if style is None else self.motion_encodings[style]
        style_reward = ((reference * style_z[:, None, :]).sum(dim=-1).max(dim=1).values + 1.0) / 2.0
        info = {
            "terminate": terminated, "disc_rewards": disc_reward[:, None] / self.llc_steps,
            "style_rewards": style_reward[:, None],
        }
        return obs, task_reward / self.llc_steps, done, info

    @torch.no_grad()
    def _disc_reward(self, amp_history):
        width = self.llc.amp_norm.running_mean.numel()
        amp = self.llc.amp_norm(amp_history.reshape(-1, width)).reshape_as(amp_history)
        if self.style_conditioned:
            # The original style-conditioned agent compares against a sampled running reference.
            index = torch.randint(self.motion_encodings.shape[1], (1,), device=self.device)
            reference = self.motion_encodings[0].index_select(0, index).expand(amp.shape[0], -1)
            logits = self.llc.network.eval_conditional_disc(amp, reference)
        else:
            logits = self.llc.network.eval_disc(amp)
        probability = torch.sigmoid(logits.flatten())
        return -self.disc_reward_scale * torch.log((1.0 - probability).clamp_min(0.0001))


class HeadingTrainer(TrainingRun, HRLAgent):
    def __init__(self, params, llc_config, checkpoint, task, policy_device, *, style_conditioned=True):
        train = params["config"]
        llc_params = read_params(llc_config)
        llc = Policy(checkpoint, llc_params, device=policy_device)
        scale_key = "conditional_disc_reward_scale" if style_conditioned else "disc_reward_scale"
        env = HeadingRolloutEnv(
            task, llc, train["llc_steps"], policy_device, style_conditioned=style_conditioned,
            disc_reward_scale=llc_params["config"][scale_key],
        )
        self._latent_dim = llc.latent_size
        self._llc_steps = train["llc_steps"]
        self._task_size = task.get_task_obs_size()
        train.update(vec_env=env, env_info=env.get_env_info(), device=str(env.device), features={"observer": AlgoObserver()})
        CommonAgent.__init__(self, "hrl_conditioned" if style_conditioned else "hrl", params)
        self.bounds_loss_coef = train["bounds_loss_coef"]
        self.clip_actions = train.get("clip_actions", True)
        self._save_intermediate = train.get("save_intermediate", False)
        self.value_mean_std = RunningMeanStd((self.value_size,)).to(self.ppo_device)
        self.rnn_states = None

    def _load_config_params(self, params):
        self.seq_len = self.seq_length
        super()._load_config_params(params["config"])

    def load_networks(self, params):
        self.config["network"] = build_hlc_model(params)

    def _preproc_obs(self, obs):
        obs = super()._preproc_obs(obs)
        return self.running_mean_std(obs) if self.normalize_input else obs

    def set_eval(self):
        super().set_eval()
        self.value_mean_std.eval()
        if self.normalize_input:
            self.running_mean_std.eval()

    def set_train(self):
        super().set_train()
        self.value_mean_std.train()
        if self.normalize_input:
            self.running_mean_std.train()

    def get_action_values(self, observation):
        output = super().get_action_values(observation)
        if self.normalize_value:
            output["values"] = self.value_mean_std(output["values"], denorm=True)
        return output

    def get_stats_weights(self, model_stats=False):
        weights = super().get_stats_weights()
        if self.normalize_input:
            weights["running_mean_std"] = self.running_mean_std.state_dict()
        if self.normalize_value:
            weights["reward_mean_std"] = self.value_mean_std.state_dict()
        return weights

    def set_stats_weights(self, weights):
        if self.normalize_input:
            self.running_mean_std.load_state_dict(weights["running_mean_std"])
        if self.normalize_value:
            self.value_mean_std.load_state_dict(weights["reward_mean_std"])
        if self.mixed_precision and "scaler" in weights:
            self.scaler.load_state_dict(weights["scaler"])

    def cast_obs(self, observation):
        return CommonAgent.cast_obs(self, observation)

    def env_step(self, actions):
        clipped = self.preprocess_actions(actions)
        obs, task_reward, done, infos = self.vec_env.step(clipped, style_action=actions)
        self._transition_style_reward = infos["style_rewards"]
        return self.obs_to_tensors(obs), task_reward[:, None], done, infos

    def _calc_style_reward(self, action):
        return self._transition_style_reward
