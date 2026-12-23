"""Run the original CALM update on Isaac Lab's same-step autoreset environment."""

import gym
import torch
from rl_games.algos_torch.running_mean_std import RunningMeanStd
from rl_games.common.algo_observer import AlgoObserver

from .legacy import learning_module, training_imports
from .models import build_amp_model, build_llc_model
from .training_run import TrainingRun

with training_imports():
    calm_agent = learning_module("calm_agent")
    CALMAgent = calm_agent.CALMAgent
    AMPAgent = learning_module("amp_agent").AMPAgent

AMPDataset = learning_module("amp_datasets").AMPDataset
ReplaySample = learning_module("replay_buffer").ReplaySample


class PackedEncoderHistory(ReplaySample):
    """Rollout rows pointing to the encoder histories held by their latents."""


class EncoderHistoryRollout:
    def __init__(self, horizon, current_history):
        actors = current_history.shape[0]
        device = current_history.device
        self.rows = torch.empty((horizon, actors), dtype=torch.long, device=device)
        self.current_rows = torch.empty_like(self.rows[0])
        self.changed = torch.zeros(actors, dtype=torch.bool, device=device)
        self.data = torch.empty((0, *current_history.shape[1:]), dtype=current_history.dtype, device="cpu")
        self.size = 0

    def record(self, step, current_history):
        if step == 0:
            self.size = 0
            self._append(current_history)
            self.current_rows.copy_(torch.arange(len(self.current_rows), device=self.rows.device))
        else:
            actors = self.changed.nonzero().flatten()
            if actors.numel():
                start = self.size
                self._append(current_history[actors])
                self.current_rows[actors] = torch.arange(start, self.size, device=self.rows.device)
        self.rows[step].copy_(self.current_rows)
        self.changed.zero_()

    def _append(self, histories):
        end = self.size + len(histories)
        if end > len(self.data):
            capacity = max(end, min(2 * len(self.data), self.rows.numel()))
            larger = self.data.new_empty((capacity, *self.data.shape[1:]))
            larger[:self.size].copy_(self.data[:self.size])
            self.data = larger
        self.data[self.size:end].copy_(histories)
        self.size = end

    def batch(self):
        # RL-Games flattens the rollout in actor-major order.
        return PackedEncoderHistory(self.data[:self.size], self.rows.T.flatten().cpu())


def encoder_uniformity(encoded):
    """CALM's pairwise uniformity with an N × N distance matrix in the backward pass."""
    with torch.autocast(device_type=encoded.device.type, enabled=False):
        x = encoded.float()
        squared_norm = x.square().sum(dim=1)
        squared_distance = squared_norm[:, None] + squared_norm[None, :] - 2.0 * (x @ x.T)
        affinity = torch.exp(-2.0 * squared_distance)
        count = x.shape[0]
        return ((affinity.sum() - affinity.diagonal().sum()) / (count * (count - 1))).log()


class RolloutEnv:
    """Expose terminal observations to CALM's critic and reset observations to its actor."""

    def __init__(self, task, policy_device=None):
        self.env = self
        self.task = task
        self.device = torch.device(policy_device or task.device)
        self.next_observation = None
        self.last_done = None

    @property
    def amp_observation_space(self):
        return self.task.amp_observation_space

    def fetch_amp_obs_demo_enc_pair(self, count):
        return self.task.fetch_amp_obs_demo_enc_pair(count)

    def fetch_amp_obs_demo(self, count):
        return self.task.fetch_amp_obs_demo(count)

    def get_env_info(self):
        task = self.task
        action = task.single_action_space
        observation = task.single_observation_space["policy"]
        return {
            # RL-Games rescales actions using these bounds. CALM expects normalized commands.
            "action_space": gym.spaces.Box(-1.0, 1.0, shape=action.shape, dtype=action.dtype),
            "observation_space": gym.spaces.Box(observation.low, observation.high, dtype=observation.dtype),
            "amp_observation_space": task.amp_observation_space,
            "enc_amp_observation_space": task.enc_amp_observation_space,
            "task_obs_size": task.get_task_obs_size(),
        }

    def reset(self, env_ids=None):
        if env_ids is None:
            observation, _ = self.task.reset()
            self.next_observation = observation["policy"].to(self.device)
            self.last_done = None
        return self.next_observation

    def step(self, action):
        # DirectRLEnv reuses extras and only writes final_obs when environments end.
        self.task.extras.pop("final_obs", None)
        observation, reward, terminated, truncated, extras = self.task.step(action.to(self.task.device))
        self.next_observation = observation["policy"].to(self.device)
        done = terminated | truncated
        self.last_done = done.to(self.device)
        terminal = extras.get("final_obs")
        transition = self.next_observation
        if terminal is not None:
            transition = torch.where(self.last_done[:, None], terminal["policy"].to(self.device), transition)
        info = {"amp_obs": extras["amp_obs"].to(self.device), "terminate": terminated.to(self.device)}
        return transition, reward.to(self.device), self.last_done, info

    def get_env_state(self):
        return None

    def set_env_state(self, state):
        return None


class DeviceDataset(AMPDataset):
    _amp_only = frozenset(("amp_obs", "amp_obs_demo", "amp_obs_replay", "enc_amp_obs_demo", "enc_amp_obs_replay"))

    def __init__(self, *args, amp_minibatch_size, pin_host_samples=False, reuse_encoder_outputs=False):
        super().__init__(*args)
        self.amp_minibatch_size = amp_minibatch_size
        self.reuse_encoder_outputs = reuse_encoder_outputs
        self._host_staging = {} if pin_host_samples and torch.device(self.device).type == "cuda" else None
        self._copy_complete = torch.cuda.Event() if self._host_staging is not None else None
        self._copy_pending = False

    def _gather(self, name, value, rows):
        inverse = None
        packed = isinstance(value, PackedEncoderHistory)
        if isinstance(value, ReplaySample):
            value, rows = value.data, value.indices[rows]
        if self._host_staging is None or not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            return value[rows].to(self.device)

        if packed:
            rows, inverse = rows.unique(return_inverse=True)
        staging = self._host_staging.get(name)
        if staging is None or len(staging) < len(rows) or staging.shape[1:] != value.shape[1:] or staging.dtype != value.dtype:
            capacity = len(rows)
            if packed:
                capacity = min(self.minibatch_size, 2 ** (capacity - 1).bit_length())
            staging = self._host_staging[name] = torch.empty((capacity, *value.shape[1:]), dtype=value.dtype, pin_memory=True)
        staging = staging[:len(rows)]
        torch.index_select(value, 0, rows, out=staging)
        # Record each issued copy so a partial minibatch cannot leave the staging area unsafe to reuse.
        result = staging.to(self.device, non_blocking=True)
        self._copy_complete.record(torch.cuda.current_stream(self.device))
        self._copy_pending = True
        if inverse is None:
            return result
        inverse = inverse.to(self.device)
        if name == "enc_amp_obs" and self.reuse_encoder_outputs:
            return PackedEncoderHistory(result, inverse)
        return result.index_select(0, inverse)

    def _get_item(self, idx):
        if self._copy_pending:
            self._copy_complete.synchronize()
            self._copy_pending = False
        start = idx * self.minibatch_size
        end = start + self.minibatch_size
        sample_idx = self._idx_buf[start:end]
        # CALM needs the entire encoder history for PPO. The discriminator uses only the
        # leading AMP samples, so gather those rows directly from the host buffers.
        amp_idx = sample_idx[: self.amp_minibatch_size]
        samples = {
            name: self._gather(name, value, amp_idx if name in self._amp_only else sample_idx)
            for name, value in self.values_dict.items()
            if name not in self.special_names and value is not None
        }
        history = samples.get("enc_amp_obs")
        if isinstance(history, PackedEncoderHistory):
            samples["enc_amp_obs"] = history.data.index_select(0, history.indices)
            samples["enc_amp_obs_index"] = (len(history.data), history.indices)
        if end >= self.batch_size:
            self._shuffle_idx_buf()
        return samples


class LegacyAmpTraining(TrainingRun):
    def __init__(self, name, params):
        config = params["config"]
        params["config"] = dict(config, features={"observer": AlgoObserver()})
        super().__init__(name, params)
        self.bounds_loss_coef = config["bounds_loss_coef"]
        self.clip_actions = config.get("clip_actions", True)
        self._save_intermediate = config.get("save_intermediate", False)
        self.value_mean_std = RunningMeanStd((self.value_size,)).to(self.ppo_device)
        self.rnn_states = None
        self.dataset = DeviceDataset(
            self.batch_size, self.minibatch_size, self.is_discrete, self.is_rnn, self.ppo_device, self.seq_len,
            amp_minibatch_size=self._amp_minibatch_size, pin_host_samples=config.get("low_memory", False),
            reuse_encoder_outputs=config.get("reuse_encoder_outputs", False),
        )

    def _load_config_params(self, params):
        self.seq_len = self.seq_length
        super()._load_config_params(params["config"])

    def _preproc_obs(self, obs_batch):
        obs = super()._preproc_obs(obs_batch)
        return self.running_mean_std(obs) if self.normalize_input else obs

    def _preproc_amp_obs(self, amp_obs):
        return super()._preproc_amp_obs(amp_obs.to(self.ppo_device))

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

    def get_stats_weights(self, model_stats=False):
        stats = super().get_stats_weights()
        if self.normalize_input:
            stats["running_mean_std"] = self.running_mean_std.state_dict()
        if self.normalize_value:
            stats["reward_mean_std"] = self.value_mean_std.state_dict()
        return stats

    def set_stats_weights(self, weights):
        # CALM checkpoints store these separately from the model state_dict.
        if self.normalize_input:
            self.running_mean_std.load_state_dict(weights["running_mean_std"])
        if self.normalize_value:
            self.value_mean_std.load_state_dict(weights["reward_mean_std"])
        if self._normalize_amp_input:
            self._amp_input_mean_std.load_state_dict(weights["amp_input_mean_std"])
        if self.mixed_precision and "scaler" in weights:
            self.scaler.load_state_dict(weights["scaler"])

    def _build_amp_buffers(self):
        super()._build_amp_buffers()
        # The legacy ring allocation is lazy. Keep its existing sampler and replacement order.
        self._amp_obs_demo_buffer._device = "cpu"
        self._amp_replay_buffer._device = "cpu"


class AmpTrainer(LegacyAmpTraining, AMPAgent):
    def __init__(self, params):
        super().__init__("amp", params)

    def load_networks(self, params):
        self.config["network"] = build_amp_model(params)


class CalmTrainer(LegacyAmpTraining, CALMAgent):
    def __init__(self, params):
        super().__init__("calm", params)

    def load_networks(self, params):
        self.config["network"] = build_llc_model(params)

    def _sample_latents(self, count):
        latent, history = super()._sample_latents(count)
        return latent, history.to(self.ppo_device)

    def _update_latents(self):
        task = self.vec_env.task
        if torch.device(task.device) == torch.device(self.ppo_device):
            return super()._update_latents()

        progress = task.progress_buf.to(self.ppo_device)
        indices = (self._latent_reset_steps <= progress).nonzero().flatten()
        if indices.numel():
            self._reset_latents(indices)
            self._latent_reset_steps[indices] += torch.randint_like(
                self._latent_reset_steps[indices], low=self._latent_steps_min, high=self._latent_steps_max,
            )

    def init_tensors(self):
        self._encoder_history = None
        self._recording_encoder_history = False
        if not self.config.get("low_memory", False):
            return super().init_tensors()

        # Initialize the original AMP rollout, then add CALM's latent and history fields.
        super(CALMAgent, self).init_tensors()
        storage = self.experience_buffer.tensor_dict
        shape = self.experience_buffer.obs_base_shape
        enc_shape = self._enc_amp_observation_space.shape
        storage["calm_latents"] = torch.zeros(shape + (self._latent_dim,), device=self.ppo_device)
        self._calm_latents = torch.zeros((shape[-1], self._latent_dim), device=self.ppo_device)
        self._enc_amp_obs = torch.zeros((shape[-1],) + enc_shape, device=self.ppo_device)
        self.tensor_list.append("calm_latents")
        if self.config.get("pack_encoder_history", False) and not self.is_rnn:
            self._encoder_history = EncoderHistoryRollout(self.horizon_length, self._enc_amp_obs)
        else:
            storage["enc_amp_obs"] = torch.zeros(shape + enc_shape, device="cpu")
            self.tensor_list.append("enc_amp_obs")
        self._latent_reset_steps = torch.zeros(shape[-1], dtype=torch.int32, device=self.ppo_device)
        self._reset_latent_step_count(torch.arange(shape[-1], device=self.ppo_device))

    def play_steps(self):
        if self._encoder_history is None:
            return super().play_steps()
        self._recording_encoder_history = True
        try:
            batch = super().play_steps()
            batch["enc_amp_obs"] = self._encoder_history.batch()
            return batch
        finally:
            self._recording_encoder_history = False

    def _record_encoder_history(self, step):
        if self._encoder_history is None:
            super()._record_encoder_history(step)
        else:
            self._encoder_history.record(step, self._enc_amp_obs)

    def _initial_rollout_reset_indices(self):
        # The native step already reset these environments. Start their new episodes with fresh latents.
        done = self.vec_env.last_done
        return [] if done is None else done.nonzero(as_tuple=True)[0][::self.num_agents]

    def _reset_latents(self, env_ids):
        super()._reset_latents(env_ids)
        if self._recording_encoder_history:
            self._encoder_history.changed[env_ids] = True

    def _store_replay_amp_obs(self, amp_obs, enc_amp_obs):
        if not isinstance(enc_amp_obs, PackedEncoderHistory) and enc_amp_obs.device.type != "cpu":
            return super()._store_replay_amp_obs(amp_obs, enc_amp_obs)
        if amp_obs.shape[0] == 0:
            return
        buffer = self._amp_replay_buffer
        capacity = buffer.get_buffer_size()
        if buffer.get_total_count() > capacity:
            keep = torch.bernoulli(amp_obs.new_full((amp_obs.shape[0],), self._amp_replay_keep_prob)).bool()
            amp_obs, enc_amp_obs = amp_obs[keep], enc_amp_obs[keep.cpu()]
        if amp_obs.shape[0] > capacity:
            selected = torch.randperm(amp_obs.shape[0])[:capacity]
            amp_obs, enc_amp_obs = amp_obs[selected], enc_amp_obs[selected]
        if isinstance(enc_amp_obs, PackedEncoderHistory):
            enc_amp_obs = enc_amp_obs[:]
        buffer.store({"amp_obs": amp_obs, "enc_amp_obs": enc_amp_obs})

    def _sample_amp_buffer(self, buffer, count):
        # The demo/replay rings stay read-only until all PPO minibatches have been consumed.
        return buffer.sample(count, deferred=self.config.get("low_memory", False) and not self.is_rnn)

    def _eval_policy_enc(self, amp_obs, history_index):
        if history_index is None:
            return super()._eval_policy_enc(amp_obs, history_index)

        # AMP normalization has already processed the full minibatch in the original order.
        count, indices = history_index
        positions = torch.arange(len(indices), device=indices.device)
        first = indices.new_full((count,), len(indices))
        first.scatter_reduce_(0, indices, positions, reduce="amin")
        return self._eval_enc(amp_obs.index_select(0, first)).index_select(0, indices)

    def _enc_reg_loss(self):
        enc_obs, _ = self._fetch_amp_obs_demo(self._amp_minibatch_size)
        encoded = self._eval_enc(self._preproc_amp_obs(enc_obs))
        uniformity = encoder_uniformity(encoded)

        _, _, first_obs, _, second_obs = self.vec_env.task.fetch_amp_obs_demo_pair(self._amp_minibatch_size)
        first = self._eval_enc(self._preproc_amp_obs(first_obs))
        second = self._eval_enc(self._preproc_amp_obs(second_obs))
        return {"enc_reg_loss": calm_agent.align_loss(first, second) + 0.5 * uniformity}

    @torch.no_grad()
    def _diagnostic_encoder_uniformity(self, encoding):
        with torch.autocast(device_type=encoding.device.type, enabled=False):
            encoding = encoding.float()
            count = encoding.shape[0]
            # Held latents repeat throughout a rollout. Group only identical encoded rows
            # and count their multiplicities in the same off-diagonal pair statistic.
            encoding = encoding[encoding[:, 0].argsort(stable=True)]
            changes = (encoding[1:] != encoding[:-1]).any(dim=1).nonzero().flatten() + 1
            starts = torch.cat((changes.new_zeros(1), changes))
            weights = torch.diff(starts, append=starts.new_full((1,), count)).to(encoding.dtype)
            encoding = encoding[starts]

            squared_norm = encoding.square().sum(dim=1)
            total = encoding.new_zeros(())
            blocks = zip(encoding.split(1024), squared_norm.split(1024), weights.split(1024), strict=True)
            for block, norms, row_weights in blocks:
                distance = norms[:, None] + squared_norm[None, :] - 2.0 * (block @ encoding.T)
                affinity = distance.clamp_min_(0.0).mul_(-2.0).exp_()
                total += torch.dot(row_weights, affinity @ weights)
            return ((total - count) / (count * (count - 1))).log()
