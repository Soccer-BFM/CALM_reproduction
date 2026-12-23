"""Bridge CALM's original network and checkpoint format to the current RL-Games."""

from pathlib import Path

import torch
import yaml
from rl_games.algos_torch.models import ModelA2CContinuousLogStd
from rl_games.algos_torch.running_mean_std import RunningMeanStd

from .legacy import learning_module

calm_models = learning_module("calm_models")
calm_network_builder = learning_module("calm_network_builder")
amp_models = learning_module("amp_models")
amp_network_builder = learning_module("amp_network_builder")
hrl_network_builder = learning_module("hrl_network_builder")


class CalmModel(calm_models.ModelCALMContinuous):
    class Network(calm_models.ModelCALMContinuous.Network):
        def __init__(self, network, *, obs_shape, value_size):
            # The original agents own the normalizers and apply them around this model.
            ModelA2CContinuousLogStd.Network.__init__(
                self, network, obs_shape=obs_shape, normalize_input=False, normalize_value=False, value_size=value_size
            )

    def build(self, config):
        net = self.network_builder.build("calm", **config)
        return self.Network(net, obs_shape=config["input_shape"], value_size=config.get("value_size", 1))


class AmpModel(amp_models.ModelAMPContinuous):
    class Network(amp_models.ModelAMPContinuous.Network):
        def __init__(self, network, *, obs_shape, value_size):
            ModelA2CContinuousLogStd.Network.__init__(
                self, network, obs_shape=obs_shape, normalize_input=False, normalize_value=False, value_size=value_size
            )

    def build(self, config):
        net = self.network_builder.build("amp", **config)
        return self.Network(net, obs_shape=config["input_shape"], value_size=config.get("value_size", 1))


def read_params(path: Path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)["params"]


def build_llc_model(params):
    builder = calm_network_builder.CALMBuilder()
    builder.load(params["network"])
    return CalmModel(builder)


def build_amp_model(params):
    builder = amp_network_builder.AMPBuilder()
    builder.load(params["network"])
    return AmpModel(builder)


def build_hlc_model(params):
    builder = hrl_network_builder.HRLBuilder()
    builder.load(params["network"])
    return ModelA2CContinuousLogStd(builder)


class Policy:
    """Deterministic inference with the normalization stored by the original agents."""

    def __init__(self, checkpoint, params, *, device, level="llc"):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        stats = weights["running_mean_std"]
        obs_shape = tuple(stats["running_mean"].shape)
        action_count = weights["model"]["a2c_network.mu.weight"].shape[0]
        config = {"input_shape": obs_shape, "actions_num": action_count, "value_size": 1, "num_seqs": 1}

        self.level = level
        self.device = torch.device(device)
        self.action_size = action_count
        self.obs_norm = RunningMeanStd(obs_shape).to(self.device).eval()
        self.obs_norm.load_state_dict(stats, strict=True)
        self.value_norm = RunningMeanStd((1,)).to(self.device).eval()
        self.value_norm.load_state_dict(weights["reward_mean_std"], strict=True)

        if level in ("llc", "amp"):
            amp_shape = tuple(weights["amp_input_mean_std"]["running_mean"].shape)
            self.amp_norm = RunningMeanStd(amp_shape).to(self.device).eval()
            self.amp_norm.load_state_dict(weights["amp_input_mean_std"], strict=True)
            config.update(amp_input_shape=(amp_shape[0] * 10,), amp_obs_steps=10)
            if level == "llc":
                self.latent_size = params["config"]["latent_dim"]
                config["calm_latent_shape"] = (self.latent_size,)
                model = build_llc_model(params).build(config)
            else:
                model = build_amp_model(params).build(config)
        elif level == "hlc":
            self.latent_size = action_count
            model = build_hlc_model(params).build(config)
        else:
            raise ValueError(f"Unknown policy level {level!r}.")

        model.load_state_dict(weights["model"], strict=True)
        self.network = model.a2c_network.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, history):
        return self.network.eval_enc(self._normalize_history(history))

    def _normalize_history(self, history):
        return self.amp_norm(history.reshape(-1, self.amp_norm.running_mean.numel())).reshape_as(history)

    @torch.inference_mode()
    def amp_reward(self, history, scale):
        probability = self.network.eval_disc(self._normalize_history(history)).sigmoid()
        return -(1.0 - probability).clamp_min(0.0001).log() * scale

    @torch.inference_mode()
    def action(self, observation, latent=None):
        obs = self.obs_norm(observation)
        if self.level == "llc":
            action, _ = self.network.eval_actor(obs, latent)
        else:
            action, _, _, _ = self.network({"obs": obs})
        return action.clamp(-1.0, 1.0)
