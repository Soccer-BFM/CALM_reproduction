"""Compare published CALM inference with the upstream builders on fixed inputs."""

from pathlib import Path

import torch

from calm_isaaclab.algorithms.legacy import learning_module
from calm_isaaclab.algorithms.models import Policy, read_params

DATA = Path(__file__).resolve().parents[2] / "calm/data"


def load_reference(builder, params, weights, obs_size, action_size, **network_config):
    builder.load(params["network"])
    network = builder.build("calm", input_shape=(obs_size,), actions_num=action_size,
                            value_size=1, num_seqs=1, **network_config)
    network.load_state_dict({key.removeprefix("a2c_network."): value for key, value in weights["model"].items()
                             if key.startswith("a2c_network.")}, strict=True)
    return network.eval()


def normalize(values, stats):
    return ((values - stats["running_mean"].float()) / (stats["running_var"].float() + 1e-5).sqrt()).clamp(-5, 5)


@torch.inference_mode()
def test_published_llc_checkpoint_matches_the_original_builder():
    checkpoint = DATA / "models/calm_llc_reallusion_sword_shield.pth"
    params = read_params(DATA / "cfg/train/rlg/calm_humanoid.yaml")
    policy = Policy(checkpoint, params, device="cpu")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reference = load_reference(
        learning_module("calm_network_builder").CALMBuilder(), params, weights, 253, 31,
        amp_input_shape=(1400,), amp_obs_steps=10, calm_latent_shape=(64,),
    )
    generator = torch.Generator().manual_seed(42)
    raw_observation = torch.randn((16, 253), generator=generator)
    raw_history = torch.randn((16, 60, 140), generator=generator)
    observation = normalize(raw_observation, weights["running_mean_std"])
    history = normalize(raw_history, weights["amp_input_mean_std"]).flatten(1)
    amp = history[:, :1400].contiguous()
    latent = reference.eval_enc(history)
    mu, sigma = reference.eval_actor(observation, latent)
    disc = reference.eval_disc(amp)

    torch.testing.assert_close(policy.obs_norm(raw_observation), observation, rtol=0, atol=0)
    torch.testing.assert_close(policy.encode(raw_history.flatten(1)), latent, rtol=0, atol=0)
    torch.testing.assert_close(policy.action(raw_observation, latent), mu.clamp(-1, 1), rtol=0, atol=0)
    torch.testing.assert_close(policy.network.eval_actor(observation, latent), (mu, sigma), rtol=0, atol=0)
    torch.testing.assert_close(policy.network.eval_critic(observation, latent),
                               reference.eval_critic(observation, latent), rtol=0, atol=0)
    torch.testing.assert_close(policy.network.eval_disc(amp), disc, rtol=0, atol=0)
    torch.testing.assert_close(policy.network.eval_conditional_disc(amp, latent.flip(0)),
                               reference.eval_conditional_disc(amp, latent.flip(0)), rtol=0, atol=0)
    raw_amp = raw_history[:, :10].reshape(16, 1400)
    torch.testing.assert_close(policy.amp_reward(raw_amp, 2.0),
                               -(1.0 - disc.sigmoid()).clamp_min(0.0001).log() * 2.0, rtol=0, atol=0)


@torch.inference_mode()
def test_published_hlc_checkpoint_matches_the_original_builder():
    checkpoint = DATA / "models/calm_hlc_precision_trained_reallusion_sword_shield.pth"
    params = read_params(DATA / "cfg/train/rlg/hrl_humanoid_style_control.yaml")
    policy = Policy(checkpoint, params, device="cpu", level="hlc")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    obs_size = weights["running_mean_std"]["running_mean"].numel()
    reference = load_reference(learning_module("hrl_network_builder").HRLBuilder(), params, weights, obs_size, 64)
    raw_observation = torch.randn((16, obs_size), generator=torch.Generator().manual_seed(43))
    observation = normalize(raw_observation, weights["running_mean_std"])
    mu, sigma, value, _ = reference({"obs": observation})

    torch.testing.assert_close(policy.obs_norm(raw_observation), observation, rtol=0, atol=0)
    torch.testing.assert_close(policy.action(raw_observation), mu.clamp(-1, 1), rtol=0, atol=0)
    torch.testing.assert_close(policy.network({"obs": observation})[:3], (mu, sigma, value), rtol=0, atol=0)
