"""Run a pretrained PhysicsFC skill headlessly and optionally record UniLab playback."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from rl_games.algos_torch.running_mean_std import RunningMeanStd

from .rollout import open_rollout
from .tasks import ROOT, SKILLS

from learning import calm_network_builder, hrl_network_builder


def load_policy(path, kind, device, input_size, action_size, **network_options):
    config_path = ROOT / "calm/data/cfg/train/rlg" / f"{kind}_humanoid.yaml"
    with config_path.open() as source:
        params = yaml.safe_load(source)["params"]
    builder = calm_network_builder.CALMBuilder() if kind == "calm" else hrl_network_builder.HRLBuilder()
    builder.load(params["network"])
    network = builder.build(kind, input_shape=(input_size,), actions_num=action_size, **network_options)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    # The archived RL-Games wrapper stores the same networks under a2c_network.
    prefix = "a2c_network."
    network.load_state_dict({
        name.removeprefix(prefix): value
        for name, value in checkpoint["model"].items() if name.startswith(prefix)
    })
    normalizer = RunningMeanStd((input_size,))
    normalizer.load_state_dict(checkpoint["running_mean_std"])
    return network.to(device).eval(), normalizer.to(device).eval(), params["config"]


@contextmanager
def recorder(physics, output, dt):
    import imageio.v2 as imageio
    import mujoco

    output.parent.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(physics.model_file)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 4.0, 130, -22
    with mujoco.Renderer(model, width=640, height=480) as renderer, imageio.get_writer(output, fps=1 / dt) as writer:
        def frame():
            data.qpos[:] = physics.io.read_state_sensors()["qpos"][0].cpu().numpy()
            mujoco.mj_forward(model, data)
            root = physics.roots[0, 0, :3].cpu().numpy()
            camera.lookat[:] = root
            camera.lookat[2] = max(root[2], 0.45)
            renderer.update_scene(data, camera)
            writer.append_data(renderer.render())

        yield frame


@torch.inference_mode()
def play(args, env):
    task = env.task
    llc_obs_size = task.num_obs - task.get_task_obs_size()
    with (ROOT / "calm/data/cfg/train/rlg/calm_humanoid.yaml").open() as source:
        latent_dim = yaml.safe_load(source)["params"]["config"]["latent_dim"]
    llc, normalize_llc, _ = load_policy(
        args.llc_checkpoint, "calm", task.device, llc_obs_size, task.num_actions,
        calm_latent_shape=(latent_dim,), amp_input_shape=(task.get_num_amp_obs(),),
        amp_obs_steps=task._num_amp_obs_steps,
    )
    hlc, normalize_hlc, cfg = load_policy(args.checkpoint, "hrl", task.device, task.num_obs, latent_dim)
    obs = env.reset()
    video = recorder(task.physics, args.output, task.dt) if args.output else nullcontext()
    ended = 0
    total_reward = 0.0
    with video as record:
        for _ in range(args.steps):
            latent = F.normalize(hlc({"obs": normalize_hlc(obs)})[0], dim=-1)
            for _ in range(cfg["llc_steps"]):
                action, _ = llc.eval_actor(normalize_llc(obs[:, :llc_obs_size]), latent)
                obs, reward, done, _ = env.step(action.clamp(-1.0, 1.0))
                if not all(torch.isfinite(x).all() for x in (latent, action, obs, reward)):
                    raise RuntimeError("Non-finite policy transition")
                total_reward += reward.mean().item()
                if record:
                    record()
                rows = done.nonzero().flatten()
                ended += rows.numel()
                if rows.numel():
                    obs = env.reset(rows)
    frames = args.steps * cfg["llc_steps"]
    print(f"PASS {args.skill}: {frames} steps, {ended} completed episodes, mean step reward={total_reward / frames:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True, choices=[skill for skill in SKILLS if skill != "llc"])
    parser.add_argument("--backend", choices=["isaaclab", "unilab"], default="unilab")
    parser.add_argument("--motion", required=True, help="Poselib motion or manifest for the environment")
    parser.add_argument("--llc-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sti-file")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Optional offscreen MP4 for UniLab")
    args = parser.parse_args()
    if args.steps < 1 or (args.output and args.backend != "unilab"):
        parser.error("Use a positive number of steps. MP4 output requires UniLab.")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with open_rollout(args.backend, args.skill, 1, args.motion, args.device, args.sti_file) as env:
        play(args, env)


if __name__ == "__main__":
    main()
