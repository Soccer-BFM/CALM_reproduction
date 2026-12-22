"""Train the original CALM low-level controller or one PhysicsFC skill."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from .rollout import open_rollout
from .tasks import ROOT, SKILLS, validate_motion_path

from learning import calm_agent, calm_models, calm_network_builder, hrl_agent, hrl_models, hrl_network_builder
from rl_games.algos_torch import model_builder
from rl_games.torch_runner import Runner


def read_yaml(path):
    with path.open() as source:
        return yaml.safe_load(source)


def train(args, env):
    config_root = ROOT / "calm/data/cfg/train/rlg"
    llc_config = config_root / "calm_humanoid.yaml"
    train_cfg = read_yaml(llc_config if args.skill == "llc" else config_root / "hrl_humanoid.yaml")
    config = train_cfg["params"]["config"]
    config["seq_length"] = config.pop("seq_len")
    config.update(
        name=args.skill, num_actors=args.num_envs, train_dir=str(Path(args.output).resolve()),
        device=args.device, torch_compile=False,
        mixed_precision=config["mixed_precision"] and args.device.startswith("cuda"),
    )
    train_cfg["params"]["seed"] = args.seed
    if args.max_epochs is not None:
        config["max_epochs"] = args.max_epochs
    if args.minibatch_size is not None:
        config["minibatch_size"] = args.minibatch_size
    if args.smoke:
        config.update(max_epochs=1, horizon_length=4, minibatch_size=args.num_envs * 4, mini_epochs=1,
                      amp_minibatch_size=4, amp_batch_size=4, amp_obs_demo_buffer_size=16,
                      amp_replay_buffer_size=16, save_frequency=0)
        config["enable_eps_greedy"] = False
    if args.skill == "llc":
        config["amp_minibatch_size"] = min(config["minibatch_size"], config["amp_minibatch_size"])
    else:
        config["llc_config"] = str(llc_config)
        config["llc_checkpoint"] = str(Path(args.llc_checkpoint).resolve())
    if (config["horizon_length"] * args.num_envs) % config["minibatch_size"]:
        raise ValueError("minibatch-size must divide horizon length × num-envs")

    if args.skill == "llc":
        algo, model, network = "calm", calm_models.ModelCALMContinuous, calm_network_builder.CALMBuilder
        agent = calm_agent.CALMAgent
    else:
        algo, model, network = "hrl", hrl_models.ModelHRLContinuous, hrl_network_builder.HRLBuilder
        agent = hrl_agent.HRLAgent
    model_builder.register_model("calm", calm_models.ModelCALMContinuous)
    model_builder.register_network("calm", calm_network_builder.CALMBuilder)
    if algo == "hrl":
        model_builder.register_model(algo, model)
        model_builder.register_network(algo, network)
    runner = Runner()
    runner.algo_factory.register_builder(algo, lambda base_name, params: agent(base_name, params))
    runner.load(train_cfg)
    # Runner deep-copies YAML. The live simulator must be attached after that operation.
    runner.params["config"].update(env_info=env.get_env_info(), vec_env=env)
    runner.run({"train": True, "play": False, "checkpoint": args.checkpoint})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["isaaclab", "unilab"], default="unilab")
    parser.add_argument("--skill", choices=SKILLS, default="llc")
    parser.add_argument("--motion", required=True)
    parser.add_argument("--sti-file")
    parser.add_argument("--llc-checkpoint")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--output", default="runs/physicsfc")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Check required files and exit before creating a simulator")
    args = parser.parse_args()
    if args.skill != "llc" and not args.llc_checkpoint:
        parser.error("Skill training requires --llc-checkpoint")
    if args.skill == "trap" and not (args.sti_file or args.smoke):
        parser.error("Trap training requires --sti-file with the STI initialization state")
    if args.num_envs < 2:
        parser.error("Training requires at least two environments")
    try:
        args.motion = str(validate_motion_path(args.motion))
        for option in ("llc_checkpoint", "checkpoint", "sti_file"):
            path = getattr(args, option)
            if path and not Path(path).is_file():
                raise ValueError(f"Missing --{option.replace('_', '-')}: {path}")
    except ValueError as error:
        parser.error(str(error))
    if args.validate_only:
        print(f"Training inputs are present for {args.skill}")
        return
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with open_rollout(args.backend, args.skill, args.num_envs, args.motion, args.device, args.sti_file) as env:
        train(args, env)


if __name__ == "__main__":
    main()
