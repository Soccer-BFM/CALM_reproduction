"""Train CALM on Isaac Lab 3.0 and OvPhysX."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch
from isaaclab.app.sim_launcher import launch_simulation
from rl_games.common.tr_helpers import DefaultRewardsShaper

from calm_isaaclab.algorithms.models import read_params
from calm_isaaclab.algorithms.trainer import AmpTrainer, CalmTrainer, RolloutEnv
from calm_isaaclab.environments.digital_human.humanoid_amp import HumanoidAmpEnv, make_amp_humanoid_cfg
from calm_isaaclab.environments.digital_human.humanoid_getup import HumanoidGetupEnv, make_getup_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings


def main():
    project = Path(__file__).resolve().parents[1]
    data = project / "calm/data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("llc", "hlc", "amp"), default="llc")
    parser.add_argument(
        "--task", choices=("heading-conditioned", "heading", "reach", "location", "strike", "block"),
        help="Task for HLC training.",
    )
    parser.add_argument("--llc-checkpoint", type=Path, help="Frozen low-level checkpoint for HLC training.")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--minibatch-size", type=int)
    parser.add_argument(
        "--low-memory", action="store_true",
        help="Keep encoder rollouts in host memory and transfer only the rows needed by each update.",
    )
    parser.add_argument("--sim-device", default=None, help="CUDA device for OvPhysX, e.g. cuda:0.")
    parser.add_argument("--policy-device", default=None, help="CUDA device for PPO, e.g. cuda:1.")
    parser.add_argument("--keep-checkpoints", type=int, help="Number of numbered checkpoints to retain.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--simulation", type=Path, default=project / "configs/simulation/ovphysx.yaml")
    parser.add_argument("--humanoid", type=Path)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--train-config", type=Path)
    parser.add_argument("--output", type=Path, default=project / "runs")
    parser.add_argument("--name")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--track", action="store_true", help="Record training metrics with Weights & Biases.")
    parser.add_argument("--wandb-project-name", "--wandb_project_name", default="amp_training")
    parser.add_argument("--wandb-run-name", "--wandb_run_name", help="Defaults to --name when provided.")
    parser.add_argument("--wandb-mode", choices=("offline", "online"), default="offline")
    args = parser.parse_args()

    if args.num_envs < 1 or (args.keep_checkpoints is not None and args.keep_checkpoints < 1):
        parser.error("--num-envs and --keep-checkpoints must be positive.")
    if args.task and args.level != "hlc":
        parser.error("--task requires --level hlc.")
    for name in (args.sim_device, args.policy_device):
        if name and (torch.device(name).type != "cuda" or torch.device(name).index not in range(torch.cuda.device_count())):
            parser.error(f"Expected a visible CUDA device index, got {name}.")

    motion_dir = data / "motions/reallusion_sword_shield"
    train_dir = data / "cfg/train/rlg"
    if args.level == "llc":
        make_cfg = make_getup_humanoid_cfg
        env_type = HumanoidGetupEnv
        humanoid = args.humanoid or data / "cfg/humanoid_calm_sword_shield_getup.yaml"
        motion = args.motion or motion_dir / "dataset_reallusion_sword_shield.yaml"
        train_config = args.train_config or train_dir / "calm_humanoid.yaml"
    elif args.level == "amp":
        make_cfg, env_type = make_amp_humanoid_cfg, HumanoidAmpEnv
        humanoid = args.humanoid or data / "cfg/humanoid_sword_shield.yaml"
        motion = args.motion or motion_dir / "RL_Avatar_Atk_2xCombo01_Motion.npy"
        train_config = args.train_config or train_dir / "amp_humanoid.yaml"
    else:
        if args.llc_checkpoint is None:
            parser.error("--level hlc requires --llc-checkpoint.")
        from calm_isaaclab.algorithms.heading_trainer import HeadingTrainer
        from calm_isaaclab.environments.digital_human.humanoid_block import HumanoidBlockEnv, make_block_cfg
        from calm_isaaclab.environments.digital_human.humanoid_heading import HumanoidHeadingEnv, make_heading_cfg
        from calm_isaaclab.environments.digital_human.humanoid_heading_conditioned import (
            HumanoidHeadingConditionedEnv, make_heading_conditioned_cfg,
        )
        from calm_isaaclab.environments.digital_human.humanoid_position import (
            HumanoidLocationEnv, HumanoidReachEnv, make_location_cfg, make_reach_cfg,
        )
        from calm_isaaclab.environments.digital_human.humanoid_strike import HumanoidStrikeEnv, make_strike_cfg

        task_name = args.task or "heading-conditioned"
        make_cfg, env_type = {
            "heading-conditioned": (make_heading_conditioned_cfg, HumanoidHeadingConditionedEnv),
            "heading": (make_heading_cfg, HumanoidHeadingEnv),
            "reach": (make_reach_cfg, HumanoidReachEnv),
            "location": (make_location_cfg, HumanoidLocationEnv),
            "strike": (make_strike_cfg, HumanoidStrikeEnv),
            "block": (make_block_cfg, HumanoidBlockEnv),
        }[task_name]
        style_conditioned = task_name == "heading-conditioned"
        humanoid = args.humanoid or data / "cfg" / f"humanoid_sword_shield_{task_name.replace('-', '_')}.yaml"
        if style_conditioned:
            motion = args.motion or motion_dir / "dataset_reallusion_sword_shield_fsm_movements.yaml"
            train_config = args.train_config or train_dir / "hrl_humanoid_style_control.yaml"
        else:
            motion = args.motion or motion_dir / "RL_Avatar_Idle_Ready_Motion.npy"
            train_config = args.train_config or train_dir / "hrl_humanoid.yaml"

    params = read_params(train_config)
    train = params["config"]
    minibatch = args.minibatch_size
    if minibatch is None:
        minibatch = min(train["minibatch_size"], args.num_envs * train["horizon_length"])
    if not train.get("amp_minibatch_size", 1) <= minibatch or (args.num_envs * train["horizon_length"]) % minibatch:
        parser.error("The PPO minibatch must divide num_envs × horizon and cover the AMP minibatch.")
    if args.max_iterations is not None:
        if args.max_iterations < 1:
            parser.error("--max-iterations must be positive.")
        train["max_epochs"] = args.max_iterations
    train.update(
        num_actors=args.num_envs, minibatch_size=minibatch, train_dir=str(args.output), low_memory=args.low_memory,
        reward_shaper=DefaultRewardsShaper(**train["reward_shaper"]),
    )
    if args.name:
        train["full_experiment_name"] = args.name

    settings = OvPhysxSettings.from_yaml(args.simulation, visualizer="headless")
    if args.sim_device is not None:
        settings = replace(settings, simulation=settings.simulation.replace(device=args.sim_device))
    cfg = make_cfg(project, humanoid, settings, motion, num_envs=args.num_envs, seed=args.seed)
    with launch_simulation(cfg), ExitStack() as resources:
        task = env_type(cfg, settings)
        resources.callback(task.close)
        if args.track:
            import wandb

            args.output.mkdir(parents=True, exist_ok=True)
            # Initialize before RL-Games creates its TensorBoard writer.
            resources.enter_context(wandb.init(
                project=args.wandb_project_name,
                name=args.wandb_run_name or args.name,
                mode=args.wandb_mode,
                dir=str(args.output.resolve()),
                sync_tensorboard=True,
                save_code=False,
                config={
                    "level": args.level,
                    "task": task_name if args.level == "hlc" else type(task).__name__,
                    "seed": args.seed,
                    "num_envs": args.num_envs,
                    "horizon_length": train["horizon_length"],
                    "max_iterations": train["max_epochs"],
                    "minibatch_size": minibatch,
                    "amp_minibatch_size": train.get("amp_minibatch_size"),
                    "low_memory": args.low_memory,
                    "sim_device": str(task.device),
                    "policy_device": str(args.policy_device or task.device),
                },
            ))
        if args.level in ("llc", "amp"):
            env = RolloutEnv(task, args.policy_device)
            train.update(vec_env=env, env_info=env.get_env_info(), device=str(env.device))
            trainer = (AmpTrainer if args.level == "amp" else CalmTrainer)(params)
        else:
            trainer = HeadingTrainer(
                params, train_dir / "calm_humanoid.yaml", args.llc_checkpoint, task, args.policy_device or task.device,
                style_conditioned=style_conditioned,
            )
        trainer.run(resume=args.resume, keep_checkpoints=args.keep_checkpoints)


if __name__ == "__main__":
    main()
