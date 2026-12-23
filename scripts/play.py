"""Run the digital human in a standalone OvPhysX viewer or headless."""

import argparse
import json
import time
from dataclasses import replace
from itertools import count
from pathlib import Path

import torch
import yaml
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.algorithms.playback_registry import PLAYERS, TASKS, profile_paths, scene_task_builder
from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, make_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, default=project / "configs/simulation/ovphysx.yaml")
    parser.add_argument("--humanoid", type=Path)
    parser.add_argument("--visualizer", choices=("headless", "rerun", "viser"))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", choices=TASKS, help="Select a registered CALM playback task.")
    parser.add_argument("--interactive", action="store_true", help="Open Viser with live CALM controls.")
    parser.add_argument("--port", type=int, default=8080, help="Local port for interactive Viser.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--motion", type=Path, help="Repeat poses from an original .npy clip or CALM YAML manifest.")
    mode.add_argument("--profile", type=Path, help="Run a checkpoint from playback config YAML.")
    mode.add_argument("--amp-checkpoint", type=Path, help="Evaluate an original AMP baseline checkpoint.")
    mode.add_argument("--fsm", choices=("location", "strike"), help="Run an original CALM FSM using the released policies.")
    parser.add_argument("--amp-motion", type=Path, help="Reference motion used to initialize AMP episodes.")
    parser.add_argument("--checkpoint", type=Path, help="Override the LLC checkpoint in the profile.")
    parser.add_argument("--hlc-checkpoint", type=Path, help="Override the precision-trained HLC used by the FSM.")
    parser.add_argument("--hierarchical", action="store_true", help="Run the profile's HLC with the LLC.")
    parser.add_argument("--perturb", action="store_true", help="Run the profile in the original CALM robustness task.")
    parser.add_argument("--perturb-no-launch", action="store_true", help="Keep the perturbation scene but disable launches.")
    parser.add_argument("--perturb-report", type=Path, help="Save perturbation contact, recovery and stability counts as JSON.")
    parser.add_argument("--perturb-substeps", type=int, help="Set physics steps per control step for perturbation playback.")
    parser.add_argument("--trace", type=Path, help="Save an .npz with states and policy outputs.")
    parser.add_argument("--motion-id", type=int, default=0, help="First clip index for manifest playback.")
    args = parser.parse_args()

    if min(args.steps, args.num_envs) < 1:
        parser.error("--num-envs and --steps must be positive.")
    if args.interactive:
        if args.visualizer not in (None, "viser") or args.num_envs != 1:
            parser.error("Interactive playback uses Viser and one environment.")
        if args.perturb or args.trace or args.humanoid or args.checkpoint or args.hlc_checkpoint:
            parser.error("Use a playback profile to configure interactive playback.")
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535.")
        args.visualizer = "viser"
        if args.task is None and not (args.motion or args.amp_checkpoint or args.fsm or args.profile or args.hierarchical):
            args.task = "HumanoidAMPGetup"
        if args.task is None:
            parser.error("Choose an interactive --task and optionally a compatible --profile.")
    if args.task:
        spec = TASKS[args.task]
        if args.motion or args.amp_checkpoint or args.fsm or (args.profile and spec.player == "hrl_fsm"):
            parser.error("--task selects the player. Use --profile only for LLC or HLC tasks.")
        if args.hierarchical and spec.player != "hrl":
            parser.error(f"{args.task} does not use --hierarchical profile playback.")
        try:
            args = task_arguments(project, args, args.task, args.profile)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            parser.error(str(exc))
    if args.profile is None and (args.hierarchical or args.perturb):
        parser.error("--hierarchical and --perturb require --profile.")
    if (args.perturb_no_launch or args.perturb_report or args.perturb_substeps is not None) and not args.perturb:
        parser.error("--perturb-no-launch, --perturb-report and --perturb-substeps require --perturb.")
    if args.perturb_substeps is not None and args.perturb_substeps < 1:
        parser.error("--perturb-substeps must be positive.")
    if args.checkpoint and not (args.profile or args.fsm):
        parser.error("--checkpoint requires --profile or --fsm.")
    if args.hlc_checkpoint and not args.fsm:
        parser.error("--hlc-checkpoint requires --fsm.")
    if args.trace and not (args.profile or args.motion or args.amp_checkpoint or args.fsm):
        parser.error("--trace requires a motion or policy playback mode.")
    if args.amp_motion and not args.amp_checkpoint:
        parser.error("--amp-motion requires --amp-checkpoint.")

    if not args.interactive:
        try:
            run_playback(project, args)
        except ValueError as exc:
            parser.error(str(exc))
        return
    last_ready = None
    error = None
    while True:
        try:
            request = run_playback(project, args, error)
        except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
            if last_ready is None:
                raise
            error = f"Could not load {args.task}: {exc}"
            args, last_ready = last_ready, None
            continue
        if request is None:
            return
        last_ready, error = args, None
        task, profile_path = request
        try:
            args = task_arguments(project, args, task, profile_path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            error = f"Could not load {task}: {exc}"
            last_ready = None


def task_arguments(project, args, task, profile):
    spec = TASKS[task]
    if spec.player == "hrl_fsm":
        return argparse.Namespace(**(vars(args) | {
            "task": task, "profile": None, "fsm": spec.mode, "hierarchical": False,
        }))
    if profile is None:
        paths = profile_paths(project, task)
        if not paths:
            raise ValueError(f"No local playback weights are available for {task}.")
        profile = paths[0]
    if spec.player == "hrl":
        data = yaml.safe_load(profile.read_text(encoding="utf-8"))
        if data.get("task", "heading-conditioned") != spec.mode:
            raise ValueError(f"{profile} does not match {task}.")
    return argparse.Namespace(**(vars(args) | {
        "task": task, "profile": profile, "fsm": None, "hierarchical": spec.player == "hrl",
    }))


def run_playback(project, args, interactive_error=None):
    data = project / "calm/data"
    humanoid = args.humanoid or data / "cfg/humanoid.yaml"
    scene_task = None
    if args.profile is not None:
        from calm_isaaclab.algorithms.playback import SCENE_TASK_SIZES

        profile = yaml.safe_load(args.profile.read_text(encoding="utf-8"))
        humanoid = args.profile.parent / profile["humanoid"]
        if args.hierarchical and profile.get("task") in SCENE_TASK_SIZES:
            scene_task = profile["task"]
    if scene_task and args.perturb:
        raise ValueError("Block and Strike profiles already define an object-interaction scene.")

    settings = OvPhysxSettings.from_yaml(args.simulation, visualizer=args.visualizer)
    if args.interactive:
        from calm_isaaclab.algorithms.viser_playback import PlaybackVisualizer

        visualizer = settings.simulation.visualizer_cfgs[0]
        visualizer.class_type = PlaybackVisualizer
        visualizer.port = args.port
        visualizer.eye = (3.5, -4.0, 2.5)
        visualizer.lookat = (0.0, 0.0, 0.9)
    if args.amp_checkpoint:
        from calm_isaaclab.environments.digital_human.humanoid_amp import HumanoidAmpEnv, make_amp_humanoid_cfg

        humanoid = args.humanoid or data / "cfg/humanoid_sword_shield.yaml"
        motion = args.amp_motion or data / "motions/reallusion_sword_shield/RL_Avatar_Atk_2xCombo01_Motion.npy"
        cfg = make_amp_humanoid_cfg(project, humanoid, settings, motion, num_envs=args.num_envs, seed=args.seed)
        env_type = HumanoidAmpEnv
    elif args.perturb:
        from calm_isaaclab.environments.digital_human.humanoid_perturb import HumanoidPerturbEnv, make_perturb_cfg

        cfg = make_perturb_cfg(
            project, humanoid, settings, args.profile.parent / profile["motion"],
            num_envs=args.num_envs, seed=args.seed, launch_projectiles=not args.perturb_no_launch,
        )
        if args.perturb_substeps is not None:
            control_dt = cfg.sim.dt * cfg.decimation
            cfg.decimation = args.perturb_substeps
            cfg.sim = cfg.sim.replace(dt=control_dt / cfg.decimation, render_interval=cfg.decimation)
            cfg.scene.body_contact.history_length = cfg.decimation
            settings = replace(settings, simulation=cfg.sim, decimation=cfg.decimation)
        env_type = HumanoidPerturbEnv
    elif scene_task:
        builder, env_type = scene_task_builder(scene_task)
        cfg = builder(project, humanoid, settings, args.profile.parent / profile["motion"],
                      num_envs=args.num_envs, seed=args.seed)
    elif args.fsm:
        builder, env_type = scene_task_builder(args.fsm, fsm=True)
        humanoid = args.humanoid or data / f"cfg/humanoid_sword_shield_{args.fsm}_fsm.yaml"
        motion = data / "motions/reallusion_sword_shield/dataset_reallusion_sword_shield_fsm_movements.yaml"
        cfg = builder(project, humanoid, settings, motion, num_envs=args.num_envs, seed=args.seed)
    else:
        cfg = make_humanoid_cfg(project, humanoid, settings, num_envs=args.num_envs, seed=args.seed)
        env_type = HumanoidEnv
    with launch_simulation(cfg):
        env = env_type(cfg, settings)
        try:
            observation, _ = env.reset()
            interactive = None
            if args.interactive:
                from calm_isaaclab.algorithms.viser_playback import PlaybackControls

                (visualizer,) = env.sim.visualizers
                interactive = PlaybackControls(visualizer, project, args, interactive_error)
            if args.profile is not None:
                play_policy(env, args, observation["policy"], interactive)
            elif args.amp_checkpoint is not None:
                play_amp(env, observation, args, data / "cfg/train/rlg/amp_humanoid.yaml")
            elif args.fsm:
                play_fsm(env, observation, args, data, interactive)
            elif args.motion is not None:
                play_motion(env, args.motion, args.motion_id, args.steps, args.trace)
            else:
                actions = torch.zeros((env.num_envs, cfg.action_space), device=env.device)
                for _ in range(args.steps):
                    start = time.monotonic()
                    env.step(actions)
                    if env.sim.is_rendering:
                        time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))
            return interactive.request if interactive else None
        finally:
            env.close()


@torch.inference_mode()
def play_fsm(env, observation, args, data, interactive=None):
    from calm_isaaclab.algorithms.playback import write_trace

    models = data / "models"
    llc = args.checkpoint or models / "calm_llc_reallusion_sword_shield.pth"
    hlc = args.hlc_checkpoint or models / "calm_hlc_precision_trained_reallusion_sword_shield.pth"
    policy = PLAYERS.create("hrl_fsm", task=env, llc_checkpoint=llc, hlc_checkpoint=hlc, train_dir=data / "cfg/train/rlg")
    if interactive:
        interactive.bind(policy, llc, hlc)
    done = None
    completed = torch.zeros((), dtype=torch.long, device=env.device)
    successes = torch.zeros_like(completed)
    fields = ("body_pose", "goal_xy", "style", "requested_motion", "active_motion", "latent", "action")
    frames = {name: [] for name in (*fields, "terminated", "truncated", "success")}
    control_steps = 0
    for _ in count() if interactive else range(args.steps):
        if interactive:
            reset = interactive.wait_for_step(env)
            if reset is None:
                break
            if reset:
                observation, _ = env.reset()
                policy.remaining.zero_()
                if interactive.visualizer.playback_paused:
                    interactive.visualizer.step(0.0)
                    continue
        start = time.monotonic()
        action = policy.action(observation["policy"], env.skill_override, done)
        if args.trace:
            if args.fsm == "strike":
                goal = env.target.data.root_link_pose_w.torch[:, :2] - env.scene.env_origins[:, :2]
            else:
                goal = env.target_position
            values = env.state.read().body_pose, goal, env.style, env.skill_override, policy.motion_id, policy.latent, action
            for name, value in zip(fields, values, strict=True):
                frames[name].append(value.cpu().numpy().copy())
        observation, _, terminated, truncated, extras = env.step(action)
        control_steps += 1
        done = terminated | truncated
        completed += done.sum()
        successes += (truncated & ~terminated & extras["fsm_success"]).sum()
        if args.trace:
            frames["terminated"].append(terminated.cpu().numpy().copy())
            frames["truncated"].append(truncated.cpu().numpy().copy())
            frames["success"].append(extras["fsm_success"].cpu().numpy().copy())
        if env.sim.is_rendering:
            time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))
    if args.trace:
        write_trace(args.trace, frames)
    print(
        f"CALM {args.fsm} FSM · {control_steps} control steps · {int(successes)}/{int(completed)} completed episodes succeeded "
        f"· {int(env.invalid_transition_count)} nonfinite transitions"
    )


@torch.inference_mode()
def play_amp(env, observation, args, train_config):
    from calm_isaaclab.algorithms.models import read_params
    from calm_isaaclab.algorithms.playback import write_trace

    params = read_params(train_config)
    policy = PLAYERS.create("amp", checkpoint=args.amp_checkpoint, params=params, device=env.device)
    reward_scale = params["config"]["disc_reward_scale"]
    frames = {name: [] for name in ("body_pose", "observation", "action", "disc_reward", "terminated", "truncated")}
    disc_total = torch.zeros((), device=env.device)
    end_count = torch.zeros((), dtype=torch.long, device=env.device)

    for _ in range(args.steps):
        start = time.monotonic()
        obs = observation["policy"]
        action = policy.action(obs)
        body_pose = env.state.read().body_pose.clone() if args.trace else None
        observation, _, terminated, truncated, extras = env.step(action)
        disc_reward = policy.amp_reward(extras["amp_obs"], reward_scale)
        if not torch.isfinite(action).all() or not torch.isfinite(disc_reward).all():
            raise RuntimeError("AMP evaluation produced a nonfinite action or reward.")
        disc_total += disc_reward.sum()
        end_count += (terminated | truncated).sum()
        if args.trace:
            values = body_pose, obs, action, disc_reward, terminated, truncated
            for name, value in zip(frames, values, strict=True):
                frames[name].append(value.cpu().numpy().copy())
        if env.sim.is_rendering:
            time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))

    if args.trace:
        write_trace(args.trace, frames)
    disc_mean = disc_total.item() / (env.num_envs * args.steps)
    print(f"OvPhysX AMP playback · {args.steps} control steps · {end_count.item()} episode endings · mean disc reward {disc_mean:.4f}")


@torch.inference_mode()
def play_policy(env, args, observation, interactive=None):
    from calm_isaaclab.algorithms.playback import write_trace
    from calm_isaaclab.embodiments.digital_human.mjcf import load_links

    links = load_links(env.cfg.scene.humanoid.spawn.mjcf_path)
    player = "hrl" if args.hierarchical else "calm"
    policy = PLAYERS.create(player, profile=args.profile, links=links, device=env.device,
                            control_dt=env.step_dt, checkpoint=args.checkpoint)
    observation = reset_policy(env, policy, observation)
    if interactive:
        profile = yaml.safe_load(args.profile.read_text(encoding="utf-8"))
        llc = args.profile.parent / profile["llc_checkpoint"]
        hlc = args.profile.parent / profile["hlc_checkpoint"] if args.hierarchical else None
        interactive.bind(policy, llc, hlc)
    done = None
    end_count = 0
    launches = 0
    policy_fields = ("body_pose", "joint_pos", "observation", "latent", "action", "target")
    frames = {name: [] for name in policy_fields}
    if args.trace:
        frames["done"] = []
        if policy.hierarchical:
            frames["hlc_updated"] = []
    perturb_fields = ("projectile_force", "pelvis_height", "torso_up", "nonfinite_physics", "amp_outlier")
    perturb_frames = {name: [] for name in (*perturb_fields, "terminated", "truncated")}
    if args.perturb and args.trace:
        frames.update(projectile_pose=[], perturb_launch=[])
    if policy.scene_observation and args.trace:
        frames.update(reward=[], terminated=[], truncated=[])
        if policy.hlc_task == "block":
            frames.update(block_outcome=[], block_launch=[])

    control_steps = 0
    for _ in count() if interactive else range(args.steps):
        if interactive:
            reset = interactive.wait_for_step(env)
            if reset is None:
                break
            if reset:
                observation, _ = env.reset()
                observation = reset_policy(env, policy, observation["policy"])
                interactive.latent_display.clear()
                done = None
                if interactive.visualizer.playback_paused:
                    interactive.visualizer.step(0.0)
                    continue
        start = time.monotonic()
        state = env.state.read()
        action = policy.action(observation, state.root_pose[:, 3:], done, root_position=state.root_pose[:, :3])
        if not torch.isfinite(action).all():
            raise RuntimeError("OvPhysX playback produced a nonfinite action.")
        if interactive:
            interactive.latent_display.update()
        if args.trace:
            target = env.pd_offset + env.pd_scale * action
            for name, value in zip(policy_fields, (state.body_pose, state.joint_position, observation, policy.latent, action, target), strict=True):
                frames[name].append(value.cpu().numpy().copy())
            if policy.hierarchical:
                frames["hlc_updated"].append(policy.hlc_updated.cpu().numpy().copy())
        obs, reward, terminated, truncated, extras = env.step(action)
        control_steps += 1
        if args.perturb:
            launched = extras["perturb_launch"]
            launches += int(launched.sum())
            for name in perturb_fields:
                perturb_frames[name].append(extras[name].cpu().numpy().copy())
            perturb_frames["terminated"].append(terminated.cpu().numpy().copy())
            perturb_frames["truncated"].append(truncated.cpu().numpy().copy())
            if args.trace:
                projectile_pose = env.projectiles.data.body_link_pose_w.torch.clone()
                projectile_pose[..., :3] -= env.scene.env_origins[:, None]
                frames["projectile_pose"].append(projectile_pose.cpu().numpy())
                frames["perturb_launch"].append(launched.cpu().numpy().copy())
        if policy.scene_observation and args.trace:
            frames["reward"].append(reward.cpu().numpy().copy())
            frames["terminated"].append(terminated.cpu().numpy().copy())
            frames["truncated"].append(truncated.cpu().numpy().copy())
            if policy.hlc_task == "block":
                frames["block_outcome"].append(extras["block_outcome"].cpu().numpy().copy())
                frames["block_launch"].append(extras["block_launch"].cpu().numpy().copy())
        observation = obs["policy"]
        done = terminated | truncated
        if args.trace:
            frames["done"].append(done.cpu().numpy().copy())
        end_count += int(done.sum())
        if env.sim.is_rendering:
            time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))
    if args.trace:
        if args.perturb:
            frames.update(perturb_frames)
        write_trace(args.trace, frames)
    print(f"OvPhysX policy playback · {control_steps} control steps · {end_count} episode endings")
    if policy.scene_observation:
        print(f"CALM {policy.hlc_task} · {int(env.invalid_transition_count)} nonfinite transitions")
    if args.perturb:
        from calm_isaaclab.algorithms.perturb_evaluation import summarize_perturb_recovery

        stats = summarize_perturb_recovery(perturb_frames, env.step_dt)
        print(
            f"CALM perturb · {launches} launches · {stats['nonfinite']} nonfinite transitions "
            f"· {stats['amp_outliers']} finite AMP outliers"
        )
        print(
            f"CALM recovery · {stats['contacted']} episodes with projectile contact · "
            f"{stats['recovered']}/{stats['fell']} falls followed by standing recovery · "
            f"{stats['unfinished_falls']} unresolved falls in unfinished episodes"
        )
        if args.perturb_report:
            report = {
                "seed": args.seed, "environments": env.num_envs, "control_steps": args.steps,
                "control_dt_s": env.step_dt, "physics_dt_s": env.physics_dt, "solver": env.settings.solver_type,
                "launch_projectiles": not args.perturb_no_launch, "launches": launches, **stats,
            }
            args.perturb_report.parent.mkdir(parents=True, exist_ok=True)
            args.perturb_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def reset_policy(env, policy, observation):
    policy.reset(env.num_envs)
    if policy.scene_observation:
        return observation
    initial = policy.motion_state(env.num_envs)
    ids = torch.arange(env.num_envs, device=env.device)
    env.state.write(ids, initial.root_pose, initial.root_velocity, initial.joint_position, initial.joint_velocity)
    env.scene.write_data_to_sim()
    env.sim.forward()
    return env._get_observations()["policy"]


def play_motion(env, path, first_clip, steps, trace=None):
    from calm_isaaclab.embodiments.digital_human.mjcf import load_links
    from calm_isaaclab.motion.loader import MotionLibrary

    links = load_links(env.cfg.scene.humanoid.spawn.mjcf_path)
    library = MotionLibrary(path, links, tuple(link.name for link in links), device=env.device)
    num_clips = library.num_motions()
    if not 0 <= first_clip < num_clips:
        raise ValueError(f"Motion index {first_clip} is outside the manifest's {num_clips} clips.")
    env_ids = torch.arange(env.num_envs, device=env.device)
    ids = (env_ids + first_clip) % num_clips
    times = torch.zeros(env.num_envs, device=env.device)
    root_velocity = torch.zeros((env.num_envs, 6), device=env.device)
    joint_velocity = torch.zeros((env.num_envs, env.cfg.action_space), device=env.device)
    frames = {name: [] for name in ("body_pose", "joint_pos", "motion_id", "motion_time")}
    for _ in range(steps):
        start = time.monotonic()
        motion = library.sample(ids, times)
        env.state.write(env_ids, motion.root_pose, root_velocity, motion.joint_position, joint_velocity)
        env.sim.forward()
        if trace is not None:
            state = env.state.read()
            for name, value in zip(frames, (state.body_pose, state.joint_position, ids, times), strict=True):
                frames[name].append(value.cpu().numpy().copy())
        if env.sim.is_rendering:
            env.sim.render()
            time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))
        times += env.step_dt
        completed = times > library.get_motion_length(ids)
        ids = torch.where(completed, (ids + env.num_envs) % num_clips, ids)
        times = torch.where(completed, 0.0, times)
    if trace is not None:
        from calm_isaaclab.algorithms.playback import write_trace

        write_trace(trace, frames)


if __name__ == "__main__":
    main()
