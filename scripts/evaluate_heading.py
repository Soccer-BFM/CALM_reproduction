"""Evaluate a frozen CALM hierarchy in the native style-conditioned heading task."""

import argparse
import json
from pathlib import Path

import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.algorithms.heading_trainer import HeadingRolloutEnv
from calm_isaaclab.algorithms.models import Policy, read_params
from calm_isaaclab.environments.digital_human.humanoid_heading_conditioned import (
    HumanoidHeadingConditionedEnv,
    make_heading_conditioned_cfg,
)
from calm_isaaclab.simulation import OvPhysxSettings


@torch.no_grad()
def evaluate(rollout, hlc, steps, shift_style):
    task = rollout.task
    observation = rollout.reset()
    # Columns share the training step's five-LLC-step reward reduction.
    summary = torch.zeros((3, 6), device=rollout.device)
    movement = torch.zeros((3, 4), device=rollout.device)
    command_style_scores = torch.zeros((3, 3), device=rollout.device)
    style_ids = torch.arange(3, device=rollout.device)
    env_ids = torch.arange(task.num_envs, device=rollout.device)
    data = task.humanoid.data
    duration = rollout.llc_steps * task.step_dt
    for _ in range(steps):
        style = task.style.clone()
        direction = task.direction.clone()
        position = data.root_link_pose_w.torch[:, :2].clone()
        # Hold the humanoid state and heading fixed while probing each possible style.
        candidates = observation[:, None, :].expand(-1, style_ids.numel(), -1).clone()
        candidates[:, :, -1] = style_ids
        actions = hlc.action(candidates.flatten(0, 1)).reshape(task.num_envs, style_ids.numel(), -1)
        latents = torch.nn.functional.normalize(actions, dim=-1)
        similarity = torch.einsum("ecd,rsd->ecrs", latents, rollout.motion_encodings)
        command_style_scores += ((similarity.amax(dim=-1) + 1.0) * 0.5).sum(dim=0)
        command = (style + 1) % style_ids.numel() if shift_style else style
        action = actions[env_ids, command]
        _, reward, done, info = rollout.step(action)
        observation = rollout.next_observation
        metrics = torch.stack((torch.ones_like(reward), reward, info["style_rewards"].flatten(),
                               info["disc_rewards"].flatten(), done, info["terminate"]), dim=1)
        summary.index_add_(0, style, metrics)

        # A task resample or autoreset makes the net displacement incomparable to its initial target.
        velocity = (data.root_link_pose_w.torch[:, :2] - position) / duration
        unchanged = (task.direction == direction).all(dim=1) & (task.style == style)
        valid = ~done & unchanged & velocity.isfinite().all(dim=1)
        velocity = torch.where(valid[:, None], velocity, 0.0)
        speed = velocity.norm(dim=1)
        forward = (velocity * direction).sum(dim=1)
        alignment = (torch.nn.functional.normalize(velocity, dim=1) * direction).sum(dim=1)
        movement.index_add_(0, style, torch.stack((valid, speed, forward, alignment), dim=1))

    scores = []
    for style, (rewards, motion) in enumerate(zip(summary.tolist(), movement.tolist(), strict=True)):
        count, reward, similarity, disc, endings, terminations = rewards
        samples, speed, forward, alignment = motion
        scores.append({
            "target_style": style,
            "decisions": int(count),
            "task_reward_mean": reward / count if count else None,
            "style_reward_mean": similarity / count if count else None,
            "disc_reward_mean": disc / count if count else None,
            "episode_endings": int(endings),
            "terminated": int(terminations),
            "movement_decisions": int(samples),
            "planar_speed_mean_m_s": speed / samples if samples else None,
            "forward_speed_mean_m_s": forward / samples if samples else None,
            "direction_cosine_mean": alignment / samples if samples else None,
        })
    return {
        "llc_step_dt_s": task.step_dt,
        "llc_steps_per_hlc": rollout.llc_steps,
        "nonfinite_physics_transitions": int(task.invalid_transition_count),
        "out_of_range_amp_transitions": int(task.amp_outlier_count),
        "styles": scores,
        "reference_motion_names": [clip.path.name for clip in task.motion_lib.metadata[:3]],
        "style_scores_by_command": (command_style_scores / (steps * task.num_envs)).tolist(),
    }


def main():
    project = Path(__file__).resolve().parents[1]
    data = project / "calm/data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc-checkpoint", type=Path, default=data / "models/calm_llc_reallusion_sword_shield.pth")
    parser.add_argument("--hlc-checkpoint", type=Path, default=data / "models/calm_hlc_precision_trained_reallusion_sword_shield.pth")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=120, help="Number of high-level decisions per environment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shift-style", action="store_true", help="Present the next style to the policy and score the actual target.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.num_envs, args.steps) < 1:
        parser.error("--num-envs and --steps must be positive.")

    settings = OvPhysxSettings.from_yaml(project / "configs/simulation/ovphysx.yaml", visualizer="headless")
    cfg = make_heading_conditioned_cfg(
        project, data / "cfg/humanoid_sword_shield_heading_conditioned.yaml", settings,
        data / "motions/reallusion_sword_shield/dataset_reallusion_sword_shield_fsm_movements.yaml",
        num_envs=args.num_envs, seed=args.seed,
    )
    train = data / "cfg/train/rlg"
    llc_params = read_params(train / "calm_humanoid.yaml")
    hlc_params = read_params(train / "hrl_humanoid_style_control.yaml")
    llc = Policy(args.llc_checkpoint, llc_params, device=cfg.sim.device)
    hlc = Policy(args.hlc_checkpoint, hlc_params, device=cfg.sim.device, level="hlc")
    if llc.latent_size != hlc.latent_size or hlc.obs_norm.running_mean.numel() != cfg.observation_space:
        parser.error("The checkpoints must match the native style-conditioned heading task.")

    with launch_simulation(cfg):
        task = HumanoidHeadingConditionedEnv(cfg, settings)
        try:
            rollout = HeadingRolloutEnv(
                task, llc, hlc_params["config"]["llc_steps"], task.device, style_conditioned=True,
                disc_reward_scale=llc_params["config"]["conditional_disc_reward_scale"],
            )
            scores = evaluate(rollout, hlc, args.steps, args.shift_style)
        finally:
            task.close()
    report = {
        "seed": args.seed,
        "environments": args.num_envs,
        "hlc_steps": args.steps,
        "shift_style": args.shift_style,
        "llc_checkpoint": str(args.llc_checkpoint),
        "hlc_checkpoint": str(args.hlc_checkpoint),
        **scores,
    }
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
