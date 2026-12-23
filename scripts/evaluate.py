"""Evaluate reference tracking and skill execution from a default standing pose."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from isaaclab.app.sim_launcher import launch_simulation
from isaaclab.utils.math import quat_error_magnitude

from calm_isaaclab.algorithms.playback import Playback
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, make_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings


STANDING_SAMPLES_PER_CLIP = 8


@torch.inference_mode()
def evaluate(env, playback, clip_pairs, steps, *, start_fraction=None):
    # Each pair supplies one initial reference and the alternative clip used for conditioning.
    clip_ids = torch.tensor(clip_pairs, device=env.device)
    condition_ids = clip_ids.flatten()
    lengths = playback.library.get_motion_length(clip_ids)
    duration = steps * env.step_dt
    if start_fraction is None:
        condition_times = torch.full_like(lengths, playback.motion_time)
    else:
        condition_times = (lengths - duration).clamp_min(0) * start_fraction
    short = condition_times[:, 0] + duration > lengths[:, 0] + 1e-6
    if short.any():
        names = ", ".join(playback.library.metadata[i].path.name for i in clip_ids[short, 0].unique().tolist())
        raise ValueError(f"The requested rollout would extend past these clips: {names}.")

    ids = clip_ids[:, 0].repeat_interleave(2)
    times = condition_times[:, 0].repeat_interleave(2)
    skill = playback.encode_motion(condition_ids, condition_times.flatten())
    initial = playback.library.sample(ids, times)
    env.reset()
    env.state.write(
        torch.arange(ids.numel(), device=env.device), initial.root_pose, initial.root_velocity,
        initial.joint_position, initial.joint_velocity,
    )
    env.scene.write_data_to_sim()
    env.sim.forward()
    observation = env._get_observations()["policy"]
    first_actions = playback.llc.action(observation, skill)
    active = torch.ones_like(ids, dtype=torch.bool)
    samples = torch.zeros_like(ids)
    survived = torch.zeros_like(samples)
    squared_body_error = torch.zeros_like(times)
    squared_root_error = torch.zeros_like(squared_body_error)
    squared_rotation_error = torch.zeros((ids.numel(), 2), device=env.device)

    for step in range(1, steps + 1):
        action = playback.llc.action(torch.where(active[:, None], observation, 0.0), skill)
        if not action.isfinite().all():
            raise RuntimeError("The LLC returned a nonfinite action.")
        obs, _, terminated, truncated, _ = env.step(action)
        observation = obs["policy"]
        active &= ~(terminated | truncated)
        actual_pose = env.state.read().body_pose
        active &= actual_pose.isfinite().all(dim=(1, 2)) & observation.isfinite().all(dim=1)
        survived += active
        paired = active.reshape(-1, 2).all(dim=1).repeat_interleave(2)
        reference_pose = playback.library.sample_body_pose(ids, times + step * env.step_dt)
        actual, reference = actual_pose[..., :3], reference_pose[..., :3]
        actual_local = actual - actual[:, :1]
        reference_local = reference - reference[:, :1]
        body_error = (actual_local - reference_local).square().sum(-1).mean(-1)
        root_error = (actual[:, 0] - reference[:, 0]).square().sum(-1)
        squared_body_error += torch.where(paired, body_error, 0.0)
        squared_root_error += torch.where(paired, root_error, 0.0)
        angles = quat_error_magnitude(
            torch.nn.functional.normalize(actual_pose[..., 3:], dim=-1),
            torch.nn.functional.normalize(reference_pose[..., 3:], dim=-1),
        ).square()
        rotation_error = torch.stack((angles[:, 0], angles.mean(dim=1)), dim=1)
        squared_rotation_error += torch.where(paired[:, None], rotation_error, 0.0)
        samples += paired

    latent_cosines = (skill[::2] * skill[1::2]).sum(dim=-1).tolist()
    action_deltas = (first_actions[::2] - first_actions[1::2]).square().mean(dim=-1).sqrt().tolist()
    counts = samples.tolist()
    survival = survived.tolist()
    root_rmse = (squared_root_error / samples.clamp_min(1)).sqrt().tolist()
    body_rmse = (squared_body_error / samples.clamp_min(1)).sqrt().tolist()
    rotation_rmse = (squared_rotation_error / samples[:, None].clamp_min(1)).sqrt().rad2deg().tolist()
    start_times = condition_times.tolist()
    comparisons = []
    for pair_index, (reference, crossed) in enumerate(clip_pairs):
        index = 2 * pair_index
        result = {
            "reference_motion": playback.library.metadata[reference].path.name,
            "crossed_motion": playback.library.metadata[crossed].path.name,
            "reference_start_s": start_times[pair_index][0],
            "crossed_latent_start_s": start_times[pair_index][1],
            "latent_cosine": latent_cosines[pair_index],
            "first_action_rms_delta": action_deltas[pair_index],
        }
        for label, i in (("matched", index), ("crossed", index + 1)):
            result[label] = {
                "scored_steps": counts[i],
                "survived_steps": survival[i],
                "root_relative_body_rmse_m": body_rmse[i] if counts[i] else None,
                "root_position_rmse_m": root_rmse[i] if counts[i] else None,
                "root_rotation_rmse_deg": rotation_rmse[i][0] if counts[i] else None,
                "body_rotation_rmse_deg": rotation_rmse[i][1] if counts[i] else None,
            }
        comparisons.append(result)
    return comparisons


@torch.inference_mode()
def evaluate_standing(env, playback, clip_ids, steps):
    samples_per_clip = STANDING_SAMPLES_PER_CLIP
    ids = torch.tensor(clip_ids, device=env.device).repeat_interleave(samples_per_clip)
    # Sample latents within the first 60% of each reference without using its physical pose.
    fractions = torch.linspace(0, 1, samples_per_clip, device=env.device).repeat(len(clip_ids))
    times = (playback.library.get_motion_length(ids) * 0.6) * fractions
    skill = playback.encode_motion(ids, times)
    obs, _ = env.reset()
    start = env.state.read().root_pose[:, :2].clone()
    displacement = torch.zeros_like(start)
    active = torch.ones_like(ids, dtype=torch.bool)
    survived = torch.zeros_like(ids)
    for _ in range(steps):
        action = playback.llc.action(torch.where(active[:, None], obs["policy"], 0.0), skill)
        if not action.isfinite().all():
            raise RuntimeError("The LLC returned a nonfinite action.")
        obs, _, terminated, truncated, _ = env.step(action)
        root_pose = env.state.read().root_pose
        finite = root_pose.isfinite().all(dim=1) & obs["policy"].isfinite().all(dim=1)
        active &= ~(terminated | truncated) & finite
        displacement = torch.where(active[:, None], root_pose[:, :2] - start, displacement)
        survived += active

    velocity = displacement / (survived.clamp_min(1) * env.step_dt).unsqueeze(1)
    scores = []
    for index, clip_id in enumerate(clip_ids):
        group = slice(index * samples_per_clip, (index + 1) * samples_per_clip)
        durations = survived[group]
        valid = durations > 0
        measured = velocity[group][valid]
        scores.append({
            "reference": playback.library.metadata[clip_id].path.name,
            "samples": samples_per_clip,
            "completed_rollouts": int((durations == steps).sum()),
            "median_steps": float(durations.float().median()),
            "median_forward_speed_m_s": float(measured[:, 0].median()) if measured.numel() else None,
            "median_planar_speed_m_s": float(measured.norm(dim=1).median()) if measured.numel() else None,
        })
    return scores


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=project / "playback/pretrained.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--motion", type=Path, help="Override the playback profile's motion manifest.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--motion-ids", type=int, nargs=2, action="append", help="Two motion IDs. Repeat for more pairs.")
    selection.add_argument("--all-motions", action="store_true", help="Evaluate each clip against a different clip in the manifest.")
    selection.add_argument("--from-standing", type=int, nargs="+", metavar="MOTION_ID",
                           help="Measure movement from the default pose with eight latent samples per clip.")
    parser.add_argument("--steps", type=int, help="Control steps per rollout. Defaults to 90 from standing and 30 for tracking.")
    parser.add_argument("--start-fraction", type=float, help="Fraction of each clip's valid rollout-start interval in [0, 1].")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    standing = args.from_standing
    steps = args.steps if args.steps is not None else (90 if standing else 30)
    motion_pairs = args.motion_ids or [(0, 1)]
    if steps < 1 or any(first == second for first, second in motion_pairs):
        parser.error("Choose two distinct motion IDs per pair and at least one rollout step.")
    if args.start_fraction is not None and (standing or not 0.0 <= args.start_fraction <= 1.0):
        parser.error("--start-fraction must be in [0, 1] and applies to tracking rollouts.")

    profile = yaml.safe_load(args.profile.read_text(encoding="utf-8"))
    humanoid = args.profile.parent / profile["humanoid"]
    settings = OvPhysxSettings.from_yaml(project / "configs/simulation/ovphysx.yaml", visualizer="headless")
    num_envs = STANDING_SAMPLES_PER_CLIP * len(standing) if standing else 4 * len(motion_pairs)
    cfg = make_humanoid_cfg(project, humanoid, settings, num_envs=num_envs)
    links = load_links(cfg.scene.humanoid.spawn.mjcf_path)
    playback = Playback(
        args.profile, links, device=cfg.sim.device, control_dt=cfg.sim.dt * cfg.decimation,
        checkpoint=args.checkpoint, motion=args.motion,
    )
    count = playback.library.num_motions()
    selected = standing if standing else [i for pair in motion_pairs for i in pair]
    if not all(0 <= i < count for i in selected):
        parser.error("Motion IDs must belong to the profile's motion library.")
    if args.all_motions:
        clip_pairs = [(i, (i + count // 2) % count) for i in range(count)]
        # The ground dimensions and environment layout both depend on the scene size.
        cfg = make_humanoid_cfg(project, humanoid, settings, num_envs=2 * count)
    elif not standing:
        clip_pairs = [pair for a, b in motion_pairs for pair in ((a, b), (b, a))]
    with launch_simulation(cfg):
        env = HumanoidEnv(cfg, settings)
        try:
            if standing:
                scores = evaluate_standing(env, playback, standing, steps)
            else:
                comparisons = evaluate(env, playback, clip_pairs, steps, start_fraction=args.start_fraction)
            timing = {"control_dt_s": env.step_dt, "requested_steps": steps}
        finally:
            env.close()
    if standing:
        report = {
            **timing,
            "motion_manifest": str(args.motion or args.profile.parent / profile["motion"]),
            "motions": scores,
        }
    elif args.all_motions:
        report = {
            **timing,
            "motion_manifest": str(args.motion or args.profile.parent / profile["motion"]),
            "reference_start_s": playback.motion_time if args.start_fraction is None else None,
            "pairs": comparisons,
        }
    else:
        grouped = [
            {**timing, "latent_cosine": a["latent_cosine"], "pairs": [a, b]}
            for a, b in zip(comparisons[::2], comparisons[1::2], strict=True)
        ]
        report = grouped[0] if len(grouped) == 1 else {"motion_pairs": motion_pairs, "comparisons": grouped}
    report["checkpoint"] = (args.checkpoint or args.profile.parent / profile["llc_checkpoint"]).name
    if args.start_fraction is not None:
        report["start_fraction"] = args.start_fraction
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
