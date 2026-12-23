"""Evaluate CALM turning with matched starts, contact traces and action sampling."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from isaaclab.app.sim_launcher import launch_simulation
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

from calm_isaaclab.algorithms.playback import Playback
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.embodiments.digital_human.state import heading_forward
from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, make_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[1]
HUMANOID = PROJECT / "calm/data/cfg/humanoid_calm_sword_shield_getup.yaml"
MOTIONS = PROJECT / "calm/data/motions/reallusion_sword_shield/dataset_reallusion_sword_shield.yaml"
TURN_DIRECTIONS = ("Left", "Right")
YAWS = (0.0, 90.0, 180.0, 270.0)
PHASES = 4
STEPS = 180
SWITCH = 90
SWITCH_BACK = 120
FEET = ("left_foot", "right_foot")
THRESHOLDS = (10, 25, 50)
PREFIX_STEPS = (32, 60, 90, 149, STEPS)
QUIET_STEPS = 15
QUIET_YAW_TRAVEL_DEG = 5.0
TRAINING_ENVS = 4096


def turn_trials(model, control_dt, turns, *, reference_phase_sweep):
    # Each turn occupies one block with the same heading and relative phase order.
    device = model.device
    by_name = {clip.path.stem: index for index, clip in enumerate(model.library.metadata)}
    ids, times, angles = [], [], []
    reference_times = []
    history_duration = control_dt * (model.features.enc_steps - 1)
    for turn in turns:
        index = by_name[f"RL_Avatar_{turn}_Motion"]
        duration = model.library.metadata[index].duration
        latest_start = max(0.0, duration - history_duration)
        starts = np.linspace(0.0, latest_start, PHASES).tolist()
        state_starts = np.linspace(0.0, duration, PHASES, endpoint=False).tolist() if reference_phase_sweep else starts
        for yaw in YAWS:
            ids.extend([index] * PHASES)
            times.extend(starts)
            reference_times.extend(state_starts)
            angles.extend([yaw] * PHASES)
    labels = np.repeat(turns, len(YAWS) * PHASES)
    tensors = (
        torch.tensor(ids, device=device, dtype=torch.long),
        torch.tensor(times, device=device, dtype=torch.float32),
        torch.tensor(angles, device=device, dtype=torch.float32),
    )
    return labels, tensors, torch.tensor(reference_times, device=device, dtype=torch.float32)


def training_action_probabilities(trials_per_turn, seed, device):
    # Take one formal training slot per stratum of each turn's heading/phase grid.
    slots = (2 * torch.arange(trials_per_turn) + 1) * TRAINING_ENVS // (2 * trials_per_turn)
    generator = torch.Generator().manual_seed(seed)
    slots = slots[torch.randperm(trials_per_turn, generator=generator)].to(device)
    # CALM AMPAgent._build_rand_action_probs with enable_eps_greedy enabled.
    probabilities = 1.0 - torch.exp(10 * (slots.float() / (TRAINING_ENVS - 1) - 1.0))
    return slots.repeat(len(TURN_DIRECTIONS)), probabilities.repeat(len(TURN_DIRECTIONS))


@torch.inference_mode()
def rollout(env, model, trial, *, reference_times, condition, noise_seed, mix_probabilities=None):
    ids, times, angles = trial
    count = ids.numel()
    latent = model.encode_motion(ids, times)
    opposite = latent.roll(count // 2, dims=0)
    env.reset()
    initial = model.library.sample(ids, reference_times) if reference_times is not None else env.state.read()
    pose = initial.root_pose.clone()
    pose[:, :2] = 0.0
    rotation = quat_from_angle_axis(angles.deg2rad(), pose.new_tensor((0.0, 0.0, 1.0)))
    pose[:, 3:] = quat_mul(rotation, pose[:, 3:])
    velocities = quat_apply(rotation[:, None], initial.root_velocity.reshape(-1, 2, 3)).reshape(-1, 6)
    env.state.write(torch.arange(count, device=env.device), pose, velocities,
                    initial.joint_position, initial.joint_velocity)
    env.scene.write_data_to_sim()
    env.sim.forward()

    obs = env._get_observations()["policy"]
    initial_observation = obs.cpu().numpy().copy()
    body_index = [env.state.body_names.index(name) for name in FEET]
    contact_index = [env.contact.body_names.index(name) for name in FEET]
    state = env.state.read()
    heading = heading_forward(state.root_pose[:, 3:])
    alive = torch.ones_like(ids, dtype=torch.bool)
    yaw = torch.zeros_like(times)
    data = {"alive": [], "yaw_deg": [], "foot_xyz": [], "vertical_force": [], "joint_targets": []}
    generator = torch.Generator(device=env.device).manual_seed(noise_seed)
    sample_start = {"sample_all": 0, "sample_after_3s": SWITCH, "training_mix": 0}.get(condition, STEPS)
    sample_mask = torch.zeros((STEPS, count), device=env.device, dtype=torch.bool)
    if condition == "training_mix":
        # Keep Gaussian draws paired with sample_all while choosing the Bernoulli mask independently.
        mask_seed = (noise_seed + 1) % (2**64)
        mask_generator = torch.Generator(device=env.device).manual_seed(mask_seed)
        sample_mask = torch.bernoulli(mix_probabilities.expand(STEPS, count), generator=mask_generator).bool()
    else:
        sample_mask[sample_start:] = True
    for step in range(STEPS):
        switched = step >= SWITCH and (condition == "opposite" or (
            condition == "opposite_1s" and step < SWITCH_BACK
        ))
        target_latent = opposite if switched else latent
        active_obs = torch.where(alive[:, None], obs, 0.0)
        if step >= sample_start:
            mean, log_std = model.llc.network.eval_actor(model.llc.obs_norm(active_obs), target_latent)
            standard_normal = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
            sampled = mean + log_std.exp() * standard_normal
            action = torch.where(sample_mask[step, :, None], sampled, mean).clamp(-1.0, 1.0)
        else:
            action = model.llc.action(active_obs, target_latent)
        if not action.isfinite().all():
            raise RuntimeError("The turning policy produced a nonfinite action.")
        observation, _, done, timeout, _ = env.step(action)
        obs = observation["policy"]
        state = env.state.read()
        next_heading = heading_forward(state.root_pose[:, 3:])
        feet = state.body_pose[:, body_index, :3]
        vertical_force = env.contact.data.net_forces_w.torch[:, contact_index, 2]
        finite = (
            obs.isfinite().all(dim=1) & next_heading.isfinite().all(dim=1)
            & feet.isfinite().all(dim=(1, 2)) & vertical_force.isfinite().all(dim=1)
        )
        alive = alive & ~(done | timeout) & finite
        cross = heading[:, 0] * next_heading[:, 1] - heading[:, 1] * next_heading[:, 0]
        dot = (heading * next_heading).sum(dim=1)
        yaw += torch.where(alive, torch.atan2(cross, dot).rad2deg(), 0.0)
        heading = next_heading
        data["alive"].append(alive)
        data["yaw_deg"].append(yaw.clone())
        data["foot_xyz"].append(feet)
        data["vertical_force"].append(vertical_force)
        data["joint_targets"].append(env.pd_offset + action * env.pd_scale)
    trace = {name: torch.stack(values).cpu().numpy() for name, values in data.items()}
    trace["sampled_action"] = sample_mask.cpu().numpy()
    return initial_observation, trace


def summarize(array, selected):
    completed = array["alive"][-1] & selected
    row = {"trials": int(selected.sum()), "completed": int(completed.sum())}
    yaw = array["yaw_deg"][:, selected]
    alive = array["alive"][:, selected]
    sampled = array["sampled_action"][:, selected]
    support = (array["vertical_force"][:, selected] > 25).all(axis=-1)
    yaw_travel = np.abs(np.diff(yaw, axis=0, prepend=0.0))
    windows = np.lib.stride_tricks.sliding_window_view
    quiet = windows(support & alive, QUIET_STEPS, axis=0).all(axis=-1) & (
        windows(yaw_travel, QUIET_STEPS, axis=0).sum(axis=-1) <= QUIET_YAW_TRAVEL_DEG
    )
    row["prefixes"] = {}
    for stop in PREFIX_STEPS:
        valid = alive[stop - 1]
        row["prefixes"][str(stop)] = {
            "completed": int(valid.sum()),
            "median_net_yaw_deg": float(np.median(yaw[stop - 1, valid])) if valid.any() else None,
            "quiet_double_support_trials": int(quiet[:stop - QUIET_STEPS + 1].any(axis=0).sum()),
            "sampled_action_fraction": float(sampled[:stop, valid].mean()) if valid.any() else None,
        }
    if not completed.any():
        return row
    yaw = array["yaw_deg"][:, completed]
    xyz = array["foot_xyz"][:, completed]
    force = array["vertical_force"][:, completed]
    targets = array["joint_targets"][:, completed]
    contact = {value: force > value for value in THRESHOLDS}
    for start, stop in ((0, SWITCH), (SWITCH, SWITCH_BACK), (SWITCH_BACK, STEPS), (SWITCH, STEPS)):
        previous_yaw = yaw[start - 1] if start else 0.0
        period = {
            "yaw_deg": float(np.median(yaw[stop - 1] - previous_yaw)),
            "foot_horizontal_travel_m": np.median(np.linalg.norm(
                np.diff(xyz[start:stop, :, :, :2], axis=0), axis=-1
            ).sum(axis=0), axis=0).tolist(),
            "joint_target_step_rms_rad": float(np.median(np.sqrt(
                np.mean(np.diff(targets[start:stop], axis=0) ** 2, axis=-1)
            ))),
        }
        for threshold, frames in contact.items():
            stance = frames[start:stop]
            landed = frames[2:] & ~frames[1:-1] & ~frames[:-2]
            first = max(start, 2) - 2
            period[f"contact_{threshold}N"] = {
                "double_support_median_fraction": float(np.median(stance.all(axis=-1).mean(axis=0))),
                "single_support_median_fraction": float(np.median((stance.sum(axis=-1) == 1).mean(axis=0))),
                "landing_count_median_per_foot": np.median(landed[first:stop-2].sum(axis=0), axis=0).tolist(),
            }
        row[f"steps_{start}_{stop}"] = period
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="LLC checkpoint to compare with published weights.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for summary.json and NumPy traces.")
    parser.add_argument("--turn-angle", type=int, choices=(90, 180), default=180,
                        help="Select the original left/right motion files with this angle in the name.")
    parser.add_argument("--exploration-seed", type=int, help="Use the checkpoint's Gaussian action distribution with this seed.")
    parser.add_argument("--training-action-mix", action="store_true",
                        help="Compare full sampling with CALM's training mix of sampled and mean actions.")
    parser.add_argument("--reference-phase-sweep", action="store_true",
                        help="Sweep reference initial states at clip quartiles independently of encoder window starts.")
    args = parser.parse_args()
    if args.training_action_mix and args.exploration_seed is None:
        parser.error("--training-action-mix requires --exploration-seed.")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml", visualizer="headless")
    dt = settings.simulation.dt * settings.decimation
    turns = tuple(f"Turn{direction}{args.turn_angle}" for direction in TURN_DIRECTIONS)
    trials_per_turn = len(YAWS) * PHASES
    count = len(turns) * trials_per_turn
    cfg = make_humanoid_cfg(PROJECT, HUMANOID, settings, num_envs=count, seed=42)
    links = load_links(cfg.scene.humanoid.spawn.mjcf_path)
    profile = PROJECT / "playback/pretrained.yaml"
    policies = {
        label: Playback(profile, links, device=cfg.sim.device, control_dt=dt, motion=MOTIONS, checkpoint=path)
        for label, path in (("published", None), ("reproduced", args.checkpoint))
    }
    labels, trial, reference_times = turn_trials(
        policies["published"], dt, turns, reference_phase_sweep=args.reference_phase_sweep,
    )
    report = {
        "checkpoint": args.checkpoint.name,
        "motion_pair": turns,
        "physics_dt_s": settings.simulation.dt,
        "control_dt_s": dt,
        "control_steps": STEPS,
        "switch_step": SWITCH,
        "switch_back_step": SWITCH_BACK,
        "exploration_seed": args.exploration_seed,
        "reference_phase_sweep": args.reference_phase_sweep,
        "foot_order": FEET,
        "quiet_double_support": {"steps": QUIET_STEPS, "force_per_foot_n": 25,
                                 "max_yaw_travel_deg": QUIET_YAW_TRAVEL_DEG},
        "starts": {},
    }
    pairs = [("published", "warmup"), ("published", "fixed"), ("reproduced", "fixed")]
    mix_probabilities = None
    if args.exploration_seed is None:
        pairs.extend((("published", "opposite"), ("reproduced", "opposite"), ("reproduced", "opposite_1s")))
    elif args.training_action_mix:
        slots, mix_probabilities = training_action_probabilities(trials_per_turn, args.exploration_seed, cfg.sim.device)
        report["training_action_mix"] = {"num_training_envs": TRAINING_ENVS, "training_slots": slots.tolist(),
                                         "sample_probabilities": mix_probabilities.tolist()}
        pairs.extend((("published", "training_mix"), ("reproduced", "sample_all"), ("reproduced", "training_mix")))
    else:
        pairs.extend((("reproduced", "sample_all"), ("reproduced", "sample_after_3s")))
    for init in ("standing", "reference"):
        conditions = report["starts"][init] = {}
        state_times = reference_times if init == "reference" else None
        baseline = None
        fixed_data = {}
        for driver, condition in pairs:
            # Warm up each initial-state mode before comparing independently recreated scenes.
            cfg = make_humanoid_cfg(PROJECT, HUMANOID, settings, num_envs=count, seed=42)
            with launch_simulation(cfg):
                env = HumanoidEnv(cfg, settings)
                try:
                    initial, array = rollout(env, policies[driver], trial, reference_times=state_times,
                                             condition=condition, noise_seed=args.exploration_seed or 0,
                                             mix_probabilities=mix_probabilities)
                finally:
                    env.close()
            if condition == "warmup":
                continue
            if baseline is None:
                baseline = initial
            else:
                np.testing.assert_array_equal(baseline, initial)
            if condition == "fixed":
                fixed_data[driver] = array
            elif condition not in ("sample_all", "training_mix"):
                for field in array:
                    np.testing.assert_array_equal(fixed_data[driver][field][:SWITCH], array[field][:SWITCH])
            name = f"{driver}-{condition}"
            conditions[name] = {clip: summarize(array, labels == clip) for clip in turns}
            reference_metadata = {} if state_times is None else {"reference_state_times_s": state_times.cpu().numpy()}
            np.savez_compressed(args.output / f"{init}-{name}.npz", **array, clip=labels,
                                start_times_s=trial[1].cpu().numpy(), start_yaws_deg=trial[2].cpu().numpy(),
                                **reference_metadata)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
