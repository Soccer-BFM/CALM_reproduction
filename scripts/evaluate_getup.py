"""Compare two LLC checkpoints on paired fallen states."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.algorithms.playback import Playback
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.environments.digital_human.humanoid_getup import HumanoidGetupEnv, make_getup_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "calm/data"
PROFILE = PROJECT / "playback/pretrained.yaml"
IDLE_MOTION = "RL_Avatar_Idle_Ready_Motion.npy"


def torso_up(poses):
    return 1.0 - 2.0 * poses[..., 3:5].square().sum(dim=-1)


@torch.inference_mode()
def evaluate(env, checkpoint, trials, steps, *, baseline_checkpoint=None):
    env.reset()
    torso = env.state.body_names.index("torso")
    fall = env._fall_state
    candidates = env._fall_state_ids
    fallen = (fall.root_pose[candidates, 2] < 0.45) | (torso_up(fall.body_pose[candidates, torso]) < 0.5)
    sources = candidates[fallen][:trials]
    if sources.numel() != trials:
        raise RuntimeError(f"Seed {env.cfg.seed} produced {sources.numel()} eligible fallen states for {trials} pairs.")

    ids = torch.arange(env.num_envs, device=env.device)
    source = sources.repeat(2)
    env.state.write(ids, fall.root_pose[source], torch.zeros_like(fall.root_velocity[source]),
                    fall.joint_position[source], torch.zeros_like(fall.joint_velocity[source]))
    env.recovery.fill_(env.cfg.recovery_steps)
    env.episode_length_buf.zero_()
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.amp_history[:] = env._live_amp()[:, None]
    observation = env._get_observations()["policy"]
    torch.testing.assert_close(observation[:trials], observation[trials:], rtol=0, atol=2e-5)
    initial_observation = hashlib.sha256(observation.cpu().contiguous().numpy().tobytes()).hexdigest()

    links = load_links(env.cfg.scene.humanoid.spawn.mjcf_path)
    baseline = Playback(PROFILE, links, device=env.device, control_dt=env.step_dt, checkpoint=baseline_checkpoint)
    candidate = baseline if checkpoint == baseline_checkpoint else Playback(
        PROFILE, links, device=env.device, control_dt=env.step_dt, checkpoint=checkpoint,
    )
    policies = (baseline, candidate)
    motion_id = next(i for i, clip in enumerate(policies[0].library.metadata) if clip.path.name == IDLE_MOTION)
    latents = [policy.encode_motion(ids.new_tensor([motion_id]), observation.new_zeros(1)).expand(trials, -1)
               for policy in policies]
    active = torch.ones_like(ids, dtype=torch.bool)
    streak = torch.zeros_like(ids)
    standing_step = torch.zeros_like(ids)
    end_step = torch.zeros_like(ids)
    nonfinite = torch.zeros_like(ids)
    outliers = torch.zeros_like(ids)
    stand_steps = math.ceil(0.5 / env.step_dt)

    for step in range(1, steps + 1):
        features = torch.where(active[:, None], observation, 0.0).split(trials)
        action = torch.cat([policy.llc.action(obs, z) for policy, obs, z in zip(policies, features, latents, strict=True)])
        observations, _, terminated, timed_out, extras = env.step(action)
        observation = observations["policy"]
        nonfinite += active & extras["nonfinite_physics"]
        outliers += active & extras["amp_outlier"]
        done = terminated | timed_out
        end_step = torch.where(active & done, step, end_step)
        active &= ~done
        state = env.state.read()
        upright = (state.root_pose[:, 2] >= 0.55) & (torso_up(state.body_pose[:, torso]) >= 0.7)
        streak = torch.where(active & upright, streak + 1, 0)
        standing_step = torch.where((standing_step == 0) & (streak >= stand_steps), step, standing_step)

    conditions = {}
    baseline_label = "published" if baseline_checkpoint is None else "baseline"
    for label, group in ((baseline_label, slice(trials)), ("candidate", slice(trials, None))):
        stood = standing_step[group] > 0
        times = standing_step[group][stood].tolist()
        conditions[label] = {
            "stood": len(times),
            "completed_rollouts": int(active[group].sum()),
            "median_standing_time_s": median(times) * env.step_dt if times else None,
            "nonfinite": int(nonfinite[group].sum()),
            "amp_outliers": int(outliers[group].sum()),
            "standing_control_steps": standing_step[group].tolist(),
            "termination_control_steps": end_step[group].tolist(),
        }
    return {
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "baseline_checkpoint": str(baseline_checkpoint) if baseline_checkpoint is not None else None,
        "seed": env.cfg.seed, "initial_falls_per_policy": trials,
        "control_steps": steps, "control_dt_s": env.step_dt, "latent_reference": IDLE_MOTION,
        "recovery_grace_steps": env.cfg.recovery_steps, "stable_standing_steps": stand_steps,
        "fall_source_env_ids": sources.tolist(), "initial_observation_sha256": initial_observation,
        "conditions": conditions,
    }


def run_evaluation(seed, checkpoint, trials, steps, baseline_checkpoint):
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml", visualizer="headless")
    cfg = make_getup_humanoid_cfg(
        PROJECT, DATA / "cfg/humanoid_calm_sword_shield_getup.yaml", settings,
        DATA / "motions/reallusion_sword_shield/dataset_reallusion_sword_shield.yaml",
        num_envs=2 * trials, seed=seed,
    )
    with launch_simulation(cfg):
        env = HumanoidGetupEnv(cfg, settings)
        try:
            return evaluate(env, checkpoint, trials, steps, baseline_checkpoint=baseline_checkpoint)
        finally:
            env.close()


def compare_same_slots(seed, checkpoint, trials, steps, baseline_checkpoint):
    # Use fresh scenes so the second policy sees the same initial physics state and environment IDs.
    reference = run_evaluation(seed, baseline_checkpoint, trials, steps, baseline_checkpoint)
    candidate = run_evaluation(seed, checkpoint, trials, steps, checkpoint)
    for field in ("fall_source_env_ids", "initial_observation_sha256", "control_dt_s", "recovery_grace_steps"):
        if reference[field] != candidate[field]:
            raise RuntimeError(f"Seed {seed} could not reproduce {field} in the two evaluation scenes.")

    baseline_label = "published" if baseline_checkpoint is None else "baseline"
    conditions = {}
    for label, report, group_name in (
        (baseline_label, reference, baseline_label), ("candidate", candidate, "baseline"),
    ):
        first = report["conditions"][group_name]
        second = report["conditions"]["candidate"]
        standing_steps = first["standing_control_steps"] + second["standing_control_steps"]
        standing_times = [step * report["control_dt_s"] for step in standing_steps if step]
        conditions[label] = {
            "stood": len(standing_times), "stood_by_slot_group": [first["stood"], second["stood"]],
            "completed_rollouts": first["completed_rollouts"] + second["completed_rollouts"],
            "median_standing_time_s": median(standing_times) if standing_times else None,
            "nonfinite": first["nonfinite"] + second["nonfinite"],
            "amp_outliers": first["amp_outliers"] + second["amp_outliers"],
            "standing_control_steps": standing_steps,
            "termination_control_steps": first["termination_control_steps"] + second["termination_control_steps"],
        }
    return {
        **candidate, "baseline_checkpoint": reference["checkpoint"], "same_slots": True,
        "unique_fallen_states": trials, "initial_falls_per_policy": 2 * trials, "conditions": conditions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, help="Use this LLC as the reference instead of the published LLC.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=64, help="Distinct fallen states to evaluate per seed.")
    parser.add_argument("--steps", type=int, default=180, help="Control steps per rollout.")
    parser.add_argument("--same-slots", action="store_true", help="Run each LLC in both environment groups in a fresh scene.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.trials, args.steps) < 1 or not args.checkpoint.is_file():
        parser.error("Provide a checkpoint file, a positive trial count and a positive step count.")
    if args.baseline_checkpoint is not None and not args.baseline_checkpoint.is_file():
        parser.error("--baseline-checkpoint must be a checkpoint file.")

    run = compare_same_slots if args.same_slots else run_evaluation
    report = run(args.seed, args.checkpoint, args.trials, args.steps, args.baseline_checkpoint)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
