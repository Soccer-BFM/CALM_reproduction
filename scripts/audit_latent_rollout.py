"""Measure latent lifetimes in frozen LLC rollouts through the native CALM trainer."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from isaaclab.app.sim_launcher import launch_simulation
from rl_games.common.tr_helpers import DefaultRewardsShaper

from calm_isaaclab.algorithms.models import read_params
from calm_isaaclab.algorithms.trainer import CalmTrainer, RolloutEnv
from calm_isaaclab.environments.digital_human.humanoid_getup import HumanoidGetupEnv, make_getup_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "calm/data"
RIGHT_TURNS = ("RL_Avatar_TurnRight90_Motion", "RL_Avatar_TurnRight180_Motion")


def collect(trainer, rollouts):
    env = trainer.vec_env
    device = trainer.ppo_device
    steps = trainer.horizon_length * rollouts
    shape = (steps, trainer.num_actors)
    fields = ("clip_id", "progress", "deadline", "refresh", "done", "sampled_action")
    records = {name: torch.empty(shape, device=device, dtype=torch.int32) for name in fields}
    active_clip = torch.full((trainer.num_actors,), -1, device=device, dtype=torch.long)
    refreshed = torch.zeros_like(active_clip, dtype=torch.bool)
    reset_latents = trainer._reset_latents
    fetch_demo = env.fetch_amp_obs_demo_enc_pair
    action_values = trainer.get_action_values
    step = 0

    def record_demo(count):
        nonlocal sampled_clip
        demo = fetch_demo(count)
        sampled_clip = demo[0]
        return demo

    def record_reset(indices):
        nonlocal sampled_clip
        sampled_clip = None
        with patch.object(env, "fetch_amp_obs_demo_enc_pair", record_demo):
            reset_latents(indices)
        active_clip[indices] = sampled_clip
        refreshed[indices] = True

    def record_action(obs, latents, probabilities):
        nonlocal step
        result = action_values(obs, latents, probabilities)
        records["clip_id"][step].copy_(active_clip)
        records["progress"][step].copy_(env.task.progress_buf)
        records["deadline"][step].copy_(trainer._latent_reset_steps)
        records["refresh"][step].copy_(refreshed)
        records["sampled_action"][step].copy_(result["rand_action_mask"])
        refreshed.zero_()
        step += 1
        return result

    sampled_clip = None
    with patch.object(trainer, "_reset_latents", record_reset), patch.object(
        trainer, "get_action_values", record_action
    ), torch.no_grad():
        trainer.obs = trainer.env_reset()
        for _ in range(rollouts):
            trainer.play_steps()
            records["done"][step - trainer.horizon_length:step].copy_(
                trainer.experience_buffer.tensor_dict["dones"]
            )
    if step != steps:
        raise RuntimeError(f"Expected {steps} control steps per environment, recorded {step}.")
    return {name: rows.cpu().numpy() for name, rows in records.items()}


def summarize(records, names, horizon, low, high):
    fresh = records["refresh"].astype(bool)
    done = records["done"].astype(bool)
    progress, deadline = records["progress"], records["deadline"]
    expected = done[:-1] | (progress[1:] >= deadline[:-1])
    np.testing.assert_array_equal(fresh[1:], expected)
    if not fresh[0].all() or (records["clip_id"] < 0).any():
        raise RuntimeError("The first latent was not recorded for every environment.")
    starts_by_env = (np.flatnonzero(column) for column in fresh.T)
    segments = []
    for env, starts in enumerate(starts_by_env):
        stops = np.append(starts[1:], len(fresh))
        planned = deadline[starts, env] - progress[starts, env]
        observed = stops - starts
        reasons = np.where(done[stops - 1, env], "episode_reset",
                           np.where(stops == len(fresh), "audit_end", "timer"))
        if not ((low <= planned) & (planned < high) & (observed <= planned)).all():
            raise RuntimeError(f"Latent duration out of bounds in environment {env}.")
        np.testing.assert_array_equal(observed[reasons == "timer"], planned[reasons == "timer"])
        for i, start in enumerate(starts):
            segments.append((names[records["clip_id"][start, env]], int(planned[i]), int(observed[i]), reasons[i]))

    summaries = {}
    for label in ("all", *RIGHT_TURNS):
        rows = [row for row in segments if label == "all" or row[0] == label]
        closed = [duration for _, _, duration, reason in rows if reason != "audit_end"]
        clip_steps = np.ones_like(fresh) if label == "all" else records["clip_id"] == names.index(label)
        summaries[label] = {
            "draws": len(rows),
            "timer": sum(reason == "timer" for _, _, _, reason in rows),
            "episode_reset": sum(reason == "episode_reset" for _, _, _, reason in rows),
            "audit_end": sum(reason == "audit_end" for _, _, _, reason in rows),
            "completed_steps_p10_p50_p90": np.percentile(closed, [10, 50, 90]).tolist() if closed else [],
            "sampled_action_fraction": float(records["sampled_action"][clip_steps].mean()) if rows else None,
        }
    return {
        "boundary_episode_resets_checked": int(done[horizon - 1:-1:horizon].sum()),
        "boundary_timer_refreshes_checked": int((fresh[horizon::horizon] & ~done[horizon - 1:-1:horizon]).sum()),
        "segments": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--rollouts", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_envs < 2 or args.rollouts < 2:
        parser.error("Use at least two environments and two rollout batches.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml", visualizer="headless")
    motion = DATA / "motions/reallusion_sword_shield/dataset_reallusion_sword_shield.yaml"
    cfg = make_getup_humanoid_cfg(PROJECT, DATA / "cfg/humanoid_calm_sword_shield_getup.yaml", settings, motion,
                                 num_envs=args.num_envs, seed=args.seed)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with TemporaryDirectory(dir=args.output) as train_dir, launch_simulation(cfg):
        task = HumanoidGetupEnv(cfg, settings)
        try:
            env = RolloutEnv(task)
            params = read_params(DATA / "cfg/train/rlg/calm_humanoid.yaml")
            config = params["config"]
            horizon = config["horizon_length"]
            # Allocate one rollout-sized minibatch. This audit performs no optimizer updates.
            config.update(num_actors=args.num_envs, minibatch_size=args.num_envs * horizon, low_memory=True,
                          pack_encoder_history=True, device=str(env.device), train_dir=train_dir, vec_env=env,
                          env_info=env.get_env_info(), reward_shaper=DefaultRewardsShaper(**config["reward_shaper"]))
            trainer = CalmTrainer(params)
            try:
                trainer.init_tensors()
                trainer.model.load_state_dict(state["model"])
                trainer.set_stats_weights(state)
                records = collect(trainer, args.rollouts)
                names = [clip.path.stem for clip in task.motion_lib.metadata]
                low, high = config["latent_steps_min"], config["latent_steps_max"]
                report = summarize(records, names, horizon, low, high)
                report.update(checkpoint=args.checkpoint.name, checkpoint_epoch=state.get("epoch"), seed=args.seed,
                              num_envs=args.num_envs, rollouts=args.rollouts, horizon=horizon,
                              control_dt_s=task.step_dt, configured_steps=[low, high - 1],
                              nonfinite_transitions=int(task.invalid_transition_count),
                              amp_outlier_transitions=int(task.amp_outlier_count))
            finally:
                trainer.writer.close()
        finally:
            task.close()
    np.savez_compressed(args.output / "steps.npz", **records, clip_names=names)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
