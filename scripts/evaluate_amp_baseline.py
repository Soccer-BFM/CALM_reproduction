"""Compare CALM and AMP under identical reference starts and OvPhysX dynamics."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.algorithms.models import Policy, read_params
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.embodiments.digital_human.state import policy_observation
from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, make_humanoid_cfg
from calm_isaaclab.motion.loader import MotionLibrary
from calm_isaaclab.motion.observations import MotionObservations
from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "calm/data"


@torch.inference_mode()
def evaluate(env, motion, starts, steps, llc, amp, llc_cfg, amp_cfg):
    tracks = len(starts)
    times = torch.tensor(starts, device=env.device).repeat(2)
    ids = torch.zeros(len(times), dtype=torch.long, device=env.device)
    if ((times < 0) | (times + steps * env.step_dt > motion.get_motion_length(ids))).any():
        raise ValueError("Each rollout must start and finish within the reference clip.")

    observations = MotionObservations(
        motion, load_links(env.cfg.scene.humanoid.spawn.mjcf_path), env.step_dt,
        llc_cfg["numAMPObsSteps"], llc_cfg["numAMPEncObsSteps"], llc_cfg["localRootObs"],
        llc_cfg.get("rootHeightObs", True),
    )
    latent = llc.encode(observations.encoder_window(ids[:tracks], times[:tracks]))
    env.reset()
    initial = motion.sample(ids, times)
    env.state.write(torch.arange(len(times), device=env.device), initial.root_pose, initial.root_velocity,
                    initial.joint_position, initial.joint_velocity)
    env.scene.write_data_to_sim()
    env.sim.forward()
    active = torch.ones(len(times), dtype=torch.bool, device=env.device)
    survived = torch.zeros(len(times), dtype=torch.long, device=env.device)
    paired_frames = torch.zeros(tracks, dtype=torch.long, device=env.device)
    errors = torch.zeros((2, len(times)), device=env.device)
    state = env.state.read()

    for step in range(1, steps + 1):
        llc_obs = policy_observation(state.body_pose[:tracks], state.body_velocity[:tracks],
                                     llc_cfg["localRootObs"], llc_cfg.get("rootHeightObs", True))
        amp_obs = policy_observation(state.body_pose[tracks:], state.body_velocity[tracks:],
                                     amp_cfg["localRootObs"], amp_cfg.get("rootHeightObs", True))
        features = torch.where(active[:, None], torch.cat((llc_obs, amp_obs)), 0.0)
        action = torch.cat((llc.action(features[:tracks], latent), amp.action(features[tracks:])))
        if not action.isfinite().all():
            raise RuntimeError("A policy returned a nonfinite action.")
        obs, _, terminated, truncated, _ = env.step(action)
        state = env.state.read()
        reference = motion.sample_body_pose(ids, times + step * env.step_dt)[..., :3]
        actual = state.body_pose[..., :3]
        active &= ~(terminated | truncated) & actual.isfinite().all(dim=(1, 2)) & obs["policy"].isfinite().all(dim=1)
        survived += active
        paired = active[:tracks] & active[tracks:]
        paired_frames += paired
        root_error = actual[:, 0] - reference[:, 0]
        body_error = (actual - actual[:, :1]) - (reference - reference[:, :1])
        squared = torch.stack((root_error.square().sum(-1), body_error.square().sum(-1).mean(-1)))
        errors += torch.where(paired.repeat(2), squared, 0.0)

    result = []
    for row, (start, count) in enumerate(zip(starts, paired_frames.tolist(), strict=True)):
        summary = {"reference_start_s": start, "paired_steps": count}
        for name, index in (("calm", row), ("amp", row + tracks)):
            pair_errors = (errors[:, index] / count).sqrt().tolist() if count else [None, None]
            summary[name] = {"survived_steps": survived[index].item(), "root_rmse_m": pair_errors[0],
                             "root_relative_body_rmse_m": pair_errors[1]}
        result.append(summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc-checkpoint", type=Path, required=True)
    parser.add_argument("--amp-checkpoint", type=Path, required=True)
    parser.add_argument("--motion", type=Path, default=DATA / "motions/reallusion_sword_shield/RL_Avatar_Atk_2xCombo01_Motion.npy")
    parser.add_argument("--start-times", type=float, nargs="+", default=(0.0, 0.5, 1.0, 1.5))
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.motion.suffix != ".npy":
        parser.error("Use one original .npy motion and a positive step count.")
    settings = OvPhysxSettings.from_yaml(PROJECT / "configs/simulation/ovphysx.yaml", visualizer="headless")
    llc_path = DATA / "cfg/humanoid_calm_sword_shield_getup.yaml"
    amp_path = DATA / "cfg/humanoid_sword_shield.yaml"
    llc_cfg, amp_cfg = (yaml.safe_load(path.read_text(encoding="utf-8"))["env"] for path in (llc_path, amp_path))
    cfg = make_humanoid_cfg(PROJECT, llc_path, settings, num_envs=2 * len(args.start_times))
    links = load_links(cfg.scene.humanoid.spawn.mjcf_path)
    motion = MotionLibrary(args.motion, links, tuple(llc_cfg["keyBodies"]), device=cfg.sim.device)
    train = DATA / "cfg/train/rlg"
    llc = Policy(args.llc_checkpoint, read_params(train / "calm_humanoid.yaml"), device=cfg.sim.device)
    amp = Policy(args.amp_checkpoint, read_params(train / "amp_humanoid.yaml"), device=cfg.sim.device, level="amp")
    with launch_simulation(cfg):
        env = HumanoidEnv(cfg, settings)
        try:
            scores = evaluate(env, motion, args.start_times, args.steps, llc, amp, llc_cfg, amp_cfg)
        finally:
            env.close()
    report = {"reference": args.motion.name, "steps": args.steps, "calm_checkpoint": str(args.llc_checkpoint),
              "amp_checkpoint": str(args.amp_checkpoint), "starts": scores}
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
