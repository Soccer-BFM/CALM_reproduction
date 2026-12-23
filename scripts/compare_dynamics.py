"""Record and compare fixed-action digital-human rollouts in OvPhysX."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]


def make_trial(humanoid, steps):
    source = yaml.safe_load(humanoid.read_text(encoding="utf-8"))
    env = source["env"]
    if not env["pdControl"]:
        raise ValueError("The dynamics trial requires the original position-control task.")
    asset = PROJECT / env["asset"]["assetRoot"] / env["asset"]["assetFileName"]
    model = ElementTree.parse(asset)
    body_names = [body.attrib["name"] for body in model.findall("./worldbody//body")]
    joint_names = [joint.attrib["name"] for joint in model.findall("./worldbody//joint")]
    control_dt = env["controlFrequencyInv"] / 60
    phase = 2 * np.pi * np.arange(steps) * control_dt
    actions = np.zeros((steps, len(joint_names)), dtype=np.float32)
    for joint, scale in (("right_hip_y", 0.2), ("left_shoulder_x", -0.18)):
        actions[:, joint_names.index(joint)] = scale * np.sin(phase)
    return {
        "body_names": body_names, "joint_names": joint_names, "actions": actions, "control_dt": control_dt,
        "humanoid_sha256": hashlib.sha256(humanoid.read_bytes()).hexdigest(),
        "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
    }


def order(actual, expected):
    actual = list(actual)
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError(f"Different simulator topology. Expected {expected}, found {actual}.")
    return [actual.index(name) for name in expected]


def arrays(**values):
    # Copies also protect the legacy CPU views from subsequent simulation writes.
    return {name: value.detach().cpu().numpy().copy() for name, value in values.items()}


def record_ovphysx(args, trial):
    import torch
    from isaaclab.app.sim_launcher import launch_simulation

    from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, make_humanoid_cfg
    from calm_isaaclab.simulation import OvPhysxSettings

    class RecordedHumanoid(HumanoidEnv):
        trace = None

        def snapshot(self, observation):
            state = self.state.read()
            return arrays(
                root_pose=state.root_pose[0], root_velocity=state.root_velocity[0],
                body_pose=state.body_pose[0, self.body_order], body_velocity=state.body_velocity[0, self.body_order],
                joint_position=state.joint_position[0, self.joint_order], joint_velocity=state.joint_velocity[0, self.joint_order],
                contact_force=self.contact.data.net_forces_w.torch[0, self.contact_order], observation=observation[0],
            )

        def _get_dones(self):
            flags = super()._get_dones()
            if self.trace is not None:
                self.trace.append(self.snapshot(self._get_observations()["policy"]))
            return flags

    settings = OvPhysxSettings.from_yaml(args.simulation, visualizer="headless")
    cfg = make_humanoid_cfg(PROJECT, args.humanoid, settings, num_envs=1)
    rewards, targets, end_reason = [], [], "step_limit"
    with launch_simulation(cfg):
        env = RecordedHumanoid(cfg, settings)
        try:
            env.body_order = order(env.state.body_names, trial["body_names"])
            env.joint_order = order(env.state.dof_names, trial["joint_names"])
            env.contact_order = order(env.contact.body_names, trial["body_names"])
            action_order = order(trial["joint_names"], env.state.dof_names)
            dof_indices = env.state.dof_indices[env.joint_order]
            observation, _ = env.reset()
            env.trace = [env.snapshot(observation["policy"])]
            for action in torch.as_tensor(trial["actions"][:, action_order], device=env.device):
                _, reward, terminated, truncated, _ = env.step(action[None])
                rewards.append(reward.item())
                targets.append(env._joint_command[0, dof_indices].cpu().numpy().copy())
                end_reason = rollout_end(env.trace[-1], terminated.item(), truncated.item())
                if end_reason != "step_limit":
                    break
            frames = env.trace
        finally:
            env.close()
    runtime = {
        "engine": "ovphysx", "contact_sampling": "last Lab physics step", "solver": settings.solver_type,
        "sim_step_s": cfg.sim.dt, "substeps": 1, "sim_steps_per_control": cfg.decimation,
    }
    return frames, rewards, targets, end_reason, runtime


def rollout_end(frame, terminated, timed_out):
    if any(not np.isfinite(value).all() for value in frame.values()):
        return "nonfinite"
    if terminated:
        return "fall"
    return "timeout" if timed_out else "step_limit"


def record(args):
    trial = make_trial(args.humanoid, args.steps)
    frames, rewards, targets, end_reason, runtime = record_ovphysx(args, trial)
    samples = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez_compressed(output, **trial, **samples, **runtime, rewards=rewards, pd_targets=targets, end_reason=end_reason)
    print(f"{runtime['engine']} completed {len(rewards)}/{args.steps} control steps, ended by {end_reason}.")


def error_stats(errors):
    errors = np.asarray(errors, dtype=np.float64)
    finite = errors[np.isfinite(errors)]
    if finite.size == 0:
        return {"rmse": None, "max_abs": None, "finite_values": 0}
    return {"rmse": float(np.sqrt(np.mean(finite ** 2))), "max_abs": float(np.max(np.abs(finite))),
            "finite_values": int(finite.size)}


def rotation_error(left, right):
    def unit(quaternion):
        quaternion = quaternion.astype(np.float64)
        norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
        return np.divide(quaternion, norm, out=np.full_like(quaternion, np.nan), where=norm > 0)

    left, right = unit(left), unit(right)
    chord = np.minimum(np.linalg.norm(left - right, axis=-1), np.linalg.norm(left + right, axis=-1))
    return 4 * np.degrees(np.arcsin(np.minimum(chord / 2, 1)))


def compare_traces(reference, candidate):
    keys = ("body_names", "joint_names", "actions", "control_dt", "humanoid_sha256", "asset_sha256")
    for key in keys:
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"The traces used different {key}.")
    frames = min(len(reference["root_pose"]), len(candidate["root_pose"]))
    steps = frames - 1
    metrics = {}
    for field in ("observation", "joint_position", "joint_velocity", "contact_force"):
        error = reference[field][:frames] - candidate[field][:frames]
        metrics[field] = {"initial": error_stats(error[0]), "after_controls": error_stats(error[1:])}
    for prefix in ("root", "body"):
        left, right = (trace[f"{prefix}_pose"][:frames] for trace in (reference, candidate))
        position = left[..., :3] - right[..., :3]
        angle = rotation_error(left[..., 3:], right[..., 3:])
        velocity = reference[f"{prefix}_velocity"][:frames] - candidate[f"{prefix}_velocity"][:frames]
        for name, error in (("position_m", position), ("rotation_deg", angle),
                            ("linear_velocity_m_s", velocity[..., :3]), ("angular_velocity_rad_s", velocity[..., 3:])):
            metrics[f"{prefix}_{name}"] = {"initial": error_stats(error[0]), "after_controls": error_stats(error[1:])}

    force_a, force_b = (trace["contact_force"][1:frames] for trace in (reference, candidate))
    finite_force = np.isfinite(force_a).all(axis=-1) & np.isfinite(force_b).all(axis=-1)
    contact_a = np.linalg.norm(force_a[finite_force], axis=-1) > 1.0
    contact_b = np.linalg.norm(force_b[finite_force], axis=-1) > 1.0
    runtime = ("engine", "end_reason", "solver", "contact_sampling", "sim_step_s", "substeps", "sim_steps_per_control")
    endpoints = []
    for trace in (reference, candidate):
        endpoint = {name: trace[name].item() for name in runtime}
        endpoint["control_steps"] = len(trace["rewards"])
        endpoints.append(endpoint)
    return {
        "reference": endpoints[0], "candidate": endpoints[1], "compared_control_steps": steps,
        "metrics": metrics,
        "pd_targets_rad": error_stats(reference["pd_targets"][:steps] - candidate["pd_targets"][:steps]),
        "rewards": error_stats(reference["rewards"][:steps] - candidate["rewards"][:steps]),
        "contact_state_above_1n": {"matching_body_steps": int(np.count_nonzero(contact_a == contact_b)),
                                  "body_steps": int(contact_a.size),
                                  "reference_active": int(np.count_nonzero(contact_a)),
                                  "candidate_active": int(np.count_nonzero(contact_b))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    capture = subparsers.add_parser("record")
    capture.add_argument("backend", choices=("ovphysx",))
    capture.add_argument("--humanoid", type=Path, default=PROJECT / "calm/data/cfg/humanoid_calm_sword_shield_getup.yaml")
    capture.add_argument("--simulation", type=Path, default=PROJECT / "configs/simulation/ovphysx.yaml")
    capture.add_argument("--steps", type=int, default=120)
    capture.add_argument("--output", type=Path, required=True)
    comparison = subparsers.add_parser("compare")
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.operation == "record":
        if args.steps < 1:
            capture.error("--steps must be positive.")
        record(args)
    else:
        with np.load(args.reference) as reference, np.load(args.candidate) as candidate:
            report = compare_traces(reference, candidate)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
