"""Measure the time to collect digital-human simulation steps without a learner."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from isaaclab.app.sim_launcher import launch_simulation

from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv, make_humanoid_cfg
from calm_isaaclab.simulation import OvPhysxSettings


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--humanoid", type=Path, default=project / "calm/data/cfg/humanoid_calm_sword_shield_getup.yaml")
    args = parser.parse_args()

    settings = OvPhysxSettings.from_yaml(project / "configs/simulation/ovphysx.yaml", visualizer="headless")
    cfg = make_humanoid_cfg(project, args.humanoid, settings, num_envs=args.num_envs)
    with launch_simulation(cfg):
        env = HumanoidEnv(cfg, settings)
        try:
            env.reset()
            state = env.state.read()
            torch.testing.assert_close(state.body_pose[:, 0], state.root_pose, atol=1e-5, rtol=0)
            actions = torch.zeros((env.num_envs, cfg.action_space), device=env.device)
            times = []
            for _ in range(11):
                torch.cuda.synchronize(env.device)
                start = perf_counter()
                for _ in range(32):
                    observations, _, _, _, _ = env.step(actions)
                torch.cuda.synchronize(env.device)
                times.append(perf_counter() - start)
                if not torch.isfinite(observations["policy"]).all():
                    raise RuntimeError("Non-finite policy observations during simulation.")
            measured = times[1:]
            print(f"{env.num_envs} envs | {env.humanoid.num_bodies} bodies | {cfg.action_space} DOFs")
            print(f"Simulation only, 32 steps: median {median(measured):.3f} s, range {min(measured):.3f}–{max(measured):.3f} s")
        finally:
            env.close()


if __name__ == "__main__":
    main()
