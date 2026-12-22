"""Check finite headless PhysicsFC transitions and selected-row resets."""

import argparse

import numpy as np
import torch

from .rollout import open_rollout
from .tasks import SKILLS


def verify(env, steps):
    task = env.task
    env.reset()
    actions = torch.zeros((task.num_envs, task.num_actions), device=task.device)
    contact_seen = False
    for _ in range(steps):
        obs, reward, done, info = env.step(actions)
        for name, tensor in (
            ("policy observation", obs), ("reward", reward), ("AMP history", info["amp_obs"]),
            ("joint position", task._dof_pos), ("contact force", task.physics.contact_forces),
            ("actor roots", task.physics.roots), ("ball contact force", task.physics.ball_contact_forces),
        ):
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite {name}")
        contact_seen |= bool((task.physics.contact_forces.abs() > 1e-3).any())
        ids = done.nonzero().flatten()
        if len(ids):
            env.reset(ids)
    if not contact_seen:
        raise RuntimeError("No character contact forces observed")
    if task.num_envs > 1:
        # A get-up episode intentionally masks time limits during its recovery window.
        if hasattr(task, "_recovery_counter"):
            task._recovery_counter[0] = 0
        task.progress_buf[0] = task.max_episode_length - 1
        _, _, done, _ = env.step(actions)
        if not done[0]:
            raise RuntimeError("Expected the first environment to end at its episode limit")
        other_progress = task.progress_buf[1:].clone()
        other_roots = task.physics.roots[1:].clone()
        env.reset(torch.tensor([0], device=task.device))
        if task.progress_buf[0] != 0 or not torch.equal(task.progress_buf[1:], other_progress):
            raise RuntimeError("Selected reset changed an unrelated episode counter")
        if not torch.equal(task.physics.roots[1:], other_roots):
            raise RuntimeError("Selected reset changed unrelated actor state")
    print(f"PASS {steps} steps, obs={task.num_obs}, actions={task.num_actions}, AMP={task.get_num_amp_obs()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["isaaclab", "unilab"], required=True)
    parser.add_argument("--skill", choices=SKILLS, default="llc")
    parser.add_argument("--motion", required=True)
    parser.add_argument("--sti-file")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--num-envs", type=int, default=2)
    args = parser.parse_args()
    np.random.seed(42)
    torch.manual_seed(42)
    with open_rollout(args.backend, args.skill, args.num_envs, args.motion, args.device, args.sti_file) as env:
        verify(env, args.steps)


if __name__ == "__main__":
    main()
