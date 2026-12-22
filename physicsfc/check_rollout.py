"""Check finite headless PhysicsFC transitions and selected-row resets."""

import argparse

import numpy as np
import torch

from .rollout import open_rollout
from .tasks import SKILLS


def verify_ball_damping(task):
    physics = task.physics
    ball = physics.ball
    roots = physics.roots[:, ball.slot]
    # Keep the ball clear of the floor and character for the full probe.
    roots[:] = roots.new_tensor([3, 0, 15, 0, 0, 0, 1, 6, 0, 0, 0, 0, 12])
    rows = torch.arange(task.num_envs, device=task.device)
    physics.write_actor_roots(rows * physics.roots.shape[1] + ball.slot)
    intervals = round(1 / task.sim_params.dt)
    duration = intervals * task.sim_params.dt
    physics.step(intervals)
    physics.refresh()
    if roots[:, 2].min() <= ball.radius:
        raise RuntimeError("Ball hit the floor during the free-flight damping check")
    retained = roots[:, (7, 12)] / roots.new_tensor([6, 12])
    expected = (-duration * roots.new_tensor([ball.linear_damping, ball.angular_damping])).exp()
    torch.testing.assert_close(retained, expected.expand_as(retained), atol=2e-3, rtol=0)


def verify_ball_rebound(task):
    physics = task.physics
    ball = physics.ball
    roots = physics.roots[:, ball.slot]
    drop_height = 0.75
    roots[:] = roots.new_tensor([3, 0, ball.radius + drop_height, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    rows = torch.arange(task.num_envs, device=task.device)
    physics.write_actor_roots(rows * physics.roots.shape[1] + ball.slot)
    peak = torch.zeros_like(roots[:, 2])
    for _ in range(round(1 / task.sim_params.dt)):
        physics.step(1)
        physics.refresh()
        peak = torch.maximum(peak, torch.where(roots[:, 9] > 0, roots[:, 2] - ball.radius, 0.0))
    restitution = (peak / drop_height).sqrt()
    # Air damping reduces the height-based measurement by up to 0.06 at this drop height.
    torch.testing.assert_close(restitution, torch.full_like(restitution, ball.restitution), atol=0.08, rtol=0)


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
    if task.physics.ball:
        verify_ball_damping(task)
        verify_ball_rebound(task)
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
