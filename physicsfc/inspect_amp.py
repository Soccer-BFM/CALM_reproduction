"""Validate and record reference motion on the original PhysicsFC humanoid."""

import argparse
from math import isfinite
from pathlib import Path

import torch

from .tasks import ROOT, motion_clip_paths

from poselib.poselib.skeleton.skeleton3d import SkeletonMotion, SkeletonTree


def inspect_clip(path, skeleton):
    try:
        motion = SkeletonMotion.from_file(str(path))
    except (AssertionError, EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot load Poselib motion {path}: {error}") from error

    tree = motion.skeleton_tree
    if tree.node_names != skeleton.node_names or not torch.equal(tree.parent_indices, skeleton.parent_indices):
        raise ValueError(f"Bone names, order or hierarchy differ from the original AMP humanoid: {path}")
    if not torch.isfinite(tree.local_translation).all() or not torch.isfinite(motion.tensor).all():
        raise ValueError(f"Non-finite motion or skeleton data: {path}")
    fps = float(motion.fps)
    if motion.tensor.ndim != 2 or len(motion.tensor) < 2 or not isfinite(fps) or fps <= 0:
        raise ValueError(f"Expected at least two frames and a positive native FPS: {path}")
    if (motion.rotation.norm(dim=-1) - 1).abs().max() > 1e-3:
        raise ValueError(f"Non-unit joint quaternion: {path}")
    frames = len(motion.tensor)
    low, high = motion.root_translation[:, 2].aminmax()
    print(f"{path.name}: {frames} frames at {fps:g} FPS, root Z {low:.3f} to {high:.3f} m")
    return frames, fps


def record_clips(motion_path, metadata, indices, output_dir):
    from .play import recorder
    from .rollout import open_rollout

    with open_rollout("unilab", "llc", 1, motion_path, "cpu") as env:
        task = env.task
        motion_lib = task._motion_lib
        rows = torch.zeros(1, dtype=torch.long)
        for index in indices:
            clip, frames, fps = metadata[index]
            times = torch.arange(frames, dtype=torch.float32) / fps
            motion_ids = torch.full((frames,), index, dtype=torch.long)
            states = motion_lib.get_motion_state(motion_ids, times)[:6]
            if not all(torch.isfinite(state).all() for state in states):
                raise ValueError(f"Non-finite AMP pose or velocity after motion conversion: {clip}")
            output = output_dir / f"{index + 1:03d}_{clip.stem}.mp4"
            with recorder(task.physics, output, 1 / fps) as frame:
                for i in range(frames):
                    task._set_env_state(rows, *(state[i:i + 1] for state in states))
                    task._write_actor_roots(task._humanoid_actor_ids)
                    task._write_humanoid_joints(rows)
                    frame()
            print(f"Recorded {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True, help="Trusted Poselib .npy clip or .yaml manifest")
    parser.add_argument("--output-dir", type=Path, help="Record one MP4 per clip using its native FPS")
    parser.add_argument("--clip", type=int, action="append", help="One-based manifest index of a clip to record")
    args = parser.parse_args()
    if args.clip and args.output_dir is None:
        parser.error("--clip requires --output-dir")
    try:
        motion_path = args.motion.resolve()
        clips = motion_clip_paths(motion_path)
        indices = [n - 1 for n in args.clip] if args.clip else range(len(clips))
        if any(index < 0 or index >= len(clips) for index in indices):
            raise ValueError(f"--clip must be between 1 and {len(clips)}")
        asset_path = ROOT / "calm/data/assets/mjcf/amp_humanoid.xml"
        skeleton = SkeletonTree.from_mjcf(str(asset_path))
        metadata = [(path, *inspect_clip(path, skeleton)) for path in clips]
        total = sum(frames for _, frames, _ in metadata)
        print(f"Validated {len(metadata)} AMP clips and {total} motion frames")
        if args.output_dir is not None:
            record_clips(motion_path, metadata, indices, args.output_dir)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
