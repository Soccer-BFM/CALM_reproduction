"""Compare a headless CALM trace to the original clip and capture a pose montage."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

from calm.poselib.poselib.skeleton.skeleton3d import SkeletonMotion
from calm_isaaclab.embodiments.digital_human.mjcf import load_links

from sim2sim import Humanoid


def source_poses(path, times):
    motion = SkeletonMotion.from_file(str(path))
    count = len(motion.tensor)
    samples = np.arange(count) / motion.fps
    times = np.clip(times, samples[0], samples[-1])
    root_translation = motion.root_translation.numpy()
    root = np.stack([np.interp(times, samples, root_translation[:, axis]) for axis in range(3)], axis=-1)
    parents = motion.skeleton_tree.parent_indices.numpy()
    offsets = motion.skeleton_tree.local_translation.numpy()
    positions = np.empty((len(times), len(parents), 3))
    orientations = []
    local_quaternions = motion.local_rotation.numpy()
    for body, parent in enumerate(parents):
        rotations = Rotation.from_quat(local_quaternions[:, body])
        local = Slerp(samples, rotations)(times) if count > 1 else Rotation.from_quat(
            np.repeat(local_quaternions[:, body], len(times), axis=0)
        )
        if parent < 0:
            positions[:, body] = root
            orientations.append(local)
        else:
            positions[:, body] = positions[:, parent] + orientations[parent].apply(offsets[body])
            orientations.append(orientations[parent] * local)
    quat = np.stack([rotation.as_quat() for rotation in orientations], axis=1)
    return np.concatenate((positions, quat), axis=-1)


def compare(reference, observed):
    if reference.shape != observed.shape or not np.isfinite(observed).all():
        raise ValueError("Missing, mismatched or nonfinite body poses in the headless trace.")
    baseline = Rotation.from_quat(reference[..., 3:].reshape(-1, 4))
    actual = Rotation.from_quat(observed[..., 3:].reshape(-1, 4))
    incorrect = Rotation.from_quat(observed[..., [4, 5, 6, 3]].reshape(-1, 4))
    angles = (baseline.inv() * actual).magnitude().reshape(observed.shape[:2])
    wrong_angles = (baseline.inv() * incorrect).magnitude().reshape(observed.shape[:2])
    position_error = np.linalg.norm(reference[..., :3] - observed[..., :3], axis=-1)
    norm_error = np.abs(np.linalg.norm(observed[..., 3:], axis=-1) - 1.0)
    return {
        "frames": len(reference),
        "bodies": observed.shape[1],
        "max_root_angle_deg": float(np.degrees(angles[:, 0].max())),
        "max_body_angle_deg": float(np.degrees(angles.max())),
        "max_body_position_error_mm": float(1000 * position_error.max()),
        "max_quaternion_norm_error": float(norm_error.max()),
        "wrong_component_order_median_body_error_deg": float(np.degrees(np.median(wrong_angles))),
    }


def render(renderer, human, pose, camera_origin, *, distance=3.4, azimuth=132):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = camera_origin
    camera.lookat[2] = 0.85
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = -14
    renderer.update_scene(human.data, camera=camera)
    link_index = {body: index for index, body in enumerate(human.bodies)}
    body_rotations = Rotation.from_quat(pose[:, 3:])
    for geom_index in range(renderer.scene.ngeom):
        visual = renderer.scene.geoms[geom_index]
        if visual.objtype != mujoco.mjtObj.mjOBJ_GEOM:
            continue
        geom_id = visual.objid
        body = link_index.get(human.model.geom_bodyid[geom_id])
        if body is None:
            continue
        rotation = body_rotations[body]
        local_rotation = Rotation.from_quat(human.model.geom_quat[geom_id], scalar_first=True)
        visual.pos[:] = pose[body, :3] + rotation.apply(human.model.geom_pos[geom_id])
        visual.mat[:] = (rotation * local_rotation).as_matrix()
    return Image.fromarray(renderer.render())


def montage(args, times, reference, observed, stats):
    project = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(args.humanoid.read_text(encoding="utf-8"))
    env = config["env"]
    source = project / env["asset"]["assetRoot"] / env["asset"]["assetFileName"]
    human = Humanoid(source, load_links(source), env, config["sim"])
    human.reset()

    indices = np.linspace(0, len(times) - 1, 5, dtype=int)[1::2]
    width, height = 520, 380
    left = 82
    two_column_width = left + 2 * width + 36
    image = Image.new("RGB", (two_column_width, 2 * height + 160), "#f5f6f8")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=26)
    text = ImageFont.load_default(size=18)
    draw.text((22, 22), "CALM rotation audit · Turn left 90°", font=title, fill="#17232c")
    draw.text((left, 62), "Original CALM clip", font=text, fill="#17232c")
    draw.text((left + width + 12, 62), "Isaac Lab 3.0 / OvPhysX headless trace", font=text, fill="#17232c")

    with mujoco.Renderer(human.model, height=height, width=width) as renderer:
        for row, index in enumerate(indices):
            y = 92 + row * (height + 8)
            xyz = reference[index, 0, :3]
            draw.text((17, y + 16), f"{times[index]:.2f} s", font=text, fill="#17232c")
            image.paste(render(renderer, human, reference[index], xyz), (left, y))
            image.paste(render(renderer, human, observed[index], xyz), (left + width + 12, y))

    footer = (
        f"{stats['frames']} frames, {stats['bodies']} links  |  Maximum root rotation error "
        f"{stats['max_root_angle_deg']:.3f}°  |  Maximum joint-link rotation error {stats['max_body_angle_deg']:.3f}°"
    )
    draw.text((22, image.height - 42), footer, font=text, fill="#17232c")
    image.save(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True, help="The original CALM .npy clip used by play.py.")
    parser.add_argument("--humanoid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.trace) as trace:
        raw_times = trace["motion_time"][:, 0]
        restart = np.flatnonzero(np.diff(raw_times) < 0.0)
        end = int(restart[0]) + 1 if restart.size else len(raw_times)
        times = raw_times[:end]
        observed = trace["body_pose"][:end, 0]
    reference = source_poses(args.motion, times)
    stats = compare(reference, observed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    montage(args, times, reference, observed, stats)
    args.output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
