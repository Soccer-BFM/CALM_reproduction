"""Validate headerless 25-DoF T2 motion CSVs and render selected clips offscreen."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio.v2 as imageio
import mujoco
import numpy as np


def load_clip(path, limits):
    samples = np.loadtxt(path, delimiter=",", ndmin=2)
    if len(samples) < 2 or samples.shape[1] != 7 + len(limits) or not np.isfinite(samples).all():
        raise ValueError(f"Invalid trajectory shape or non-finite samples in {path}")
    roots = samples[:, 3:7]
    norms = np.linalg.norm(roots, axis=-1, keepdims=True)
    if np.max(np.abs(norms - 1)) > 1e-4:
        raise ValueError(f"Non-unit root quaternion in {path}")
    outside = (samples[:, 7:] < limits[:, 0] - 1e-4) | (samples[:, 7:] > limits[:, 1] + 1e-4)
    if outside.any():
        raise ValueError(f"Joint limit exceeded in {path}")
    samples[:, 3:7] = roots / norms
    return samples


def load_robot(urdf):
    xml = ET.parse(urdf).getroot()
    joints = [joint for joint in xml.findall("joint") if joint.get("type") == "revolute"]
    if len(joints) != 25:
        raise ValueError("Expected the T2 model with 25 revolute joints")
    limits = np.array([
        [float(joint.find("limit").get(bound)) for bound in ("lower", "upper")]
        for joint in joints
    ])
    extension = xml.find("mujoco")
    if extension is None:
        extension = ET.SubElement(xml, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    compiler.set("discardvisual", "false")
    for mesh in xml.findall(".//mesh"):
        path = urdf.parent / mesh.get("filename")
        mesh.set("filename", str(path.resolve()))
    spec = mujoco.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
    if not any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in spec.joints):
        trunk, = spec.worldbody.bodies
        trunk.add_freejoint(name="floating_base")
    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], rgba=[0.24, 0.29, 0.30, 1],
    )
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
    model = spec.compile()
    addresses = [model.joint(joint.get("name")).qposadr[0] for joint in joints]
    free_joint, = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    root_address = model.jnt_qposadr[free_joint]
    return model, limits, addresses, root_address


def record(model, joints, root, clips, output, fps):
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 145, -16, 3.0
    with mujoco.Renderer(model, height=480, width=640) as renderer, imageio.get_writer(output, fps=fps) as writer:
        for path, clip in clips:
            print(f"{path.stem}  {len(clip)} frames")
            for row in clip:
                data.qpos[root:root + 7] = row[[0, 1, 2, 6, 3, 4, 5]]
                data.qpos[joints] = row[7:]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = [row[0], row[1], max(0.55, row[2] - 0.15)]
                renderer.update_scene(data, camera)
                writer.append_data(renderer.render())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--clip", action="append", default=[], help="CSV basename to include in video")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=int, help="Playback cadence; headerless CSVs do not encode FPS")
    args = parser.parse_args()
    if bool(args.output) != bool(args.clip) or (args.output and (args.fps is None or args.fps <= 0)):
        parser.error("Recording requires --output, at least one --clip and a positive --fps")
    model, limits, joints, root = load_robot(args.urdf)
    files = sorted(args.dataset.glob("*.csv"))
    if not files:
        parser.error(f"No CSV clips in {args.dataset}")
    total = sum(len(load_clip(path, limits)) for path in files)
    print(f"Validated {len(files)} clips, {total} frames, 25 joints")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        selected = [(args.dataset / name, load_clip(args.dataset / name, limits)) for name in args.clip]
        record(model, joints, root, selected, args.output, args.fps)


if __name__ == "__main__":
    main()
