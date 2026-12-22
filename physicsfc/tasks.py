"""Create the original PhysicsFC task state for a migrated simulator."""

from importlib import import_module
from math import isfinite
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
# PhysicsFC's imports are rooted in calm/ when run through calm/run.py.
sys.path.insert(0, str(ROOT / "calm"))

SKILLS = {
    "llc": ("humanoid_amp_getup", "HumanoidAMPGetup", "humanoid_calm.yaml"),
    "move": ("soccer_hlc.humanoid_move", "HumanoidMove", "soccer_hlc/humanoid_move.yaml"),
    "dribble": ("soccer_hlc.humanoid_dribble", "HumanoidDribble", "soccer_hlc/humanoid_dribble.yaml"),
    "trap": ("soccer_hlc.humanoid_trapping_3", "HumanoidTrapping_3", "soccer_hlc/humanoid_trapping_3.yaml"),
    "kick": ("soccer_hlc.humanoid_ball_pos_task_1", "HumanoidBallPos_1", "soccer_hlc/humanoid_ball_pos_task_1.yaml"),
}


def motion_clip_paths(path):
    """Resolve and check the clips and weights used by PhysicsFC's motion loader."""
    if path.suffix == ".npy" and path.is_file():
        return [path]
    if path.suffix != ".yaml" or not path.is_file():
        raise ValueError(f"Expected a Poselib .npy clip or a .yaml motion manifest: {path}")
    with path.open() as source:
        manifest = yaml.safe_load(source)
    motions = manifest.get("motions") if isinstance(manifest, dict) else None
    if not isinstance(motions, list) or not motions:
        raise ValueError(f"Motion manifest has no clips: {path}")
    clips = []
    unavailable = []
    for entry in motions:
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            raise ValueError(f"Invalid motion entry in {path}: {entry!r}")
        weight = entry.get("weight")
        if not isinstance(weight, (int, float)) or not isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid weight for {entry['file']} in {path}")
        clip = path.parent / entry["file"]
        clips.append(clip)
        if clip.suffix != ".npy" or not clip.is_file():
            unavailable.append(clip)
    if unavailable:
        raise ValueError(f"{len(unavailable)} missing or incompatible motion clips in {path}, including {unavailable[0]}")
    if not any(entry["weight"] > 0 for entry in motions):
        raise ValueError(f"Motion manifest has no positive clip weights: {path}")
    return clips


def validate_motion_path(path):
    path = Path(path).resolve()
    motion_clip_paths(path)
    return path


def load_task_config(skill, num_envs, motion, sti_file=None):
    motion = validate_motion_path(motion)
    _, _, filename = SKILLS[skill]
    with (ROOT / "calm/data/cfg" / filename).open() as source:
        cfg = yaml.safe_load(source)
    cfg["env"]["asset"]["assetRoot"] = str(ROOT / "calm/data/assets")
    cfg["env"].update(numEnvs=num_envs, motion_file=str(motion))
    if sti_file:
        cfg["env"]["stiInitFile"] = str(Path(sti_file).resolve())
    cfg["args"] = SimpleNamespace(train=True, evaluate=False)
    return cfg


def make_task(skill, cfg, device, physics_factory):
    module, classname, _ = SKILLS[skill]
    cls = getattr(import_module(f"env.tasks.{module}"), classname)
    device = torch.device(device)
    cfg["physics_factory"] = physics_factory
    legacy_dt = cfg.get("sim", {}).get("dt", 1 / 60)
    return cls(
        cfg=cfg, sim_params=SimpleNamespace(dt=legacy_dt), physics_engine=None,
        device_type=device.type, device_id=device.index or 0, headless=True,
    )
