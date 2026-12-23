"""Fixed-input comparisons with CALM's original task formulas."""

import ast
from itertools import accumulate, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch
import yaml

from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.embodiments.digital_human.state import pd_action_parameters, policy_observation
from calm_isaaclab.environments.digital_human.humanoid import HumanoidEnv
from calm_isaaclab.motion.loader import MotionSample
from calm_isaaclab.motion.observations import MotionObservations

PROJECT = Path(__file__).resolve().parents[2]


def load_functions(path, namespace, names, *, class_name=None):
    source = ast.parse(path.read_text(), filename=str(path))
    definitions = source.body
    if class_name:
        definitions = next(node.body for node in definitions if isinstance(node, ast.ClassDef) and node.name == class_name)
    functions = [node for node in definitions if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names)
    # Execute the original Python bodies without loading the legacy simulator or its JIT kernels.
    for function in functions:
        function.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)


@pytest.fixture(scope="module")
def original():
    # SciPy supplies independent xyzw implementations of the Isaac Gym primitives.
    def rotate(quaternion, vector):
        return torch.as_tensor(Rotation.from_quat(quaternion.numpy()).apply(vector.numpy()), dtype=vector.dtype)

    def multiply(left, right):
        result = Rotation.from_quat(left.numpy()) * Rotation.from_quat(right.numpy())
        return torch.as_tensor(result.as_quat(), dtype=left.dtype)

    def from_axis_angle(angle, axis):
        rotation = Rotation.from_rotvec((angle[..., None] * torch.nn.functional.normalize(axis, dim=-1)).numpy())
        return torch.as_tensor(rotation.as_quat(), dtype=angle.dtype)

    legacy = dict(torch=torch, np=np, quat_rotate=rotate, quat_mul=multiply, quat_from_angle_axis=from_axis_angle,
                  normalize_angle=lambda angle: torch.atan2(angle.sin(), angle.cos()), to_torch=torch.tensor)
    source = PROJECT / "calm"
    utilities = legacy.copy()
    load_functions(source / "utils/torch_utils.py", utilities,
                   ("calc_heading", "calc_heading_quat_inv", "quat_to_tan_norm", "exp_map_to_angle_axis", "exp_map_to_quat"))
    legacy["torch_utils"] = SimpleNamespace(**utilities)
    humanoid = source / "env/tasks/humanoid.py"
    load_functions(humanoid, legacy,
                   ("compute_humanoid_observations_max", "compute_humanoid_reward", "compute_humanoid_reset", "dof_to_obs"))
    load_functions(humanoid, legacy, ("_build_pd_action_offset_scale", "_action_to_pd_targets"), class_name="Humanoid")
    load_functions(source / "env/tasks/humanoid_amp.py", legacy, ("build_amp_observations",))
    return SimpleNamespace(**legacy)


@pytest.mark.parametrize("config_name", ["humanoid.yaml", "humanoid_calm_sword_shield_getup.yaml"])
def test_original_observation_amp_and_pd_formulas(config_name, original):
    config = yaml.safe_load((PROJECT / "calm/data/cfg" / config_name).read_text())["env"]
    asset = config["asset"]
    links = load_links(PROJECT / asset["assetRoot"] / asset["assetFileName"])
    key_indices = torch.tensor([[link.name for link in links].index(key) for key in config["keyBodies"]])
    dof_offsets = list(accumulate((len(link.joints) for link in links if link.joints), initial=0))
    limits = torch.deg2rad(torch.tensor([joint.limits_deg for link in links for joint in link.joints]))
    num_samples = 16
    generator = torch.Generator().manual_seed(25)
    position = torch.randn((num_samples, len(links), 3), generator=generator)
    orientation = torch.nn.functional.normalize(torch.randn((num_samples, len(links), 4), generator=generator), dim=-1)
    velocity = torch.randn((num_samples, len(links), 6), generator=generator)
    joint_pos = torch.randn((num_samples, len(limits)), generator=generator)
    joint_pos[0].zero_()
    joint_vel = torch.randn((num_samples, len(limits)), generator=generator)
    poses = torch.cat((position, orientation), dim=-1)
    sample = MotionSample(poses[:, 0], velocity[:, 0], joint_pos, joint_vel, position[:, key_indices])
    motion_lib = SimpleNamespace(device=poses.device, key_body_indices=key_indices)

    for local_root, root_height in product((False, True), repeat=2):
        actual = policy_observation(poses, velocity, local_root, root_height)
        expected = original.compute_humanoid_observations_max(
            position, orientation, velocity[..., :3], velocity[..., 3:], local_root, root_height
        )
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=0)
        amp = MotionObservations(motion_lib, links, 1 / 30, 10, 60, local_root, root_height)
        expected_amp = original.build_amp_observations(
            position[:, 0], orientation[:, 0], velocity[:, 0, :3], velocity[:, 0, 3:],
            joint_pos, joint_vel, sample.key_body_position, local_root, root_height, 6 * (len(dof_offsets) - 1), dof_offsets,
        )
        torch.testing.assert_close(amp.features(sample), expected_amp, atol=3e-6, rtol=0)

    reference = SimpleNamespace(_dof_offsets=dof_offsets, dof_limits_lower=limits[:, 0].clone(),
                                dof_limits_upper=limits[:, 1].clone(), device="cpu")
    original._build_pd_action_offset_scale(reference)
    offset, scale = pd_action_parameters(links, "cpu")
    actions = torch.linspace(-2, 2, len(limits)).expand(num_samples, -1)
    backend_indices = torch.randperm(len(limits), generator=generator)
    env = SimpleNamespace(cfg=SimpleNamespace(pd_control=True), pd_offset=offset, pd_scale=scale,
                          state=SimpleNamespace(backend_indices=backend_indices))
    HumanoidEnv._pre_physics_step(env, actions)
    expected_target = original._action_to_pd_targets(reference, actions.clamp(-1, 1))
    torch.testing.assert_close(env._joint_command[:, backend_indices.argsort()], expected_target, atol=1e-6, rtol=0)
    torch.testing.assert_close(HumanoidEnv._get_rewards(SimpleNamespace(num_envs=num_samples, device="cpu")),
                               original.compute_humanoid_reward(actual), atol=0, rtol=0)


@pytest.mark.parametrize("early_termination", [False, True])
def test_original_timeout_and_contact_termination(original, early_termination):
    max_steps = 10
    progress = torch.tensor([1, 2, 5, 5, max_steps - 1, max_steps - 1, 5, 5])
    allowed = torch.tensor([False, True, False])
    heights = torch.full((3,), 0.2)
    positions = torch.zeros((len(progress), 3, 3))
    positions[..., 2] = 0.6
    positions[[0, 1, 3, 4, 6, 7], 0, 2] = 0.15
    positions[2, 1, 2] = 0.15
    forces = torch.zeros_like(positions)
    forces[[0, 1, 4], 0, 2] = 1.0
    forces[[2, 3], 1, 2] = 1.0
    forces[6, 1, 2] = 0.1
    forces[6, 0, 2] = 0.1
    forces[7, 2, 2] = 1.0
    source_reset, source_terminated = original.compute_humanoid_reset(
        torch.zeros_like(progress), progress, forces, torch.where(allowed)[0], positions, float(max_steps),
        early_termination, heights,
    )
    ids = torch.arange(3)
    origins = torch.arange(len(progress), dtype=positions.dtype)[:, None].expand(-1, 3)
    env = SimpleNamespace(
        episode_length_buf=progress, max_episode_length=max_steps, cfg=SimpleNamespace(early_termination=early_termination),
        _contact_order=ids, _forbidden_contact=~allowed, _termination_heights=heights,
        scene=SimpleNamespace(env_origins=origins), state=SimpleNamespace(body_indices=ids),
        contact=SimpleNamespace(data=SimpleNamespace(net_forces_w=SimpleNamespace(torch=forces))),
        humanoid=SimpleNamespace(data=SimpleNamespace(body_link_pos_w=SimpleNamespace(torch=positions + origins[:, None]))),
    )
    terminated, timed_out = HumanoidEnv._get_dones(env)
    assert torch.equal(terminated, source_terminated.bool())
    assert torch.equal(terminated | timed_out, source_reset.bool())
