import numpy as np
import pytest

from scripts.compare_dynamics import compare_traces


def trace(steps, end_reason):
    frames = steps + 1
    pose = np.tile([0.0, 0.0, 0.89, 0.0, 0.0, 0.0, 1.0], (frames, 1))
    return {
        "body_names": np.array(["pelvis"]), "joint_names": np.array(["right_hip_x"]),
        "actions": np.zeros((2, 1)), "control_dt": np.array(1 / 30),
        "humanoid_sha256": np.array("humanoid"), "asset_sha256": np.array("asset"),
        "engine": np.array("test"), "solver": np.array("TGS"), "contact_sampling": np.array("last"),
        "end_reason": np.array(end_reason), "sim_step_s": np.array(1 / 120),
        "substeps": np.array(1), "sim_steps_per_control": np.array(4),
        "root_pose": pose, "root_velocity": np.zeros((frames, 6)),
        "body_pose": pose[:, None].copy(), "body_velocity": np.zeros((frames, 1, 6)),
        "joint_position": np.zeros((frames, 1)), "joint_velocity": np.zeros((frames, 1)),
        "contact_force": np.zeros((frames, 1, 3)), "observation": np.zeros((frames, 13)),
        "pd_targets": np.zeros((steps, 1)), "rewards": np.ones(steps),
    }


def test_rotation_sign_and_the_common_pre_reset_prefix():
    reference = trace(2, "step_limit")
    candidate = trace(1, "fall")
    candidate["body_pose"][..., 3:] *= -1
    candidate["root_pose"][1, 3:] = [0.0, 0.0, 2 ** -0.5, 2 ** -0.5]
    candidate["contact_force"][1, 0, 2] = 2.0
    reference["rewards"][1] = 5.0

    report = compare_traces(reference, candidate)
    assert report["compared_control_steps"] == 1
    assert report["candidate"]["end_reason"] == "fall"
    assert report["metrics"]["root_rotation_deg"]["after_controls"]["max_abs"] == pytest.approx(90.0)
    assert report["metrics"]["body_rotation_deg"]["after_controls"]["max_abs"] == 0
    assert report["rewards"]["max_abs"] == 0
    assert report["contact_state_above_1n"] == {"matching_body_steps": 0, "body_steps": 1,
                                              "reference_active": 0, "candidate_active": 1}


def test_rejects_different_action_sequences():
    reference = trace(2, "step_limit")
    candidate = trace(2, "step_limit")
    candidate["actions"][1, 0] = 0.1
    with pytest.raises(ValueError, match="different actions"):
        compare_traces(reference, candidate)
