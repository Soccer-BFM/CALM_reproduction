"""Evaluate projectile contacts and standing recovery before automatic resets."""

import numpy as np


def summarize_perturb_recovery(frames, control_dt):
    """Count recovery episodes, including observed recovery in unfinished episodes."""
    force = np.asarray(frames["projectile_force"])
    height = np.asarray(frames["pelvis_height"])
    up = np.asarray(frames["torso_up"])
    terminated = np.asarray(frames["terminated"], dtype=bool)
    timed_out = np.asarray(frames["truncated"], dtype=bool)
    # Preserve the historical counts for traces without explicit termination causes.
    nonfinite = np.asarray(frames.get("nonfinite_physics", terminated), dtype=bool)
    outlier = np.asarray(frames.get("amp_outlier", np.zeros_like(terminated)), dtype=bool)
    done = terminated | timed_out
    contact = (force > 1.0) & np.isfinite(force) & ~terminated
    valid_posture = np.isfinite(height) & np.isfinite(up) & ~terminated
    fallen = ((height < 0.45) | (up < 0.5)) & valid_posture
    upright = (height >= 0.55) & (up >= 0.7) & valid_posture
    stand_steps = max(1, int(np.ceil(0.5 / control_dt)))
    stable_window = np.ones(stand_steps, dtype=int)
    counts = dict(
        completed=int(done.sum()), nonfinite=int(nonfinite.sum()), nonfinite_after_contact=0,
        amp_outliers=int(outlier.sum()), amp_outliers_after_contact=0,
        contacted=0, fell=0, recovered=0, unfinished_falls=0,
    )
    for env_id in range(force.shape[1]):
        episode_ends = np.flatnonzero(done[:, env_id]) + 1
        start = 0
        for stop in (*episode_ends, len(force)):
            impacts = np.flatnonzero(contact[start:stop, env_id])
            if impacts.size:
                counts["contacted"] += 1
                counts["nonfinite_after_contact"] += int(nonfinite[stop - 1, env_id])
                counts["amp_outliers_after_contact"] += int(outlier[stop - 1, env_id])
                first_impact = start + impacts[0]
                falls = np.flatnonzero(fallen[first_impact:stop, env_id])
                if falls.size:
                    counts["fell"] += 1
                    first_fall = first_impact + falls[0]
                    posture = upright[first_fall:stop, env_id]
                    recovered = len(posture) >= stand_steps and np.any(
                        np.convolve(posture.astype(int), stable_window, mode="valid") == stand_steps
                    )
                    counts["recovered"] += int(recovered)
                    counts["unfinished_falls"] += int(not recovered and not done[stop - 1, env_id])
            start = stop
    return counts
