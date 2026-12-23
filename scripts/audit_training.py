"""Audit a CALM training checkpoint against the complete TensorBoard event segment."""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


COUNTERS = (
    "diagnostics/nonfinite_physics_transitions",
    "diagnostics/out_of_range_amp_transitions",
)


def verify_finite(value, name):
    if torch.is_tensor(value):
        if not value.isfinite().all():
            raise ValueError(f"The checkpoint contains nonfinite values in {name}.")
    elif isinstance(value, dict):
        for key, child in value.items():
            verify_finite(child, f"{name}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            verify_finite(child, f"{name}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"The checkpoint contains a nonfinite value in {name}.")


def audit(checkpoint, event_file):
    # Numbered snapshots and the rolling checkpoint use atomic replacement during training.
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        state = torch.load(file, map_location="cpu", weights_only=True)
    required = {"epoch", "frame", "model", "optimizer"}
    if not required <= state.keys():
        raise ValueError("Use a full training checkpoint with model, optimizer, epoch and frame.")
    verify_finite(state, "checkpoint")
    epoch, frame = int(state["epoch"]), int(state["frame"])

    events = EventAccumulator(str(event_file), size_guidance={"scalars": 0}).Reload()
    tags = events.Tags()["scalars"]
    if "info/epochs" not in tags or "performance/torch_reserved_peak_mib" not in tags:
        raise ValueError("The event file is missing the CALM iteration markers.")
    markers = [row for row in events.Scalars("info/epochs") if row.value <= epoch]
    if not markers or markers[-1].value != epoch:
        raise ValueError(f"The event file does not cover checkpoint epoch {epoch}.")
    first = int(markers[0].value)
    if any(row.value != first + index for index, row in enumerate(markers)):
        raise ValueError("The event file has gaps or overlapping iteration markers.")
    last = markers[-1].step
    frames_per_iteration = frame - last
    expected = [markers[0].step + index * frames_per_iteration for index in range(len(markers))]
    if frames_per_iteration <= 0 or [row.step for row in markers] != expected:
        raise ValueError("The event frame indices do not match the checkpoint's sampling cadence.")

    last_writes = [row.wall_time for row in events.Scalars("performance/torch_reserved_peak_mib") if row.step == last]
    if len(last_writes) != 1:
        raise ValueError(f"The final metrics for epoch {epoch} are missing or duplicated.")
    scalars = {tag: [row for row in events.Scalars(tag) if row.wall_time <= last_writes[0]] for tag in tags}
    for tag, rows in scalars.items():
        if any(not math.isfinite(row.value) for row in rows):
            raise ValueError(f"TensorBoard contains a nonfinite value in {tag}.")
    counters = {}
    for tag in COUNTERS:
        rows = scalars.get(tag, ())
        if [row.step for row in rows] != expected:
            raise ValueError(f"TensorBoard has missing or overlapping counts for {tag}.")
        if any(row.value < 0 or row.value != int(row.value) for row in rows):
            raise ValueError(f"TensorBoard has an invalid count for {tag}.")
        counters[tag] = int(sum(row.value for row in rows))

    recent_frames = set(expected[-50:])
    recent_epochs = set(range(max(first, epoch - 49), epoch + 1))
    medians = {}
    for tag in ("performance/iteration_s", "performance/rollout_s", "performance/update_s",
                "episode_lengths/iter", "rewards0/iter", "info/conditional_disc_reward_mean",
                "info/disc_reward_mean"):
        if tag not in scalars:
            continue
        steps = recent_epochs if tag.endswith("/iter") else recent_frames
        values = [row.value for row in scalars.get(tag, ()) if row.step in steps]
        medians[tag] = {"median": statistics.median(values) if values else None, "records": len(values)}

    amp_state = state.get("amp_input_mean_std")
    variance = float(amp_state["running_var"].max()) if amp_state is not None else None
    optimizer_steps = Counter(
        int(parameter_state["step"])
        for parameter_state in state["optimizer"]["state"].values()
        if "step" in parameter_state
    )
    scaler = state.get("scaler", {})
    return {
        "checkpoint": str(checkpoint),
        "event_file": str(event_file),
        "first_epoch": first,
        "epoch": epoch,
        "frame": frame,
        "samples_per_iteration": frames_per_iteration,
        "tags": sum(bool(rows) for rows in scalars.values()),
        "all_finite": True,
        "transition_counters": counters,
        "recent_50": medians,
        "amp_variance_max": variance,
        "optimizer_step_histogram": {str(step): count for step, count in sorted(optimizer_steps.items())},
        "loss_scale": scaler.get("scale"),
        "checkpoint_sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("event_file", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.event_file.is_file():
        parser.error("Pass the TensorBoard event file for the checkpoint's training segment.")
    try:
        report = audit(args.checkpoint, args.event_file)
    except ValueError as error:
        parser.error(str(error))
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
