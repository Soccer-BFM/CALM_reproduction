"""Export deterministic digital-human CALM inference graphs from a playback profile."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from torch import nn
from torch.nn.functional import normalize

from calm_isaaclab.algorithms.models import Policy, read_params
from calm_isaaclab.embodiments.digital_human.mjcf import load_links
from calm_isaaclab.embodiments.digital_human.state import pd_action_parameters


class Encoder(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.normalizer = policy.amp_norm
        self.network = policy.network
        self.features_per_frame = self.normalizer.running_mean.numel()

    def forward(self, history):
        features = self.normalizer(history.reshape(-1, self.features_per_frame)).reshape_as(history)
        return self.network.eval_enc(features)


class LowLevelActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.normalizer = policy.obs_norm
        self.network = policy.network

    def forward(self, observation, latent):
        action, _ = self.network.eval_actor(self.normalizer(observation), latent)
        return action.clamp(-1.0, 1.0)


class HighLevelActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.normalizer = policy.obs_norm
        self.network = policy.network

    def forward(self, observation):
        action, _, _, _ = self.network({"obs": self.normalizer(observation)})
        return normalize(action.clamp(-1.0, 1.0), dim=-1)


def export_graph(directory, name, model, inputs, output_name, reference):
    model.eval()
    names = tuple(inputs)
    arguments = tuple(inputs.values())
    path = directory / f"{name}.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model, arguments, str(path), opset_version=17, dynamo=False,
            input_names=list(names), output_names=[output_name],
            dynamic_axes={key: {0: "batch"} for key in (*names, output_name)},
        )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    errors = {}
    for batch in (1, len(arguments[0])):
        sample = tuple(tensor[:batch] for tensor in arguments)
        expected = reference(*sample).numpy()
        actual, = session.run([output_name], {key: x.numpy() for key, x in zip(names, sample, strict=True)})
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise RuntimeError(f"{name} returned nonfinite values.")
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        errors[str(batch)] = float(np.max(np.abs(actual - expected)))
    return {
        "file": path.name,
        "inputs": {key: tensor.shape[1] for key, tensor in inputs.items()},
        "output": {output_name: actual.shape[1]},
        "max_abs_error_by_batch": errors,
    }


def checkpoint_metadata(path):
    with path.open("rb") as file:
        return {"file": path.name, "sha256": hashlib.file_digest(file, "sha256").hexdigest()}


def export_profile(project, profile, output, llc_override, include_hlc):
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    humanoid = yaml.safe_load((profile.parent / data["humanoid"]).read_text(encoding="utf-8"))["env"]
    if not humanoid["pdControl"]:
        raise ValueError("ONNX export currently supports PD-controlled CALM digital humans.")
    asset = humanoid["asset"]
    links = load_links(project / asset["assetRoot"] / asset["assetFileName"])
    joints = [joint.name for link in links for joint in link.joints]
    offset, scale = pd_action_parameters(links, "cpu")
    llc_path = llc_override or profile.parent / data["llc_checkpoint"]
    llc = Policy(llc_path, read_params(profile.parent / data["llc_config"]), device="cpu")
    if llc.network.mu.out_features != len(joints):
        raise ValueError("LLC action dimension does not match the playback profile's joints.")

    generator = torch.Generator().manual_seed(42)
    history_size = llc.amp_norm.running_mean.numel() * humanoid["numAMPEncObsSteps"]
    history = torch.randn((16, history_size), generator=generator)
    observation = torch.randn((16, llc.obs_norm.running_mean.numel()), generator=generator)
    latent = llc.encode(history)
    graphs = {
        "encoder": export_graph(output, "encoder", Encoder(llc), {"history": history}, "latent", llc.encode),
        "llc": export_graph(
            output, "llc", LowLevelActor(llc), {"observation": observation, "latent": latent},
            "action", llc.action,
        ),
    }
    metadata = {
        "format_version": 1,
        "dtype": "float32",
        "opset": 17,
        "profile": profile.name,
        "checkpoints": {"llc": checkpoint_metadata(llc_path)},
        "graphs": graphs,
        "joint_order": joints,
        "pd_offset_rad": offset.tolist(),
        "pd_scale_rad": scale.tolist(),
        "encoder_history_steps": humanoid["numAMPEncObsSteps"],
    }
    if include_hlc:
        params = read_params(profile.parent / data["hlc_config"])
        hlc_path = profile.parent / data["hlc_checkpoint"]
        hlc = Policy(hlc_path, params, device="cpu", level="hlc")
        task = data.get("task", "heading-conditioned")
        task_sizes = {"heading-conditioned": 3, "heading": 5, "reach": 3, "location": 2, "strike": 15, "block": 18}
        if task not in task_sizes:
            raise ValueError(f"Unknown hierarchical playback task {task!r}.")
        hlc_width = hlc.obs_norm.running_mean.numel()
        if hlc.latent_size != llc.latent_size or hlc_width != observation.shape[1] + task_sizes[task]:
            raise ValueError("HLC observation and latent dimensions do not match the playback profile.")
        llc_steps = int(params["config"]["llc_steps"])
        if llc_steps < 1:
            raise ValueError("HLC configuration must specify at least one LLC step.")
        high_observation = torch.randn((16, hlc_width), generator=generator)
        graphs["hlc"] = export_graph(
            output, "hlc", HighLevelActor(hlc), {"observation": high_observation},
            "latent", lambda x: normalize(hlc.action(x), dim=-1),
        )
        metadata["checkpoints"]["hlc"] = checkpoint_metadata(hlc_path)
        metadata["hlc_task"] = task
        metadata["llc_steps_per_hlc_step"] = llc_steps
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=project / "playback/pretrained.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Override the profile's LLC checkpoint.")
    parser.add_argument("--hierarchical", action="store_true", help="Also export the profile's HLC.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the verified ONNX bundle.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".onnx-") as staging:
        export = Path(staging) / "bundle"
        export.mkdir()
        export_profile(project, args.profile, export, args.checkpoint, args.hierarchical)
        export.rename(args.output)
    print(args.output / "metadata.json")


if __name__ == "__main__":
    main()
