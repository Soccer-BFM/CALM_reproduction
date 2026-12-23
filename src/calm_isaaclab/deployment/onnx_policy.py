"""CPU inference for the exported CALM graphs, with NumPy inputs and outputs."""

import json

import numpy as np


class OnnxCalmPolicy:
    def __init__(self, directory, *, hierarchical=False):
        import onnxruntime as ort

        self.metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata.get("format_version") != 1 or self.metadata.get("dtype") != "float32":
            raise ValueError(f"Unsupported CALM ONNX bundle in {directory}.")
        graphs = self.metadata["graphs"]
        keys = ("encoder", "llc", "hlc") if hierarchical else ("encoder", "llc")
        if any(key not in graphs for key in keys):
            raise ValueError(f"Missing a required CALM ONNX graph in {directory}.")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.sessions = {}
        for key in keys:
            path = directory / f"{key}.onnx"
            if graphs[key]["file"] != path.name:
                raise ValueError(f"Unexpected {key} graph name in {directory}.")
            self.sessions[key] = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"],
            )
        self.observation_size = graphs["llc"]["inputs"]["observation"]
        self.latent_size = graphs["llc"]["inputs"]["latent"]
        self.history_size = graphs["encoder"]["inputs"]["history"]
        self.action_size = graphs["llc"]["output"]["action"]
        self.pd_offset = np.asarray(self.metadata["pd_offset_rad"], dtype=np.float32)
        self.pd_scale = np.asarray(self.metadata["pd_scale_rad"], dtype=np.float32)
        if self.pd_offset.shape != (self.action_size,) or self.pd_scale.shape != (self.action_size,):
            raise ValueError(f"Invalid PD parameter dimensions in {directory}.")
        if self.latent_size != graphs["encoder"]["output"]["latent"]:
            raise ValueError(f"Encoder and LLC latent dimensions differ in {directory}.")
        if hierarchical:
            self.high_observation_size = graphs["hlc"]["inputs"]["observation"]
            if self.latent_size != graphs["hlc"]["output"]["latent"]:
                raise ValueError(f"HLC and LLC latent dimensions differ in {directory}.")

    def encode(self, history):
        latent, = self.sessions["encoder"].run(["latent"], {"history": history})
        return latent

    def action(self, observation, latent):
        action, = self.sessions["llc"].run(["action"], {"observation": observation, "latent": latent})
        return action

    def high_level_latent(self, observation):
        latent, = self.sessions["hlc"].run(["latent"], {"observation": observation})
        return latent

    def pd_target(self, action):
        return self.pd_offset + self.pd_scale * action
