"""OvPhysX configuration for CALM Direct Workflow tasks."""

from dataclasses import dataclass
from pathlib import Path

import yaml
from isaaclab.sim import SimulationCfg
from isaaclab.utils.version import has_kit
from isaaclab_ov.physics import OvPhysxCfg
from pxr import Sdf, Usd, UsdPhysics


@dataclass(frozen=True)
class OvPhysxSettings:
    simulation: SimulationCfg
    decimation: int
    solver_type: str
    bounce_threshold_velocity: float

    @classmethod
    def from_yaml(cls, path: Path, *, visualizer: str | None = None) -> "OvPhysxSettings":
        """Load CALM's simulation settings and resolve the standalone visualizer."""
        if has_kit():
            raise RuntimeError("OvPhysX cannot run in a process that already has an active Kit application.")

        with path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if config["backend"] != "ovphysx":
            raise ValueError("CALM requires the OvPhysX backend.")

        visualizer = config["visualizer"] if visualizer is None else visualizer
        visualizers = []
        if visualizer == "rerun":
            from isaaclab_visualizers.rerun import RerunVisualizerCfg

            visualizers.append(RerunVisualizerCfg(bind_address="127.0.0.1"))
        elif visualizer == "viser":
            from isaaclab_visualizers.viser import ViserVisualizerCfg

            visualizers.append(ViserVisualizerCfg(bind_address="127.0.0.1"))
        elif visualizer != "headless":
            raise ValueError("OvPhysX visualizer must be headless, rerun, or viser.")

        scene = config["physics_scene"]
        if scene["solver_type"] not in ("TGS", "PGS"):
            raise ValueError("The USD PhysicsScene solver must be TGS or PGS.")

        decimation = config["decimation"]
        simulation = SimulationCfg(
            physics=OvPhysxCfg(**config["gpu_buffers"]),
            device=config["device"],
            dt=config["physics_dt"],
            gravity=tuple(config["gravity"]),
            render_interval=decimation,
            visualizer_cfgs=visualizers,
            use_newton_actuators=False,
        )
        return cls(simulation, decimation, scene["solver_type"], scene["bounce_threshold_velocity"])

    def configure_physics_scene(self, stage: Usd.Stage) -> None:
        """Author solver settings after stage creation and before starting physics."""
        scene = UsdPhysics.Scene.Get(stage, self.simulation.physics_prim_path)
        if not scene:
            raise RuntimeError(f"USD PhysicsScene is missing at {self.simulation.physics_prim_path}.")
        prim = scene.GetPrim()
        prim.CreateAttribute("physxScene:solverType", Sdf.ValueTypeNames.String).Set(self.solver_type)
        prim.CreateAttribute("physxScene:bounceThreshold", Sdf.ValueTypeNames.Float).Set(
            self.bounce_threshold_velocity
        )
