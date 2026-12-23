"""M1 validation of the locked CUDA environment and the existing DirectRLEnv lifecycle."""

import importlib
import sys
from pathlib import Path

import pytest
import torch
import warp
import yaml
from isaaclab import sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.app.sim_launcher import launch_simulation, validate_launch
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_ov.physics import OvPhysxManager
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from rl_games.torch_runner import Runner

from calm_isaaclab.simulation import OvPhysxSettings

PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / "configs/simulation/ovphysx.yaml"
ARTICULATION = (
    PROJECT.parent / "IsaacLab_release_3p0/source/isaaclab_ov/test/assets/data/articulation_ordering_branching.usda"
)
NUM_ENVS = 4


@configclass
class SmokeSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.CuboidCfg(size=(20.0, 20.0, 0.1), collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.6)),
    )
    articulation = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Articulation",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ARTICULATION),
            rigid_props=sim_utils.RigidBodyBaseCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.7, 0.0, 0.4)),
        actuators={
            "joints": IdealPDActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=40.0,
                damping=8.0,
                armature=0.25,
                actuator_effort_limit=30.0,
                joint_effort_limit=30.0,
            ),
        },
    )
    cube_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Cube")


@configclass
class SmokeEnvCfg(DirectRLEnvCfg):
    observation_space = 5
    action_space = 4
    state_space = 0
    episode_length_s = 10.0
    scene = SmokeSceneCfg(num_envs=NUM_ENVS, env_spacing=2.0)


class SmokeEnv(DirectRLEnv):
    def __init__(self, cfg: SmokeEnvCfg, settings: OvPhysxSettings):
        self.settings = settings
        super().__init__(cfg)

    def _setup_scene(self):
        self.settings.configure_physics_scene(self.sim.stage)
        self.articulation = self.scene["articulation"]
        self.cube = self.scene["cube"]

    def _pre_physics_step(self, actions):
        self.joint_targets = actions

    def _apply_action(self):
        self.articulation.actuators.target_command.set_position_index(value=self.joint_targets)

    def _get_observations(self):
        joints = self.articulation.data.joint_pos.torch
        cube_height = self.cube.data.root_link_pos_w.torch[:, 2:3]
        return {"policy": torch.cat((joints, cube_height), dim=1)}

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self):
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return terminated, self.episode_length_buf >= self.max_episode_length


def _smoke_cfg(settings: OvPhysxSettings) -> SmokeEnvCfg:
    return SmokeEnvCfg(sim=settings.simulation, decimation=settings.decimation, seed=42)


def test_ovphysx_rejects_kit_visualizer(tmp_path, monkeypatch):
    settings = OvPhysxSettings.from_yaml(CONFIG)
    with pytest.raises(ValueError, match="OvPhysX physics.*cannot be used together"):
        validate_launch(_smoke_cfg(settings), {"visualizer_intent": {"has_kit_visualizer": True}})

    config = yaml.safe_load(CONFIG.read_text())
    config["visualizer"] = "kit"
    path = tmp_path / "kit.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="headless, rerun, or viser"):
        OvPhysxSettings.from_yaml(path)

    monkeypatch.setattr("calm_isaaclab.simulation.has_kit", lambda: True)
    with pytest.raises(RuntimeError, match="active Kit application"):
        OvPhysxSettings.from_yaml(CONFIG)


@pytest.mark.parametrize("visualizer", ["rerun", "viser"])
def test_standalone_visualizer_config(visualizer, tmp_path):
    importlib.import_module(visualizer)
    importlib.import_module(f"isaaclab_visualizers.{visualizer}.{visualizer}_visualizer")
    config = yaml.safe_load(CONFIG.read_text())
    config["visualizer"] = visualizer
    path = tmp_path / f"{visualizer}.yaml"
    path.write_text(yaml.safe_dump(config))
    settings = OvPhysxSettings.from_yaml(path)
    _, kit_sources = validate_launch(_smoke_cfg(settings))
    assert not kit_sources
    assert len(settings.simulation.visualizer_cfgs) == 1


def test_batched_headless_gpu_smoke():
    importlib.import_module("ovphysx.types")

    assert sys.version_info[:2] == (3, 12)
    device = torch.device("cuda:0")
    assert torch.cuda.is_available() and warp.get_device(str(device)).is_cuda
    assert torch.arange(5, device=device).square().sum().item() == 30
    settings = OvPhysxSettings.from_yaml(CONFIG)
    cfg = _smoke_cfg(settings)

    with launch_simulation(cfg):
        env = SmokeEnv(cfg, settings)
        wrapper = None
        try:
            assert OvPhysxManager.get_physx_instance() is not None
            assert env.sim.physics_sim_view is OvPhysxManager.get_physics_sim_view()
            assert env.sim.is_playing() and not env.sim.is_rendering and not env.sim.has_gui
            physics_prim = env.sim.stage.GetPrimAtPath(cfg.sim.physics_prim_path)
            assert physics_prim.GetAttribute("physxScene:enableGPUDynamics").Get() is True
            assert physics_prim.GetAttribute("physxScene:broadphaseType").Get() == "GPU"
            assert physics_prim.GetAttribute("physxScene:solverType").Get() == "TGS"
            assert physics_prim.GetAttribute("physxScene:bounceThreshold").Get() == pytest.approx(0.2)
            for field, capacity in yaml.safe_load(CONFIG.read_text())["gpu_buffers"].items():
                camel_case = field.split("_")[0] + "".join(part.title() for part in field.split("_")[1:])
                assert physics_prim.GetAttribute(f"physxScene:{camel_case}").Get() == capacity

            assert env.step_dt == pytest.approx(1 / 30)
            assert env.articulation.num_instances == env.cube.num_instances == NUM_ENVS
            assert env.articulation.num_joints == 4 and env.articulation.num_bodies == 5
            assert env.cube.data.root_link_pos_w.torch.device == device
            assert env.articulation.data.joint_pos.torch.device == device
            assert torch.unique(env.scene.env_origins, dim=0).shape[0] == NUM_ENVS

            wrapper = RlGamesVecEnvWrapper(env, str(device), clip_obs=10.0, clip_actions=1.0)
            assert Runner().algo_factory is not None
            observation = wrapper.reset()["obs"]
            assert observation.shape == (NUM_ENVS, 5) and observation.device == device
            starting_height = observation[:, 4].clone()
            assert torch.all(starting_height > 0.5)
            contact_sensor = env.scene["cube_contact"]
            assert torch.count_nonzero(contact_sensor.data.net_forces_w.torch).item() == 0

            actions = torch.zeros((NUM_ENVS, 4), device=device)
            actions[:, 0] = torch.tensor([0.25, -0.25, 0.1, -0.1], device=device)
            for _ in range(48):
                obs_dict, rewards, done, _ = wrapper.step(actions)
                observation = obs_dict["obs"]

            forces = contact_sensor.data.net_forces_w.torch
            assert torch.isfinite(observation).all() and torch.isfinite(forces).all()
            assert rewards.shape == done.shape == (NUM_ENVS,) and not done.any()
            assert forces.shape == (NUM_ENVS, 1, 3) and forces.device == device
            torch.testing.assert_close(forces[:, 0, 2], torch.full_like(starting_height, 9.81), atol=0.2, rtol=0)
            torch.testing.assert_close(observation[:, 4], torch.full_like(starting_height, 0.1), atol=0.025, rtol=0)
            torch.testing.assert_close(observation[:, 0], actions[:, 0], atol=0.035, rtol=0)
            assert not any(name in sys.modules for name in ("omni.kit.app", "mujoco", "mujoco_warp"))
            print(
                f"{torch.cuda.get_device_name(device)} | Torch {torch.__version__} | {NUM_ENVS} envs | "
                f"contact z={forces[:, 0, 2].tolist()} N"
            )

            env.episode_length_buf[0] = env.max_episode_length - 1
            _, _, done, extras = wrapper.step(actions)
            assert done.tolist() == [True, False, False, False]
            assert extras["time_outs"].tolist() == [True, False, False, False]
            assert env.episode_length_buf.tolist() == [0, 49, 49, 49]
        finally:
            if wrapper is not None:
                wrapper.close()
            else:
                env.close()
