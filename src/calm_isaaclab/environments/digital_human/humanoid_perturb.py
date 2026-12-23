"""CALM digital-human robustness task using the original falling-block assets."""

from dataclasses import MISSING
from itertools import accumulate
import torch
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.utils import configclass

from .humanoid import HumanoidSceneCfg
from .humanoid_amp import HumanoidAmpEnv, HumanoidAmpEnvCfg, make_amp_humanoid_cfg
from .projectiles import projectile_spawner


_INTERVALS = (60, 7, 10, 35, 2, 2, 3, 2, 2, 3, 2, 60, 300)
_LAUNCH_STEPS = tuple(accumulate(_INTERVALS))


@configclass
class HumanoidPerturbSceneCfg(HumanoidSceneCfg):
    projectiles: RigidObjectCollectionCfg = MISSING


@configclass
class HumanoidPerturbEnvCfg(HumanoidAmpEnvCfg):
    launch_projectiles: bool = True


def make_perturb_cfg(project, humanoid, settings, motion, *, num_envs=None, seed=42, launch_projectiles=True):
    base = make_amp_humanoid_cfg(project, humanoid, settings, motion, num_envs=num_envs, seed=seed)
    cfg = HumanoidPerturbEnvCfg(**vars(base), launch_projectiles=launch_projectiles)
    asset_dir = project / "calm/data/assets/mjcf"
    collision = cfg.scene.ground.spawn.collision_props
    small_block = projectile_spawner(asset_dir / "block_projectile.urdf", 200.0, collision)
    large_block = projectile_spawner(asset_dir / "block_projectile_large.urdf", 100.0, collision)
    objects = {
        f"projectile_{index}": RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Projectile_{index:02d}",
            spawn=large_block if index == 11 else small_block,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(200.0 + index, 0.0, 1.0)),
        )
        for index in range(len(_LAUNCH_STEPS))
    }
    cfg.scene = HumanoidPerturbSceneCfg(**vars(cfg.scene), projectiles=RigidObjectCollectionCfg(rigid_objects=objects))
    cfg.scene.body_contact.filter_prim_paths_expr = [obj.prim_path for obj in objects.values()]
    cfg.scene.body_contact.history_length = cfg.decimation
    cfg.early_termination = False
    return cfg


class HumanoidPerturbEnv(HumanoidAmpEnv):
    def __init__(self, cfg, settings):
        super().__init__(cfg, settings)
        self.projectiles = self.scene["projectiles"]
        self._torso = self.humanoid.body_names.index("torso")
        steps = _LAUNCH_STEPS if cfg.launch_projectiles else ()
        self._launch_steps = torch.tensor(steps, dtype=torch.long, device=self.device)
        self._launch_period = _LAUNCH_STEPS[-1] + 1

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        poses = self.projectiles.data.default_body_pose.torch[env_ids]
        poses[..., :3] += self.scene.env_origins[env_ids, None]
        self.projectiles.write_body_pose_to_sim_index(body_poses=poses, env_ids=env_ids)
        velocity = self.projectiles.data.default_body_vel.torch[env_ids]
        self.projectiles.write_body_velocity_to_sim_index(body_velocities=velocity, env_ids=env_ids)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        # The source task writes the launch state after physics, for use on the next step.
        previous_step = (self.episode_length_buf - 1).remainder(self._launch_period)
        launch = (self.episode_length_buf[:, None] > 0) & (previous_step[:, None] == self._launch_steps)
        self.extras["perturb_launch"] = launch.any(dim=1)
        env_ids, body_ids = launch.nonzero(as_tuple=True)
        if env_ids.numel():
            self._launch_projectiles(env_ids, body_ids)

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        # Capture contacts across all physics substeps and posture before autoreset.
        forces = self.contact.data.normal_force_matrix_w_history.torch
        self.extras["projectile_force"] = forces.norm(dim=-1).amax(dim=(1, 2, 3))
        data = self.humanoid.data
        self.extras["pelvis_height"] = data.root_link_pose_w.torch[:, 2] - self.scene.env_origins[:, 2]
        torso_xy = data.body_link_pose_w.torch[:, self._torso, 3:5]
        self.extras["torso_up"] = 1.0 - 2.0 * torso_xy.square().sum(dim=1)
        return terminated, timed_out

    def _launch_projectiles(self, env_ids, body_ids):
        # The collection's fused writer writes every rigid body of the selected environments.
        projectiles = self.projectiles.data
        poses = projectiles.body_link_pose_w.torch[env_ids]
        velocities = projectiles.body_com_vel_w.torch[env_ids]
        rows = torch.arange(len(env_ids), device=self.device)
        launch_pose = projectiles.default_body_pose.torch[env_ids, body_ids]
        data = self.humanoid.data
        samples = torch.rand((len(env_ids), 4), device=self.device)
        angle = 2.0 * torch.pi * samples[:, 0]
        radius = 4.0 + samples[:, 1]
        root = data.root_link_pose_w.torch[env_ids, :3]
        launch_pose[:, 0] = root[:, 0] + radius * angle.cos()
        launch_pose[:, 1] = root[:, 1] - radius * angle.sin()
        launch_pose[:, 2] = self.scene.env_origins[env_ids, 2] + 0.25 + 1.75 * samples[:, 2]
        poses[rows, body_ids] = launch_pose

        target = data.body_link_pos_w.torch[env_ids, self._torso]
        delta = target - launch_pose[:, :3]
        direction = torch.nn.functional.normalize(delta + 0.1 * torch.randn_like(delta), dim=-1)
        velocity = launch_pose.new_zeros((env_ids.numel(), 6))
        velocity[:, :3] = direction * (30.0 + 10.0 * samples[:, 3:4])
        velocity[:, :2] += data.body_com_vel_w.torch[env_ids, self._torso, :2]
        velocities[rows, body_ids] = velocity
        self.projectiles.write_body_pose_to_sim_index(body_poses=poses, env_ids=env_ids)
        self.projectiles.write_body_velocity_to_sim_index(body_velocities=velocities, env_ids=env_ids)
