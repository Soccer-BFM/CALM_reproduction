# M0 · Isaac Gym → Isaac Lab 3.0 + OvPhysX

目标源码 commit 为 `0e073af84d22439a71dcbb5078d37e354673c058`。下表是 M0 的静态映射。写入、接触与物理等价性的验证由后续里程碑执行。 [Isaac Lab 迁移指南](https://docs.nvidia.com/isaaclab/isaac-lab/migrating-to-3-0) · [OvPhysX 后端说明](https://docs.nvidia.com/isaaclab/3.0/concepts/physics-backends)

## 仿真 API 对照

| 调用组 | 原版调用 | 迁移接口和校验点 |
|---|---|---|
| 启动与仿真管理 | `gymapi.acquire_gym`；`gym.initialize/create_sim/set_sim_params`；`self.gym.create_sim/prepare_sim/get_sim_params/set_sim_params`；`gymapi.SimParams`；`gymutil.parse_sim_config` | `SimulationCfg(physics=OvPhysxCfg())` + `DirectRLEnv` 自主管理 `SimulationContext`。把外部计时、USD PhysicsScene solver 属性、GPU buffer、资产级位置/速度迭代分开配置。校验实际设备、重力、60 Hz Gym 外层步长、两次 substep 与 30 Hz 控制。 |
| 场景和对象 | `create_env`、`create_actor`、`load_asset`、`add_ground`；`gymapi.AssetOptions/PlaneParams/Transform/Vec3/Quat` | `InteractiveSceneCfg`、`ArticulationCfg`、`RigidObjectCfg`、USD spawner、`GroundPlaneCfg` 和材质。克隆场景并验证碰撞过滤；环境以 USD prim 与环境索引定位。MJCF 到 USD 使用离线转换。 |
| 名称、数量、驱动属性 | `find_actor_handle`、`find_actor_rigid_body_handle`、`find_asset_rigid_body_index`，`get_{actor,asset}_rigid_body_count`、`get_asset_{actuator_properties,dof_count,dof_properties,joint_count}`、`get_actor_dof_properties`、`set_actor_dof_properties` | `scene[name]`、`Articulation.find_bodies/find_joints`、`body_names/joint_names` 和 `num_bodies/num_joints`，`data.joint_pos_limits` 与 actuator 配置。从运行时位置/轴与原资产双向建索引，保持原 offset、scale、刚度、阻尼、限位、effort、armature。校验 3 DoF 组的运动学与局部旋转。 |
| 仿真循环 | `simulate/fetch_results/get_frame_count` | Direct hooks 由 `DirectRLEnv.step` 调用，经 `scene.write_data_to_sim()`、仿真步进及 `scene.update()` 更新时间戳。独立迁移 getup 预热和 playback 的特殊步进，禁止重复推进全 batch 才完成 subset reset。 |
| 根部与关节状态读取 | `acquire/refresh_actor_root_state_tensor`、`acquire/refresh_dof_state_tensor` | `asset.data.root_link_pose_w` 与显式选择的 link/CoM 速度，`data.joint_pos/joint_vel`。从 ProxyArray 的 `.torch` 取视图，需跨步保存时制作快照。关节张量按 CALM DOF 次序排列。 |
| body 状态读取 | `acquire/refresh_rigid_body_state_tensor` | `data.body_link_pose_w` 与相应 link/CoM 速度；以 body 名获取和排列。加入命名道具状态时保持 17 槽、对应世界坐标及 Gym 速度语义。 |
| 接触和力传感 | `acquire/refresh_net_contact_force_tensor`、`acquire/refresh_force_sensor_tensor`、`acquire/refresh_dof_force_tensor`、`create_asset_force_sensor`、`enable_actor_dof_force_sensors` | `ContactSensorCfg` 与 `ContactSensor.data.net_forces_w` 用于接触判定。OvPhysX 提供 `JointWrenchSensor`；关节 wrench、脚部 wrench、net contact force、actuator effort 各有不同参考系与含义，不能直接共用。终止对照需覆盖落地、允许接触 body、无接触、力阈值与亚步收集口径。 |
| 索引写入与 reset | `set_actor_root_state_tensor_indexed`、`set_dof_state_tensor_indexed` | 按资产调用 `write_root_link_pose_to_sim_index`、`write_root_link_velocity_to_sim_index` 或明确使用 CoM 速度写入，分别调用 `write_joint_position_to_sim_index`、`write_joint_velocity_to_sim_index`。输入是选中环境的紧凑数组；Gym 全局 actor ID 换成对应资产的 env ID。将世界/场景原点变换局限在适配层。验证首次读取、姿态/速度和未选环境状态。 |
| 动作 | `set_dof_position_target_tensor`、`set_dof_actuation_force_tensor` | `asset.actuators.target_command.set_position_index/set_effort_index` 配合 `scene.write_data_to_sim()`。在 CALM 顺序计算原 PD 或原 effort，再排列到 OvPhysX 次序。维持 rollout 中动作值和输入仿真的裁剪路径。 |
| Torch 交换 | `gymtorch.wrap_tensor/unwrap_tensor` | 读路径用 `ProxyArray.torch` 和显式张量快照，写路径使用公开 index/mask API。后端的数据寿命、非连续排列、同步和 dtype 分别验证，避免 CPU 往返。 |
| 姿态与坐标 | `isaacgym.torch_utils` 的星号导入及现有 CALM 数学 | 保持 CALM/Poselib 的 xyzw。此 commit 的 OvPhysX pose 写入和 `wp.quatf/wp.transformf` 也为 xyzw。USD 四元数由 USD 类型独立处理，欧拉/轴角、heading 去除、速度参考点、重心偏置必须按具体调用验证。用非单位姿态及非零角速度覆盖方向和速度变换。 |
| CLI、viewer、标记 | `gymutil.parse_arguments`；`create_viewer/query_viewer_has_closed/query_viewer_action_events/subscribe_viewer_keyboard_event/subscribe_viewer_mouse_event/poll_viewer_events`；`step_graphics/draw_viewer/viewer_camera_look_at/get_viewer_camera_transform/add_lines/clear_lines/set_rigid_body_color`；`CameraProperties` | 训练 CLI 使用明确的 task 和配置注册；调试状态交给 Rerun/Viser 或纯 headless。视觉标记单独创作，不改变物理 actor 排序；调试渲染和用户交互与训练步进解耦。 |
| 动态属性 | `set_actor_scale`；`get_property_{getter,setter}_map/get_default_setter_args/check_buckets/generate_random_samples/apply_random_samples` | 场景构建属性、reset/interval event、action/observation noise model 和 OvPhysX 实际支持的 indexed property writes。保持启用条件、采样分布、触发频率和观测顺序。资产 scale 变化需验证克隆及碰撞几何的一致性。 |

上表中的方法在 Lab 侧可从 [DirectRLEnv](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/source/isaaclab/isaaclab/envs/direct_rl_env.py)、[OvPhysX articulation](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/source/isaaclab_ov/isaaclab_ov/assets/articulation/articulation.py)、[OvPhysX PhysicsManager](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/source/isaaclab_ov/isaaclab_ov/physics/ovphysx_manager.py) 和 [RL-Games VecEnv](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/source/isaaclab_rl/isaaclab_rl/rl_games/rl_games.py) 核对。

## DirectRLEnv 与原版 rollout 对齐

沿用原有 `DirectRLEnv.step/reset` 与自动 reset 流程。通过 `DirectRLEnvCfg`、CALM 任务 hooks 和 RL-Games 环境适配器接入。基类、已有任务实现和 Isaac Lab 源码保留在原版本。

1. `_pre_physics_step` 处理每个控制帧动作，`_apply_action` 写入后端目标。完成最后物理步后，在 `_get_dones` 或奖励路径同步原步进计数和末帧快照。终止与超时分开计算。仅推进一次 AMP 历史，保留当前 transition 的 `amp_obs`。
2. Lab 默认在同一步先计算 done 和 reward，再 reset，最终返回新 episode 的观测。启用 `compute_final_obs` 并验证其快照能跨 reset 保留，在 RL-Games 适配器里让旧 rollout 获得终止前 transition 观测，给下次策略循环缓存 reset 后观测。timeout 使用终止前观测和当步 latent 做 bootstrap，真正终止将 next value 清零。保留 CALM 的 `terminate` 和 `done` 含义。
3. CALM 的 `env_reset(env_ids)` 每个 rollout 步开始时显式调用，空 ids 应无副作用；对已由 Lab reset 的集合复用缓存，避免第二次物理 reset。合并进度、latent 刷新及默认/参考/恢复历史初始化。另保留用户或推理入口发起的主动 reset。
4. RL-Games 适配需暴露 `amp_observation_space`、`enc_amp_observation_space`、`task_obs_size`，以及 demo sampling、progress、任务条件输入和指定环境 reset。每项在迁移边界集中适配；原 runner 的标准 wrapper 提供参考。
5. 原活动入口 `parse_task` 从训练配置根读取裁剪参数，缺省为 `clip_observations=inf`、`clip_actions=1.0`。历史类构造函数的默认 `clip_observations=5.0` 在此被覆盖。对单独调用历史 wrapper 和通过 runner 启动分别验收。

## 静态调用清单

在 CALM 基线的 73 个 Python 文件运行 AST 扫描。下表覆盖 `self.gym`、`gym`、`gymapi`、`gymtorch`、`gymutil` 接收者的 71 个不同调用表达式和 225 个调用点。间接调用的属性 getter/setter、直接导入的 Gym helper 和 `torch_utils` 已在上文映射。文件名相对于 `calm/` 下的任务或工具模块。

| 原调用 | 次数 | 文件 |
|---|---:|---|
| `gym.create_sim` | 2 | gym_util.py |
| `gym.create_viewer` | 1 | gym_util.py |
| `gym.initialize` | 1 | gym_util.py |
| `gym.set_sim_params` | 1 | gym_util.py |
| `gym.subscribe_viewer_keyboard_event` | 1 | gym_util.py |
| `gym.subscribe_viewer_mouse_event` | 1 | gym_util.py |
| `gymapi.AssetOptions` | 8 | humanoid.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py |
| `gymapi.CameraProperties` | 1 | base_task.py |
| `gymapi.PlaneParams` | 1 | humanoid.py |
| `gymapi.Quat` | 1 | humanoid.py |
| `gymapi.SimParams` | 2 | config.py, gym_util.py |
| `gymapi.Transform` | 8 | humanoid.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py |
| `gymapi.Vec3` | 21 | base_task.py, gym_util.py, humanoid.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_reach.py |
| `gymapi.acquire_gym` | 2 | base_task.py, gym_util.py |
| `gymtorch.unwrap_tensor` | 33 | humanoid.py, humanoid_amp_getup.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py, humanoid_view_motion.py, vec_task.py |
| `gymtorch.wrap_tensor` | 12 | humanoid.py, humanoid_block.py, humanoid_perturb.py, humanoid_strike.py, vec_task.py |
| `gymutil.parse_arguments` | 1 | config.py |
| `gymutil.parse_sim_config` | 1 | config.py |
| `self.gym.acquire_actor_root_state_tensor` | 1 | humanoid.py |
| `self.gym.acquire_dof_force_tensor` | 1 | humanoid.py |
| `self.gym.acquire_dof_state_tensor` | 1 | humanoid.py |
| `self.gym.acquire_force_sensor_tensor` | 1 | humanoid.py |
| `self.gym.acquire_net_contact_force_tensor` | 4 | humanoid.py, humanoid_block.py, humanoid_perturb.py, humanoid_strike.py |
| `self.gym.acquire_rigid_body_state_tensor` | 1 | humanoid.py |
| `self.gym.add_ground` | 1 | humanoid.py |
| `self.gym.add_lines` | 7 | humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py, humanoid_strike_fsm.py |
| `self.gym.clear_lines` | 8 | humanoid.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py, humanoid_strike_fsm.py |
| `self.gym.create_actor` | 8 | humanoid.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py |
| `self.gym.create_asset_force_sensor` | 2 | humanoid.py |
| `self.gym.create_env` | 1 | humanoid.py |
| `self.gym.create_sim` | 1 | base_task.py |
| `self.gym.create_viewer` | 1 | base_task.py |
| `self.gym.draw_viewer` | 1 | base_task.py |
| `self.gym.enable_actor_dof_force_sensors` | 1 | humanoid.py |
| `self.gym.fetch_results` | 2 | base_task.py |
| `self.gym.find_actor_handle` | 2 | base_task.py |
| `self.gym.find_actor_rigid_body_handle` | 8 | humanoid.py, humanoid_block.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py |
| `self.gym.find_asset_rigid_body_index` | 2 | humanoid.py |
| `self.gym.get_actor_dof_properties` | 1 | humanoid.py |
| `self.gym.get_actor_rigid_body_count` | 1 | base_task.py |
| `self.gym.get_asset_actuator_properties` | 1 | humanoid.py |
| `self.gym.get_asset_dof_count` | 1 | humanoid.py |
| `self.gym.get_asset_dof_properties` | 1 | humanoid.py |
| `self.gym.get_asset_joint_count` | 1 | humanoid.py |
| `self.gym.get_asset_rigid_body_count` | 1 | humanoid.py |
| `self.gym.get_frame_count` | 1 | base_task.py |
| `self.gym.get_sim_params` | 2 | base_task.py |
| `self.gym.get_viewer_camera_transform` | 1 | humanoid.py |
| `self.gym.load_asset` | 8 | humanoid.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py |
| `self.gym.poll_viewer_events` | 1 | base_task.py |
| `self.gym.prepare_sim` | 1 | base_task.py |
| `self.gym.query_viewer_action_events` | 1 | base_task.py |
| `self.gym.query_viewer_has_closed` | 1 | base_task.py |
| `self.gym.refresh_actor_root_state_tensor` | 4 | humanoid.py |
| `self.gym.refresh_dof_force_tensor` | 1 | humanoid.py |
| `self.gym.refresh_dof_state_tensor` | 2 | humanoid.py |
| `self.gym.refresh_force_sensor_tensor` | 1 | humanoid.py |
| `self.gym.refresh_net_contact_force_tensor` | 3 | humanoid.py, humanoid_block.py |
| `self.gym.refresh_rigid_body_state_tensor` | 2 | humanoid.py |
| `self.gym.set_actor_dof_properties` | 1 | humanoid.py |
| `self.gym.set_actor_root_state_tensor_indexed` | 11 | humanoid.py, humanoid_amp_getup.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_perturb.py, humanoid_reach.py, humanoid_strike.py, humanoid_view_motion.py |
| `self.gym.set_actor_scale` | 1 | base_task.py |
| `self.gym.set_dof_actuation_force_tensor` | 2 | humanoid.py, humanoid_view_motion.py |
| `self.gym.set_dof_position_target_tensor` | 1 | humanoid.py |
| `self.gym.set_dof_state_tensor_indexed` | 3 | humanoid.py, humanoid_amp_getup.py, humanoid_view_motion.py |
| `self.gym.set_rigid_body_color` | 8 | base_task.py, humanoid.py, humanoid_block.py, humanoid_heading.py, humanoid_location.py, humanoid_reach.py |
| `self.gym.set_sim_params` | 1 | base_task.py |
| `self.gym.simulate` | 3 | base_task.py, humanoid_amp_getup.py, humanoid_block.py |
| `self.gym.step_graphics` | 1 | base_task.py |
| `self.gym.subscribe_viewer_keyboard_event` | 2 | base_task.py |
| `self.gym.viewer_camera_look_at` | 3 | base_task.py, humanoid.py |
