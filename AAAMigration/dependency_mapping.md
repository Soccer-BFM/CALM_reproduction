# M0 · 依赖映射

## 模块职责和改动范围

| 源码 | 依赖和迁移归属 |
|---|---|
| `run.py`、`utils/config.py`、`utils/parse_task.py` | 保留任务与训练配置名、seed、runner 注册和日志。重写 Gym CLI/SimParams、task 构造和注册适配。原 `rlgpu` 导入无调用，`rlgpu` 环境注册名由兼容层保留。WandB/Horovod 从按需分支导入，单卡按原 `multi_gpu: False`。 |
| `env/tasks/base_task.py`、`vec_task.py`、`vec_task_wrappers.py` | 重写仿真生命周期、场景、set/get 与 viewer，替换为 DirectRLEnv、Gymnasium 和 CALM 专用 RL-Games 适配。保留动作/观测裁剪和分环境 reset 契约。 |
| `env/tasks/humanoid.py` | Gym 依赖集中在构建、全局张量、名称/ID、驱动、reset 与渲染。Torch 观测、PD 目标、奖励和终止公式可以复用，移植隐式 Gym 数学函数。 |
| `env/tasks/humanoid_amp.py`、`humanoid_amp_task.py`、`humanoid_amp_getup.py` | 保留 AMP/demo、任务 hook、state init、getup 恢复计数。改写 subset 写入、历史捕获和倒地初始化步进。 |
| `env/tasks/humanoid_{heading,heading_conditioned,location,reach,strike,perturb,block,view_motion,location_fsm,strike_fsm}.py` | 保留 Torch 观测、任务逻辑与原 viewer 无关的状态机。重写辅助刚体/标记、接触、状态写入与调试绘图。ViewMotion 使用单步、不同的播放时间增量及禁用驱动力语义。 |
| `learning/{calm,amp,hrl}_{network_builder,models}.py` | 网络计算依赖 PyTorch 与 RL-Games builder/model 协议，无 Gym 物理调用。保持层数、初始化、分布、输出 key、state_dict 路径。版本协议单独适配。 |
| `learning/{common,amp,calm}_agent.py`、`amp_datasets.py`、`replay_buffer.py` | 保留 PPO/AMP/CALM loss、采样、GAE、replay、optimizer 和张量布局。AMP/CALM agent 的 `isaacgym.torch_utils` 改为纯 Torch 与本地数学。修补旧 RL-Games 基类接口和任务对象耦合。ReplayBuffer 可直接复用。 |
| `learning/{common,amp,calm,hrl,hrl_fsm}_players.py`、`{hrl,hrl_conditioned}_agent.py` | 保留 player、HLC 及任务条件控制。迁移 legacy `gym.spaces` 及 `env.task` 属性访问，保留 `llc_checkpoint` 加载、输入裁剪、归一化与高低层步进。CALM player 的 Gym 数学导入需替换。 |
| `utils/{torch_utils,gym_util}.py` | 现有 exp-map、heading、SLERP 公式可复用。显式移植原 `isaacgym.torch_utils` 所用的 quat mul/rotate/conjugate、angle-axis、normalize、random、axis、`to_torch` 辅助。对照原 xyzw、边界值、dtype 和广播。Gym 生命周期 helper 重写，纯数据变换按调用关系保留。 |
| `utils/{motion_lib,device_dtype_mixin}.py`、`poselib/poselib/{core,skeleton}` | 复用 PoseLib 骨架/FK、字典读入、原权重和时间逻辑、纯 Torch 的 motion buffers。替换 Gym math 符号、处理依赖和 numpy/torch API 变化。保留原 FPS、骨架次序及 xyzw。 |
| `poselib/{fbx_importer,mjcf_importer,generate_amp_humanoid_tpose,retarget_motion}.py`、`poselib/poselib/visualization` | 原离线工具和绘图用途。FBX SDK、Matplotlib、Seaborn 按需加载；保持原有脚本供历史复现，M3 读取原 NPY 不依赖重新导入 FBX 或生成轨迹。 |
| `utils/logger.py`、包初始化文件 | 保留日志行为，替换老 `tensorboard_logger` 依赖入口为可在新环境安装的 TensorBoard 写入路径。包初始化保持轻量。 |

73 个跟踪的 Python 文件均静态解析并扫描导入。依赖范围含直接导入、继承、星号导入和间接访问。每个物理 API 调用组见 [对照表](isaacgym_to_isaaclab_mapping.md)。

## 发行环境

| 用途 | 原版 → 迁移环境 |
|---|---|
| Python 和包管理 | 原版 requirements 固定的是旧运行时依赖。Isaac Lab 发行分支声明 Python `>=3.12,<3.13`，用 uv 固定独立环境和提交。 |
| 物理 | Isaac Gym + gymapi/gymtorch/gymutil → `SimulationCfg(physics=OvPhysxCfg())`，发行分支 extra 为 `ovphysx==0.6.4.72118723` + `ovstage==0.2.1.385922`。PhysicsScene solver 属性来自 USD；GPU 容量来自 OvPhysxCfg。 |
| Torch | `torch==1.8.1` → 发行分支 `torch==2.11.0`，其 Linux GPU 包索引为 cu130。M0 已有环境能读原权重，CUDA 张量运算和 Warp/OvPhysX 互操作留给 M1。 |
| 数组、配置 | `numpy==1.21.1` → 发行分支锁定版本，校验 NumPy 2.x 行为。显式包含实际需要的 `PyYAML`、`scipy` 与 `typing_extensions`，移除过时别名时保持 dtype。 |
| RL-Games | 上游 CALM `rl-games==1.1.4` → Isaac Lab `rl-games` extra 所固定的 [Isaac Sim fork commit](https://github.com/isaac-sim/rl_games/tree/5cf4f9ff07e9a01bbefd167cf19b6804b294b51c)。核对 API 和默认值并保留 CALM 自定义 agent。 |
| 环境空间 | CALM 旧 `gym` → Lab boundary 使用 Gymnasium，发行分支 RL extra 仍带兼容 `gym` 和 `standard-distutils`。 |
| 日志、可视化和导出 | `tensorboard==1.15.0`、`termcolor==1.1.0` 用 Python 3.12 兼容版本。WandB 为可选记录。Rerun/Viser 为可选 standalone visualizer。ONNX/ONNX Runtime 属于后续部署环境。 |

Isaac Lab 源码级依赖包含 Newton 及其传递包。安装解析和仿真 backend 是两个边界，复现工程运行时必须显式选 OvPhysX，按需评估最小安装可行性。Kit 同进程组合无支持。 [发行分支 pyproject](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/pyproject.toml) · [Isaac Lab 后端](https://docs.nvidia.com/isaaclab/3.0/concepts/physics-backends)

## 权重及数据契约

| 原始文件 | 已验证的内容 |
|---|---|
| `calm/data/models/calm_llc_reallusion_sword_shield.pth` | Git LFS 内容校验通过，221,659,573 bytes；CPU `torch.load(weights_only=True)` 读取成功。含 `model`、`optimizer`、`epoch`、`frame`、`env_state`、`last_mean_rewards`、`running_mean_std`、`reward_mean_std`、`amp_input_mean_std`、`scaler`。 |
| `calm/data/models/calm_hlc_precision_trained_reallusion_sword_shield.pth` | Git LFS 内容校验通过，19,332,096 bytes；CPU tensor-only 读取成功。含训练权重、optimizer 及运行统计，模型为高层网络。 |
| `calm/data/cfg/**/*.yaml`、`calm/data/motions/**/*.yaml` | 环境与训练配置分别驱动物理、任务、policy 和训练。保留原语义，迁移层加载副本或可复现的覆盖项。Motion 清单按自身目录定位文件；对随仓库分发的可信 NPY 使用 PoseLib 字典读取语义。 |

权重可读属于文件级核验。M4 仍需用相同模型名和 key 严格加载、比较固定输入的输出；M5 验证 optimizer、归一化、scaler 与训练进度恢复。源权重和源数据用作回归输入。

原数字人动作数据有 Reallusion 非商业用途条款。代码迁移与数据/权重再分发分别遵循各自上游条款。 [CALM License](../License.txt) · [Reallusion 数据说明](../calm/data/motions/reallusion_sword_shield/README.txt)
