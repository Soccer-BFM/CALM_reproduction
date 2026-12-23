# M0 · CALM 原版架构与迁移方案

## 已核对的基线

| 对象 | 本地位置 | 版本 |
|---|---|---|
| CALM 复现工程及上游基线 | `CALM_reproduction` | `4f6bdb9d6536d3075b83bcfc8e066c331700faa0` |
| Isaac Lab 指定发行分支的源码快照 | `IsaacLab_release_3p0` | `release/3.0.0` · `0e073af84d22439a71dcbb5078d37e354673c058` |
| 用户已有的 Isaac Lab 3.0 安装 | `IsaacLab_3p0` | `v3.0.0` · `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` |

以下 Isaac Lab 接口以发行分支 commit 为准。已有安装提供 M0 只读检查所用的 Python 和 PyTorch。桌面目录是迁移工程根目录，交付路径相对于该目录。 [CALM 固定源码](https://github.com/NVlabs/CALM/tree/4f6bdb9d6536d3075b83bcfc8e066c331700faa0) · [Isaac Lab 固定源码](https://github.com/isaac-sim/IsaacLab/tree/0e073af84d22439a71dcbb5078d37e354673c058)

## 训练与推理路径

1. [run.py](../calm/run.py) 读取环境和训练 YAML，注册 `RLGPU` vecenv 以及 CALM、AMP、HRL 的 agent、model、network 和 player，调用 RL-Games `Runner`。[parse_task.py](../calm/utils/parse_task.py) 实例化 Python 任务，并用 `VecTaskPythonWrapper` 对接环境。保留注册名、agent 的自定义入口和原始配置语义。
2. [BaseTask](../calm/env/tasks/base_task.py) 驱动场景构建、物理步进和 viewer。[Humanoid](../calm/env/tasks/humanoid.py) 更新 root/body/DOF/contact 张量，执行 PD 位置目标或扭矩控制，并计算观测、奖励、终止。数字人基类的 task reward 恒为 1，任务子类可覆盖。Runner 缺省把动作裁剪至 ±1，观测裁剪上限默认为无穷，可由训练配置显式覆盖。保留裁剪阶段与 PD offset/scale 的原公式。
3. [HumanoidAMP](../calm/env/tasks/humanoid_amp.py) 维护最新帧在前的 AMP 历史，调用 [MotionLib](../calm/utils/motion_lib.py) 采样演示和参考初始状态。Default、Start、Random、Hybrid 四类 reset 共享此数据接口。[HumanoidAMPGetup](../calm/env/tasks/humanoid_amp_getup.py) 另有恢复和倒地初始化。原实现用仿真预热得到运行时倒地 reset 状态，这些状态与分发的演示轨迹是两类输入。
4. [CALMAgent](../calm/learning/calm_agent.py) 继承 AMP agent 和 CommonAgent；底层继承 RL-Games continuous A2C/PPO。它先采集带 `amp_obs`、`enc_amp_obs`、`calm_latents`、`rand_action_mask` 的 rollout，采集时以 `terminate` 清除真正终止的 bootstrap，之后合并对抗奖励并计算 GAE。保留 demo/replay 更新、minibatch、PPO clip、critic、entropy、bounds、AMP 和 conditional discriminator loss、encoder regularization 及原 optimizer 更新顺序。
5. [CALMBuilder](../calm/learning/calm_network_builder.py) 和 [ModelCALMContinuous](../calm/learning/calm_models.py) 暴露网络和分布。encoder 使用 60 帧展平输入和 L2 归一化输出，采样来自参考演示的编码。环境 reset 时重新采样 latent，episode 中随 progress 定时切换，预训练间隔配置为整数区间 `[10, 150)`。Actor 经 style MLP（512、256）后接 tanh 的 64 维 style，再与策略观测拼接。Critic 拼接观测和 latent。conditional discriminator 使用 AMP 历史与 style，另保留无条件 AMP discriminator。Actor/critic、encoder、判别器主干为 `[1024, 1024, 512]` + ReLU。保留策略损失向 encoder 的梯度，以及判别器分支的 detach/no-grad 行为。
6. [HRLAgent](../calm/learning/hrl_agent.py)、[HRLPlayer](../calm/learning/hrl_players.py) 加载低层 CALM，把高层输出用作低层 latent。精度训练和 FSM 有独立配置和入口。FSM 分支的迁移范围是原数字人虚拟任务。G1 和 T2 各有自己的策略观测、动作、归一化、actor/discriminator 和 checkpoint，跨本体接口共享 64 维 latent，语义一致性由 M11 独立验收。

## 输入、输出与资产

| 接口 | 原版定义 |
|---|---|
| 普通 AMP 数字人 | XML 中 15 个有名 body、28 个 actuator。策略观测 223 维，动作 28 维。 |
| CALM LLC 数字人 | XML 中 17 个有名 body、31 个 actuator。策略观测 253 维，动作 31 维。最大坐标观测依次拼接 root 高度、去掉 root 的相对 body 位置、6D body 朝向、线速度和角速度。 |
| LLC 的 AMP 与 encoder | 每步 `13 + 78 + 31 + 3×6 = 140` 维，判别器历史 `10×140 = 1400`，encoder 历史 `60×140 = 8400`。未归一化历史按当前帧到过去帧排列；运行均值、方差在模型侧处理。 |
| LLC 的 actor、critic 和条件判别器 | Actor/critic 的首层各接收 `253+64=317` 维，actor 输出 31 维均值与固定的 log-σ 参数，critic 输出 1 维。条件判别器首层接收 `1400+64=1464`。预训练 YAML 的 task/无条件/条件奖励权重为 0/0/1。 |
| HLC | 预训练 heading-conditioned HLC 的 actor 首层输入 256 维，输出 64 维。数字人基础观测后还有任务观测，加载时按任务 YAML 匹配。 |
| 物理和控制 | 预训练原配置中 `SIM_TIMESTEP=1/60` 秒，Gym substeps=2，controlFrequencyInv=2（30 Hz），episodeLength=300。原超时条件是进度 `>= episodeLength - 1`。迁移应保持原时间窗、动作持有和超时计步。 |

`calm/data/assets/mjcf/amp_humanoid_sword_shield.xml` 将 `sword` 放在 `right_hand` 下，`shield` 放在 `left_lower_arm` 下，两个道具子 body 无自身驱动关节。变体多出的 3 个 DoF 来自右手腕。Gym 通过单个 humanoid actor 加载模型，原策略和 AMP 都读取道具对应的 body 状态。道具仅作为数字人仿真的刚体道具。M6 需验证等价的固定连接、视觉与碰撞几何、质量惯量、接触、碰撞过滤，以及 17 body 观测顺序；独立 RigidObject 表示要在状态适配器中补回两个 body 槽位。环境隔离、模型内部自碰和任务目标/扰动物是三层不同的碰撞关系，按原资产与各任务创建参数分别核对。

### Motion 数据

原有 90 个 `.npy`，含普通 AMP 3 条及 Reallusion 87 条。三份 YAML 分别引用 87、10、2 条现有文件，路径相对于清单。读出的 90 条原始数据骨架名与 XML 深度优先 body 顺序一致。普通 AMP 是 30 FPS，Reallusion 实测约 29.8574–30 FPS。读取原文件保存的 FPS、局部/全局旋转标识、骨架和速度数据。MotionLib 将 `weight` 归一化后用 multinomial 抽样，使用真实 clip 长度与 FPS 定位帧。root 与关键点位置线性插值，root 与相对旋转使用 SLERP，root/关节速度取左侧帧。DoF 按 legacy body IDs/offsets 拆为 3D exp-map 和单轴分量。M3 应对齐末帧、短 clip、历史窗和同 clip 邻近采样，再验证 playback 和 reset 的正运动学。

## 任务与实施顺序

保留现有 `DirectRLEnv` 和 `DirectRLEnvCfg` 实现。CALM 数字人及后续 G1/T2 从它们继承，通过场景配置、任务 hooks 和 RL-Games 适配层接入。基类继续负责 `step`、`reset`、自动 reset、仿真和场景生命周期。

| 阶段 | 主要工作和验收 |
|---|---|
| M1 | 以发行分支和 Python 3.12 锁定独立依赖，验证 GPU、OvPhysX、刚体、关节体、多环境及接触。显式启用 OvPhysX，并用 headless、Rerun 或 Viser。 |
| M2 | 在 DirectRLEnv 任务子类适配原数字人，先断言资产、关节轴、PD、排序、坐标和接触。覆盖单环境与多环境，使用原版 policy observation 和 reset 数值样本做回归。 |
| M3 | 复用现有 PoseLib 和 MotionLib 行为，按原骨架和时序实现读取、采样、回放、参考 reset。覆盖静态样本、边界帧和固定采样种子。 |
| M4–M5 | 复用原模型、PPO/AMP/CALM loss 和 minibatch 路径，补 RL-Games 版本接口、专用 vecenv 契约及日志。固定输入严格加载原 LLC/HLC 权重并对照编码、策略、判别器输出；再完成一次完整 rollout/update、保存与恢复对照。 |
| M6 | 在数字人场景验证原道具附件的刚体状态、固定连接、接触与多环境隔离。验证 checkpoint 对应的 17-body 观测可从 OvPhysX 读取。 |
| M7 | 启用 AMP/Getup、Perturb、HeadingConditioned、Reach、Heading、Location、Strike、两个原生 FSM 与 ViewMotion。源码还注册 `HumanoidBlock`，列入原任务清点及后端依赖映射。逐任务核对 reset、reward、终止、有限步 rollout 和评估入口。 |
| M8 | 在 Isaac Lab 3.0 + OvPhysX 完成数字人验收。用原版源码、权重及轨迹做固定输入对照，实测物理状态、接触、训练曲线、latent 控制和扰动。MuJoCo 用于部署回放。 |
| M9–M15 | 在 M8 后接入现有 G1 29 DoF 与 T2 31 DoF 资产和轨迹，各自验收名字、顺序、坐标和统计量。依次完成 latent 对齐、两套策略训练、域随机化、独立 ONNX 导出、限位和部署接口仿真测试。实机联调由项目安排。 |

接口细节见 [API 对照](isaacgym_to_isaaclab_mapping.md)，复用清单见 [依赖映射](dependency_mapping.md)，证据及阻力见 [风险与验收](migration_risks.md)。
