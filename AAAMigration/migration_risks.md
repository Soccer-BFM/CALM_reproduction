# M0 · 迁移风险与验证记录

以 2026-12-22 的本机状态和 [架构分析所列 commit](architecture_analysis.md#已核对的基线) 为依据。

| 风险 | 处理和通过条件 |
|---|---|
| Isaac Lab 发行分支和已安装 tag 不同 | M1 选定发行分支的独立依赖环境，记录运行包与源码 commit。用现有 tag 环境读取权重属于 M0 核验，不能代表发行运行时通过。 |
| 5070 Ti 笔记本显存与 4096 环境配置 | 本机 NVIDIA 驱动 580.196.07，GPU 12,227 MiB。先核验 CUDA/Warp/OvPhysX 真实设备和正接触，再按 1 → 少量 → 训练 batch 逐级测显存。原 CALM horizon=32、minibatch=16384、AMP minibatch=4096；小规模 smoke 单独覆盖并保持训练配置原值。Torch CUDA 完成、物理 GPU 步进和接触容量分别验收。 |
| USD 资产导入以及 3 轴关节等价 | 原数字人资产为 MJCF。发行代码中的 `MjcfConverter` 调用 Isaac Sim 的离线导入扩展；可按既有资产离线转换并让独立 OvPhysX 进程加载 USD。若该导入改变关节轴/刚体拓扑，回到原资产做保真 USD 表达。M2 比较父子树、名字和排序、3 轴关节姿态和 PD 响应、质量/惯量、刚体状态、rollout 稳定性。运行时全部使用 OvPhysX。 |
| 道具和碰撞语义 | 原道具是数字人拓扑中的刚性子 body，独立 RigidObject + fixed joint 可能影响 body 枚举、接触和 mass distribution。验证固定关联、接触和隔离，再根据等价检验选用子 link 或独立刚体的后端表示。兼容 253/140 维观测，全程限于虚拟数字人。 |
| 控制 dt 与 solver 子步 | 原 1/60 秒步有 2 个内部子步，两个外层步为一个动作。M1/M2 在 30 Hz tick 同时比较每次物理更新的实际时间跨度、接触采样、稳定性及 solver 收敛。M6 观察缓冲峰值，按需调整 OvPhysxCfg 的 contact/patch/broadphase 容量。 |
| Gym 旧张量与 Lab ProxyArray 缓存 | 视图可能复用 storage。测试状态读取后推进/重置/子集写入，确保 rollout 与终止快照仍有效。单独验证 xyzw、link/CoM、环境原点、关节顺序和 device。 |
| 自动 reset 更改 PPO targets | 旧接口先交付末帧再按 done indices reset。Lab 给策略的是 reset 后帧。通过 `compute_final_obs` 和 CALM 适配器保留原基类的步进、重置及生命周期。做多环境混合的存活/超时/终止测试，检查 AMP 最新帧、demo 历史、恢复计数、latent 更新、next value、done GAE mask 和每环境物理 reset 次数。 |
| RL-Games 兼容 | 旧 1.1.4 与 Lab fork 的 ctor、注册、观察空间、rollout 缓冲、normalizer、AMP 混合精度及 checkpoint 协议逐项比较。M4 固定输入和模型 key 回归；M5 比较断点保存恢复、mini-epoch optimizer 更新和 TensorBoard 输出。注意原 encoder 梯度与判别器 detach 的边界。 |
| 边界帧和轨迹精度 | 部分 clip 短于 60 步 encoder window。保持原 `sample_time`、`_calc_frame_blend`、前向运动学、速度左采样与历史填充语义。对同一原始 clip 的首尾、亚帧、负历史时刻和短 clip 做回归。 |
| 原版数值对照基线 | 用固定张量、原版 CALM 源码和发布权重核对算法，再用原版轨迹与 MJCF 校验 OvPhysX 状态。接触和动态稳定性通过 OvPhysX 实测。长期训练的收敛仍需通过正式 checkpoint 验证。 |
| G1/T2 数据与部署 | 本里程碑仅记录任务边界；具体 29/31 DoF 资产、现有 motion 来源、标注和兼容性在 M9/M10 核对。导出时按本体分别验证观测、关节排序、normalizer、动作限制和 ONNX 数值；原数字人虚拟道具保持在其任务包内。 |
| 原数据条款 | Reallusion 数据说明写明非商业用途。保留上游说明和权重来源，归档静态验证时避免重复打包。 |

## M0 验收记录

| 验证 | 结果 |
|---|---|
| `git log -1`、`git status --short --branch` | CALM 和两个 Isaac Lab 基线引用已证实。两个 Isaac Lab 快照均为只读参考。 |
| `git lfs fsck`、原模型的 `torch.load(map_location="cpu", weights_only=True)` | 两份 checkpoint 完整，成功读取 tensor-only 文件并核对关键张量形状。原模型严格 load 和固定输入数值对照待 M4。 |
| AST 源码扫描和 API 清单 | 扫描 73 个 Python 文件，71 个 Gym 调用表达式、225 个调用位置，并核对 Gym math、动态属性和间接训练依赖。Python 3.12 报出原 `utils/config.py` 的一个无效转义 SyntaxWarning，解析通过。 |
| YAML 引用、XML 与 motion payload | 3 份 motion YAML 的 87、10、2 条引用均存在。90 条 NPY 的骨架名、旋转、root translation、线/角速度 shape 和 finite 校验通过。 |
| 运行时 | M0 检查设备枚举、已装版本和源码对应关系。M1 运行 GPU 仿真 smoke test，M2–M8 运行行为回归。 |

变更限于四份 M0 文档。保留现有 DirectRLEnv 的约束已写入架构分析和 API 对照，原版模型、训练、仿真、资产及数据保留在基线中。下一阶段的先决验收是发行分支上显式启用 OvPhysX 的多环境 GPU headless smoke。
