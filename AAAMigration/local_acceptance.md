# CALM 本地验收

## PD drive 修复与技能验证

最早的 USD 数字人漏写了 PD drive。旧场景可读回配置增益和提交的目标，但不同动作下的实际关节轨迹重合。历史本地 LLC/HLC 冒烟权重保留用于检查加载格式。修复后，两套资产的相反目标均产生方向一致的实际关节响应，全部 18 项测试通过。4090 上旧正式训练已在第 4 轮后停止，修复版从头预检。

在修复版使用原版 LLC，以跑步及走路参考姿态各运行匹配与交叉 latent 两组。四组都完成 24 步，首步动作 RMS 差分别为 0.271 和 0.267。匹配 latent 的根位置 RMSE 分别为 0.157 m 和 0.140 m，交叉 latent 为 0.209 m 和 0.332 m。跑步的根相对身体误差更偏向交叉 latent，当前两条短片段仅覆盖可控性和参考重建的初步验证。

OvPhysX 与 MuJoCo 都完成 24 步技能切换和插值回放，无回合终止。逐帧核对了第 8 步瞬时切换、12 步插值的全部取值以及 latent 的单位范数。[回放与评估命令](../playback/README.md)

## 速度和数据量

RTX 5070 Ti Laptop 上，原版 17 刚体、31 DoF 数字人以 1024 个环境执行 32 步，OvPhysX 加环境逻辑耗时中位数为 **0.624 秒**。热身后测量 10 轮，范围 0.595–0.659 秒。按该基准重复 500 轮约 **5 分 12 秒**。此计时使用固定控制输入。包含策略推理、AMP/Encoder 样本准备、PPO 与判别器更新的实测速度见训练日志。

```bash
uv run --no-sync python scripts/benchmark.py --num-envs 1024
```

原版 LLC 动作清单含 87 条轨迹、11,488 帧，原始 NPY 共 15.31 MiB。HLC 风格控制的清单含 10 条轨迹、1,176 帧，原始 NPY 共 1.57 MiB。固定容量 buffer 的显存由容量、单样本维度和 dtype 决定，数据集大小主要影响载入 GPU 的轨迹张量。

## 本机训练入口

修复 PD drive 和动作范围后的本机训练使用 `128` 个环境和 `4096` PPO minibatch，已完成第 50 轮并在首次保存后退出。最后 10 轮耗时中位数为 2.40 秒，204,800 条采样中有 2 条非有限 transition，已写入的 35 组 TensorBoard 标量均为有限值。完整权重位于 `runs/llc_local_128_epoch50_20261223/nn/Humanoid_00000050.pth`，部署使用 `playback/local-corrected-00000050.yaml`。

以下命令与数据为早期训练记录。

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True uv run --no-sync python -u scripts/train.py \
  --num-envs 128 --max-iterations 500 --minibatch-size 4096 --name llc_smoke_128
```

1024 和 512 环境使用 PPO minibatch 16384，256 使用 8192，128 使用 4096。三档较大配置在 CALM 更新阶段出现 CUDA OOM，128 环境是本轮实际运行配置。每轮 4096 个 transition，PPO 和 AMP minibatch 均为 4096。原版 demo/replay 容量各为 200,000，存于 CPU。采样顺序、替换和 FP32 格式沿用原版，更新时传入 GPU。

日志记录 rollout、优化及余下处理、全迭代耗时、ETA 和 PyTorch 保留的峰值显存。使用第 2 轮起最近 10 轮的迭代耗时中位数估算 ETA。日志位于 `runs/llc_smoke_128.log`，标量位于 `runs/llc_smoke_128/summaries/`，checkpoint 位于 `runs/llc_smoke_128/nn/`。训练记录的总时间包含 replay 写入，周期性 checkpoint 保存另计。第 14 轮时，最近 10 轮的采样、更新及其余处理、总时间中位数分别为 1.232、3.189、4.432 秒。该时点剩余约 36 分钟。

OvPhysX 的随机倒地测试会产生非有限状态。回退到原来的 120 Hz 后，任务只从有限的倒地状态中采样。训练内发生数值失效时，通过原生自动重置结束对应回合，用末个有限观测和 AMP 帧替代不可用的末帧，TensorBoard 记录 `diagnostics/nonfinite_physics_transitions`。验收时检查异常频率、持续性和恢复后的下一状态。前 14 轮记录到 132 次数值终止，占 57,344 个 transition 的 0.23%。当时已写入的标量均为有限值，本地按用户更新的要求在首次保存后停止，留存第 50 轮 checkpoint。TensorBoard 已核对前 50 轮的关键标量均为有限值。

## LLC/HLC 调度

| 环节 | 原版调用规律 |
| --- | --- |
| LLC 单独训练或回放 | LLC 每 1/30 秒读取数字人观测和 64 维 `z`，输出 31 维关节动作。训练沿用原版 latent 采样和 10–149 控制步的更新周期。回放可以从原版轨迹编码 `z`，并验证选择、切换和插值。 |
| HLC 训练 | 加载已评估的 LLC checkpoint 和归一化参数，冻结 LLC。HLC 读取数字人观测与任务条件，每 5 个 LLC 控制步输出一次 64 维 latent，频率为 6 Hz。PPO 更新 HLC。 |
| 联合推理 | 每个 HLC 动作裁剪、归一化后，在 5 个 LLC 控制步内保持该 `z`。LLC 每步读取最新数字人观测，以 Actor 均值输出动作，裁剪并映射成 PD 目标。OvPhysX 每个 LLC 步推进 4 个物理步，物理频率为 120 Hz。 |
| HLC rollout | 按原版聚合 5 个 LLC 子步的奖励，并保留其间的 `done` 与真正终止标记。验收自动重置前的末帧和下一回合首帧，覆盖跨超时的价值 bootstrap。 |

[低层 agent](../calm/learning/calm_agent.py) · [高层 agent](../calm/learning/hrl_agent.py) · [高层播放器](../calm/learning/hrl_players.py) · [高层任务训练](calm_training.md)

## 本地 TODO

- [x] 验证 Isaac Lab 3.0 + OvPhysX 的 CUDA、多环境、接触和原生 `DirectRLEnv` 自动重置。
- [x] 验证原版数字人骨架、28/31 DoF、223/253 维观测、PD、接触和批量重置。Rerun 和 Viser 单环境各运行 30 步。
- [x] 接上原版 motion loader、采样权重与插值。验证参考姿态、AMP 历史和已有轨迹回放。
- [x] 严格加载原版 LLC/HLC checkpoint。各 16 组固定输入在 CPU 对照原版网络，Encoder、Actor、Critic、Discriminator、Conditional Discriminator 及观测归一化逐元素一致。[原版权重测试](../tests/algorithms/test_legacy_checkpoints.py)
- [x] 在固定张量上执行原版 CALM 任务的 Python 公式，验证两套数字人的策略观测、AMP 特征、PD 目标、基础奖励及接触终止和超时。观测与 AMP 的绝对误差阈值为 `3e-6`，PD 目标为 `1e-6 rad`，奖励和终止标记逐元素核对。参考侧用 SciPy 执行四元数旋转。[原版任务公式测试](../tests/digital_human/test_legacy_observations.py)
- [x] 接通完整 LLC 训练。1024 → 512 → 256 出现 OOM，128 环境已完成完整迭代。记录原版 demo/replay 容量、各档 minibatch 和训练日志。
- [x] 记录完整 LLC 训练迭代的 rollout、更新和总耗时。ETA 使用训练日志的滚动中位数。
- [x] 本机修复版训练在第 50 轮首次保存后退出。保留训练日志、TensorBoard 数据及第 50 轮部署权重，并在 OvPhysX 与 MuJoCo 各通过 90 步有限值回放。
- [x] 用冻结的 LLC checkpoint 冒烟验证 `HumanoidHeadingConditioned` 和 `HumanoidHeading`。检查同一单位 `z` 持续 5 步、超时末帧保留、奖励聚合及 checkpoint 恢复。正式 HLC 的评估与训练接在正式 LLC 验收之后。
- [x] `scripts/play.py` 加载本地第 50 轮 LLC，并运行原版 LLC/HLC 组合。支持 Rerun、Viser 和 headless，策略回放已运行 30 步 headless。
- [x] `scripts/sim2sim.py` 在 MuJoCo 加载同一 checkpoint 并运行 30 步 headless。两种模拟器的第一步观测、动作和 PD 目标已对照。复现命令与误差记录见 [回放目录](../playback/README.md)。
- [x] 验证原版 AMP baseline 的训练、保存与回放入口。128 个环境完成 2 轮，分别记录 4 和 8 次非有限物理终止。然后用该 checkpoint 在 4 个环境回放 60 步，保存的动作和判别器奖励均为有限值。
- [x] 按远端清单打包同步，使用 `7897` 反向代理配置 4090 环境并接回 TensorBoard `6006`。

[OOM 回退配置与远端清单](training_4090_todos.md)

## AMP 基线

```bash
uv run --no-sync python -u scripts/train.py --level amp \
  --num-envs 128 --minibatch-size 4096 --max-iterations 2 --name amp_local_check
uv run --no-sync python -u scripts/play.py --amp-checkpoint runs/amp_local_check/nn/Humanoid.pth \
  --visualizer headless --num-envs 4 --steps 60 --trace runs/amp_local_check/amp-headless.npz
```

基线沿用上游 AMP 的单轨迹配置、无 latent 的 actor 和标准 AMP 判别器。本机 AMP 与 CALM 均以种子 42、128 环境和 32 步 rollout 训练 50 轮，各采集 204,800 条 transition，各记录 2 条非有限物理 transition。两次训练的已写入 TensorBoard 标量均为有限值。AMP 使用原版单轨迹 `RL_Avatar_Atk_2xCombo01_Motion.npy`，CALM 使用包含该轨迹的原版 87 条清单。

使用该轨迹的四个相同参考起点，在同一 OvPhysX 场景中比较两种策略。每个起点最多执行 36 步，位置误差按共同存活的步数计算，存活步数独立计数。

| 起始时刻 | 共同评分步数 | CALM / AMP 存活步数 | 根位置 RMSE，CALM / AMP | 根相对刚体 RMSE，CALM / AMP |
| --- | ---: | ---: | ---: | ---: |
| 0.0 s | 36 | 36 / 36 | 0.341 / 0.392 m | 0.358 / 0.355 m |
| 0.5 s | 32 | 32 / 32 | 0.530 / 0.497 m | 0.496 / 0.487 m |
| 1.0 s | 9 | 9 / 9 | 0.089 / 0.116 m | 0.280 / 0.252 m |
| 1.5 s | 5 | 25 / 5 | 0.102 / 0.130 m | 0.222 / 0.223 m |

这是相同采样预算下、按各自原版数据配置训练的早期对照。两种策略的收敛对照仍待验收。

```bash
uv run --no-sync python scripts/evaluate_amp_baseline.py \
  --llc-checkpoint runs/llc_local_128_epoch50_20261223/nn/Humanoid_00000050.pth \
  --amp-checkpoint runs/amp-baseline-128/epoch50/nn/Humanoid.pth \
  --output runs/amp-baseline-128/epoch50-comparison.json
```
