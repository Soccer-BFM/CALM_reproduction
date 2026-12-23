# CALM 原版轨迹与参考状态

[MotionLibrary](../src/calm_isaaclab/motion/loader.py) 使用原版 Poselib 读取按[安装与数据](../README.md#安装与数据)恢复的原版可信 NPY，保持 YAML 顺序、原始权重、每条轨迹的帧率和帧数。加载时核对 body 名称、父节点和局部偏移。按原版公式归一化采样权重，支持 YAML 的 `equal_motion_weights` 覆盖和单个 NPY。原始 NPY 与 YAML 文件未修改。

根坐标为 Z-up，四元数为 xyzw。位置随帧线性插值，姿态沿用 CALM 的 SLERP。球关节使用指数映射，单轴关节取 Y 分量。速度取左帧，末帧复用最后一次有限差分的关节速度。AMP demo 窗口把负时间钳制到首帧，参考姿态 reset 的历史保留 CALM 原版的帧间外推。短轨迹窗口、姿态和速度都按锁定环境中的 FP32 张量缓存。

`HumanoidAmpEnv` 保留 `Default`、`Start`、`Random` 和 `Hybrid` 四种参考初始化选择。默认姿态从 USD 构建，参考姿态通过 Isaac Lab 的 indexed state 写入。`DirectRLEnv` 自己处理终止和超时，任务钩子在重置之前保存当前 transition 的 AMP 历史。原版 31 DoF 任务每帧 AMP 为 140 维，10 帧 AMP 输入为 1400 维，60 帧 Encoder 输入为 8400 维。网络训练和已学习的归一化统计在 M4 接入。[AMP 环境](../src/calm_isaaclab/environments/digital_human/humanoid_amp.py)

## 原版轨迹回放

```bash
uv run --no-sync python scripts/play.py \
  --motion calm/data/motions/amp_humanoid_walk.npy --visualizer viser --steps 900

uv run --no-sync python scripts/play.py \
  --humanoid calm/data/cfg/humanoid_calm_sword_shield_getup.yaml \
  --motion calm/data/motions/reallusion_sword_shield/dataset_reallusion_sword_shield.yaml \
  --motion-id 0 --visualizer rerun --steps 900
```

轨迹模式按 30 Hz 写入参考状态并用 OvPhysX 更新运动学。单条轨迹到末尾后循环，清单模式中各环境继续播放下一组轨迹。省略 `--visualizer` 使用仿真配置里的 viewer。

## 验证

- 87、10 和 2 条轨迹的原版清单通过权重、骨架和采样检查。1024 训练档位的 AMP 边界支持 31 DoF，并在本机 GPU 上验证了 4 个并行环境的参考姿态重置、末帧和新回合 AMP 历史。
- 对一条原版动作在 512 个时间点与原 `MotionLib` 比较，覆盖负历史与末帧之后的时间。根位置、线/角速度、关节速度和 key body 位置一致，根旋转分量最大差 `1.2e-7`，关节角最大差 `9.6e-7 rad`。对照仅为原代码提供 Isaac Gym 的数学接口，轨迹处理仍由原实现执行。
- 首帧连杆位置与原始轨迹直接比较的最大差约 0.70 mm。定位到原版 SLERP 的小角度中点分支。用原始首帧旋转直接写入的诊断中最大位置差小于 1 µm。实现保留中点语义。
- Viser 完成原版 walk 文件 45 步回放。数字人、动作数据和 OvPhysX 测试共 12 项通过。

```bash
uv run --no-sync python -m pytest -q tests/digital_human tests/ovphysx
```

## 正式训练的专家窗口对照

正式 LLC 按 `dataset_reallusion_sword_shield.yaml` 的权重从 87 条动作采样。正式 AMP 使用 `RL_Avatar_Atk_2xCombo01_Motion.npy`，该轨迹也在 LLC 清单中。本机与 4090 的训练清单和 87 个 NPY 文件共 88 项 SHA-256 一致。[训练时的数据选择](../scripts/train.py#L61)

在 CPU 上执行原版 `MotionLib` 和专家窗口采样函数。两边的清单权重、帧率、帧数、时长和 16,384 次同种子加权抽样逐项相同。每条轨迹比较 35 个时刻，共 3,045 个状态，覆盖片头之前与片尾之后。根位置、根线速度和角速度、关节速度与 key body 位置逐元素一致。对齐四元数符号后，根姿态分量最大差 `1.07e-6`，关节角最大差 `2.98e-6 rad`。

逐条比较 10 帧 AMP 窗口、同轨迹配对的 60 帧 Encoder 历史和 Encoder 时序正则的两个窗口。每条轨迹在各流程中采样 4 次。窗口时间和随机数消耗逐项相同，CPU 特征分量最大差 `1.86e-4`。另用最短和最长片段验证单动作采样。87 条中有 8 条短于 60 帧所跨的 1.967 秒，Encoder 窗口按原逻辑以首帧填充。

在 CUDA 上执行 348 组固定时间的 AMP 与 Encoder 窗口，与原版 CPU 公式比较，最大特征分量差为 `7.49e-4` 和 `9.58e-4`，RMS 分别为 `4.77e-6` 和 `8.38e-6`。最大差对应相同帧索引和插值比例，CPU 与 CUDA 的四元数内积舍入落在原版 SLERP 分支阈值两侧。用发布权重和复现第 1,000 轮权重分别评分，条件判别器对两种输入的二分类标签各有 348/348 一致，logit 最大差分别为 `3.12e-4` 和 `1.88e-4`。

原版对照执行原始 Python 函数，并用 SciPy 提供四元数旋转原语。脚本、逐项结果和两端哈希清单位于本机 `runs/amp-physics-guard/expert-window-parity/`。
