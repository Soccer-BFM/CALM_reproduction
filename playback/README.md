# CALM 本地回放

从 `CALM_reproduction` 运行。两个入口共享此目录的 YAML、已有 CALM 资产和动作目录。每份 YAML 的路径以其所在目录为准。历史配置需准备对应轮次的权重。发布版附带的预设和获取动作数据的方法见[项目首页](../README.md)。

| 配置 | 低层权重 | 高层权重 |
| --- | --- | --- |
| `pretrained.yaml` | 原版 LLC | 原版精度训练 HLC |
| `local-00000050.yaml` | 本机第 50 轮 LLC，位于 `checkpoints/llc_00000050.pth` | 原版 HLC，用于可选联调 |
| `local-corrected-00000050.yaml` | 修复 PD drive 和动作范围后的本机第 50 轮 LLC | — |
| `4090-00000050.yaml` | 4090 正式训练第 50 轮 LLC，位于 `checkpoints/llc_4090_00000050.pth` | — |
| `4090-00000150.yaml` | 4090 正式训练第 150 轮 LLC，位于 `checkpoints/llc_4090_00000150.pth` | — |
| `4090-00000500.yaml` | 4090 正式训练第 500 轮 LLC，位于 `checkpoints/llc_4090_00000500.pth` | — |
| `4090-amp-guard-00000050.yaml` | 修复 AMP 异常转移后的第 50 轮 LLC，位于 `checkpoints/llc_guard_4090_00000050.pth` | — |
| `4090-amp-guard-00000150.yaml` | 修复 AMP 异常转移后的第 150 轮 LLC，位于 `checkpoints/llc_guard_4090_00000150.pth` | — |
| `4090-amp-guard-00001500.yaml` | 4090 正式训练第 1,500 轮 LLC，位于 `checkpoints/llc_guard_4090_00001500.pth` | — |
| `4090-amp-guard-00001600.yaml` | 4090 正式训练第 1,600 轮 LLC，位于 `checkpoints/llc_guard_4090_00001600.pth` | — |
| `4090-amp-guard-00001700.yaml` | 4090 正式训练第 1,700 轮 LLC，位于 `checkpoints/llc_guard_4090_00001700.pth` | — |
| `4090-amp-guard-00001800.yaml` | 4090 正式训练第 1,800 轮 LLC，位于 `checkpoints/llc_guard_4090_00001800.pth` | — |
| `4090-amp-guard-00002000.yaml` | 4090 正式训练第 2,000 轮 LLC，位于 `checkpoints/llc_guard_4090_00002000.pth` | — |
| `4090-amp-guard-00002050.yaml` | 4090 正式训练第 2,050 轮 LLC，位于 `checkpoints/llc_guard_4090_00002050.pth` | — |
| `4090-amp-guard-00003250-full.yaml` | 4090 正式训练第 3,250 轮 LLC，使用 87 条动作清单 | — |
| `4090-llc1400-hlc50.yaml` | 第 1,400 轮 LLC，位于 `checkpoints/llc_guard_4090_00001400.pth` | 冻结该 LLC 训练至第 50 轮的 HLC，位于 `checkpoints/hlc_llc1400_4090_00000050.pth` |
| `4090-llc1400-hlc100.yaml` | 第 1,400 轮 LLC | 冻结该 LLC 训练至第 100 轮的 HLC，位于 `checkpoints/hlc_llc1400_4090_00000100.pth` |
| `4090-llc1400-hlc150.yaml` | 第 1,400 轮 LLC | 冻结该 LLC 训练至第 150 轮的 HLC，位于 `checkpoints/hlc_llc1400_4090_00000150.pth` |
| `4090-published-llc-hlc100.yaml` | 原版发布 LLC | 冻结发布 LLC 训练至第 100 轮的参考 HLC，位于 `checkpoints/hlc_published_reference_00000100.pth` |
| `4090-published-llc-hlc400.yaml` | 原版发布 LLC | 冻结发布 LLC 训练至第 400 轮的参考 HLC，位于 `checkpoints/hlc_published_reference_00000400.pth` |
| `4090-published-llc-hlc500.yaml` | 原版发布 LLC | 冻结发布 LLC 训练至第 500 轮的参考 HLC，位于 `checkpoints/hlc_published_reference_00000500.pth` |
| `heading-local-00000003.yaml` | 本机第 50 轮 LLC | 本机原版 `HumanoidHeading` 第 3 轮冒烟 HLC |
| `reach-local-00000002.yaml` | 本机第 50 轮 LLC | 本机原版 `HumanoidReach` 第 2 轮冒烟 HLC |
| `location-local-00000002.yaml` | 本机第 50 轮 LLC | 本机原版 `HumanoidLocation` 第 2 轮冒烟 HLC |
| `block-local-00000002.yaml` | 原版 LLC | 本机 `HumanoidBlock` 第 2 轮冒烟 HLC |
| `strike-local-00000002.yaml` | 原版 LLC | 本机 `HumanoidStrike` 第 2 轮冒烟 HLC |

## Isaac Lab 3.0 + OvPhysX

```bash
uv run --no-sync python scripts/play.py --profile playback/local-00000050.yaml --visualizer viser
uv run --no-sync python scripts/play.py --profile playback/pretrained.yaml --hierarchical --visualizer rerun
```

设置 `--visualizer headless` 可脱离界面执行。已有轨迹回放通过 `--motion` 启动。

### Viser 交互回放

```bash
uv run --no-sync python scripts/play.py --interactive
```

打开 [本地 Viser](http://127.0.0.1:8080/)。默认运行复现第 2,500 轮 LLC，初始技能为 `WalkForward01`。在 **Controls** 中可从 87 条原版动作选择技能，`Transition steps` 为 0 时立即切换，大于 0 时按该控制步数插值。**Follow character** 可开关跟随相机。

**Controls** 中的 **Actual speed** 显示角色根节点的水平速度，单位为 m/s。直接控制 LLC 时还显示 **Command speed (motion reference)**，取所选参考动作的根节点平面路径长度除以片段时长。LLC 通过动作 latent 接收技能。

在 **Playback** 中选择 **Task** 和 **Checkpoint preset** 后点 **Load task**，现有页面会在场景重建后自动重连。界面会显示实际加载的 LLC 和 HLC 权重。**Pause Simulation** 可暂停或继续，**Reset Episode** 可从当前模式的初态重新开始。

- 在 **Policy weights** 中独立选择 **HLC weights** 和 **LLC weights**，点 **Apply weights** 在当前场景生效。相机、角色姿势和高层指令保留。暂停时也可切换，恢复后在首个控制步计算新 latent。
- 在 `HumanoidHeadingConditioned` 里可用 `hlc_published_reference_00001200.pth` 分别调度 NVlabs LLC `calm_llc_reallusion_sword_shield.pth` 或复现 LLC `llc_guard_4090_00003250.pth`。界面列出 HLC 训练时配套的 LLC，跨配对显示 **Cross-pair preview**。
- **HLC weights** 选 `Direct LLC (no HLC)` 后，在 **Direct skill** 中直接选择轨迹技能与插值步数。切换 LLC 时，新 Encoder 会重新编码当前选中的技能。两个 FSM 延续各自的发布版预设。
- 展开 **Latent** 查看实际发送给 LLC 的向量范数、最近变化角度和最近的三维 PCA 轨迹。PCA 用场景加载时的 LLC 对参考动作编码一次，权重切换沿用这些轴并清空轨迹。HLC 模式显示动作裁剪后、L2 归一化前的范数。投影坐标保留距离信息。

- `HumanoidHeadingConditioned` 默认使用第 1,200 轮参考 HLC 和发布版 LLC，可实时修改移动方向及跑步、走路 01、走路 02 风格。
- `HumanoidHeading` 可独立修改移动方向、身体朝向和目标速度。位置及触达任务可逐轴修改目标点，视口会标出目标。
- `HumanoidStrike`、`HumanoidBlock` 与两个 FSM 加载各自的 OvPhysX 场景。Heading、Location、Reach、Strike 和 Block 的本地预设使用冒烟权重。

方向以场景的 +X 为 0°、+Y 为 90°。高层指令在下一次 HLC 更新时生效，低层每控制步执行。连接断开时暂停推进，重新连接即可继续。CLI 与界面沿用上游的 `calm`、`hrl`、`hrl_fsm` 注册名。用同一配置运行 headless 对照的命令如下。

```bash
uv run --no-sync python scripts/play.py --task HumanoidHeadingConditioned \
  --profile playback/4090-published-llc-hlc1200.yaml --visualizer headless --steps 90
```

### 高低层调度

`--hierarchical` 从配置加载 HLC 和 LLC。对原版风格控制配置，HLC 在每个环境的首步读取目标方向与风格编号，输出并归一化 64 维 latent。LLC 以 30 Hz 读取当前 253 维本体观测和最近一次 latent，每步输出 31 个关节控制量。HLC 每 5 个 LLC 步更新一次，频率为 6 Hz。各环境独立计时，回合结束后的首步立即重新计算 latent。固定方向与风格由回放 YAML 的 `heading_deg` 和 `style` 提供。

两个策略回放入口的 `--trace` 都记录 `done`，表示执行该行 LLC 动作后回合是否结束。高低层联合回放另有 `hlc_updated`，表示 HLC 是否在该步为 LLC 重新计算 latent。两个字段的形状均为 `[控制步, 环境]`。

原版权重在 4 个 OvPhysX 环境、1 个 MuJoCo PyTorch 环境和 1 个 MuJoCo ONNX 环境中各执行 360 个 LLC 步。分别记录 292、76、74 次 HLC 更新，包含 4、5、3 次打断五步周期的重置。逐环境核对了每次 HLC 更新时间，两个更新之间的 latent 逐元素相同。纯 LLC 模式在两个后端各执行 90 步。日志和 trace 位于本机 `runs/amp-physics-guard/hierarchical-replay-schedule/`。

### 数字人扰动测试

`--perturb` 使用原版 CALM 的方块资产和投放时序运行已有低层权重。各环境按自身回合进度投放，回合结束时将方块和角色一并重置。加入 `--perturb-no-launch` 可在相同场景和随机种子下运行无投放对照，`--seed` 默认是 42。

每个控制步记录所有物理子步中的最大方块接触法向力，以及自动重置前的骨盆高度和胸部朝上分量。回放统计受到方块接触的回合、接触后倒地的回合和倒地后重新站稳的回合。Trace 另记录控制步后的 `projectile_pose`、该步的 `perturb_launch` 和重置信号。方块姿态使用各环境的局部坐标与 xyzw 四元数。[扰动回放验收](../AAAMigration/digital_human.md#扰动回放)

`--perturb-report` 将运行配置、投放、接触和恢复写成 JSON。数值终止分为非有限物理状态 `nonfinite` 和仍为有限值但触发 AMP 特征上限的 `amp_outliers`。两类终止各有 `_after_contact` 计数，统计终止前已记录到方块接触的回合。比较有投放与无投放的结果时，两次运行使用相同的环境数、步数和种子。

```bash
uv run --no-sync python scripts/play.py --profile playback/pretrained.yaml \
  --perturb --visualizer headless --num-envs 4 --steps 320 --seed 42 \
  --trace runs/perturb-pretrained.npz --perturb-report runs/perturb-pretrained.json
```

用 `--perturb-substeps 32` 选择每个 30 Hz 控制周期执行 32 个物理子步，即 960 Hz。原版 LLC 的稳定性对照用 `--num-envs 16 --steps 900`，分别设置 `--seed 42`、`--seed 43` 和 `--seed 77`。[试验结果](../AAAMigration/digital_human.md#扰动回放)

### 低层技能切换与插值

在低层回放 YAML 中加上以下设置。示例从第 8 个控制步开始，在 12 步内在已有轨迹的单位 latent 之间做归一化线性插值。将 `interpolation_steps` 设为 0 时立即切换。步号从 0 开始，每个环境重置时重新计时。两个回放入口共用同一配置。

```yaml
latent_transition:
  motion_id: 0
  motion_time: 0.0
  step: 8
  interpolation_steps: 12
```

用四环境 OvPhysX 评估两条已有动作。每条动作使用相同参考姿态起步，分别给定本动作和另一动作的 latent。报告首步动作差异、终止前步数和有效共同帧上的参考轨迹误差。

```bash
uv run --no-sync python scripts/evaluate.py --profile playback/pretrained.yaml \
  --motion-ids 0 1 --steps 24 --output runs/llc-eval-pretrained.json
```

用 `--motion` 指定原版训练动作清单，并用 `--all-motions` 在同一 OvPhysX 场景批量评估每条轨迹。[完整清单评估命令与结果](../AAAMigration/v1_evaluation.md#完整动作清单)

### 原版任务求解 FSM

`--fsm location` 和 `--fsm strike` 读取原版场景 YAML、十条动作清单、LLC 与精度训练 HLC。HLC 在接近目标时根据方向和移动风格输出 latent。到达切换条件后，FSM 使用已有轨迹编码的 latent。每次选择保持五个低层控制步，重置后的环境在下一步重新选择。可用 `--humanoid` 指定含 `movementType` 及 `idleType` 或 `attackType` 的配置。

```bash
uv run --no-sync python scripts/play.py --fsm location --num-envs 16 --steps 300 \
  --visualizer headless --trace runs/fsm-location-16.npz
uv run --no-sync python scripts/play.py --fsm strike --num-envs 16 --steps 300 \
  --visualizer headless --trace runs/fsm-strike-16.npz
```

Trace 记录期望动作及五步调度后实际生效的动作。编号 `-1` 表示由 HLC 输出 latent，其他编号对应原版 FSM 动作清单的零起始索引。Location 以抵达目标并满足原版速度阈值计成功，Strike 按靶体朝上的分量低于 0.2 计成功。

### Block 和 Strike 任务回放

两份冒烟策略使用 OvPhysX 任务场景的原生重置与实时物体观测。HLC 每五个低层步刷新 latent，遇环境自动重置时立即刷新。权重用于验证部署链路。

```bash
uv run --no-sync python scripts/play.py --profile playback/block-local-00000002.yaml \
  --hierarchical --visualizer headless --num-envs 4 --steps 120 --trace runs/block-replay.npz
uv run --no-sync python scripts/play.py --profile playback/strike-local-00000002.yaml \
  --hierarchical --visualizer headless --num-envs 4 --steps 120 --trace runs/strike-replay.npz
```

## MuJoCo

将 MuJoCo 依赖装入 `playback/.deps`，使用单独进程运行。该进程用 CPU 推理。

```bash
uv pip install --target playback/.deps --python .venv/bin/python -r playback/requirements.txt
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py --profile playback/local-00000050.yaml --viewer
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py --profile playback/pretrained.yaml --hierarchical --viewer
```

两个入口都支持 `--steps`、`--checkpoint` 和 `--trace`。Trace 记录每个控制步执行前的身体姿态、关节位置、观测、latent、动作和 PD 目标。配置中 `motion_id` 与 `motion_time` 选择初始状态和 LLC 的技能，`heading_deg` 和 `style` 用于高层方向跟踪。MuJoCo 使用原资产几何和三轴球铰坐标，球铰限位和接触求解存在后端差异。

4090 正式训练第 50 轮权重已用两种引擎各回放 90 步。两侧 trace 均为有限值，首帧各刚体位置最大差异 0.32 µm，首帧动作分量最大差异 7.95e-7。OvPhysX 和 MuJoCo 分别触发 1 次和 2 次回合结束。传回本地的部署文件与远端导出文件的 SHA-256 一致。

```bash
uv run --no-sync python scripts/play.py --profile playback/4090-00000050.yaml --visualizer viser
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py --profile playback/4090-00000050.yaml --viewer
```

第 500 轮正式 LLC 同样通过两端各 90 步的有限值回放。两侧首帧刚体位置最大分量差为 0.32 µm，首步动作最大分量差为 `1.18e-6`。用 `playback/4090-00000500.yaml` 替换上面两条命令的配置路径即可加载这份权重。

当前正式训练的首份 LLC 权重由 `playback/4090-amp-guard-00000050.yaml` 加载，两个入口各通过 90 步回放。[第 50 轮验收](../AAAMigration/training_4090_todos.md#amp-归一化审计)

第 150 轮也通过两端各 90 步回放，所有 trace 数值有限。符号对齐后，首帧刚体四元数最大 L2 差为 `2.97e-7`，首步动作最大分量差为 `9.46e-7`。

```bash
uv run --no-sync python scripts/play.py --profile playback/4090-amp-guard-00000150.yaml --visualizer viser
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py --profile playback/4090-amp-guard-00000150.yaml --viewer
```

修复版 LLC 第 500 轮在 OvPhysX 与 MuJoCo 各完成 90 步 headless 回放，两侧 trace 均为有限值，且都未触发自动重置。首帧刚体位置最大分量差为 0.32 µm，四元数符号对齐后最大 L2 差为 `2.97e-7`，首步动作最大分量差为 `1.46e-6`。对照结果见本机 `runs/amp-physics-guard/epoch500/playback-comparison.json`。

```bash
profile=playback/4090-amp-guard-00000150.yaml
checkpoint=playback/checkpoints/llc_guard_4090_00000500.pth
uv run --no-sync python scripts/play.py --profile "$profile" --checkpoint "$checkpoint" --visualizer headless --steps 90
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py --profile "$profile" --checkpoint "$checkpoint" --steps 90
```

## 导出其他训练轮次

```bash
uv run --no-sync python scripts/export_playback.py \
  runs/llc_smoke_128/nn/Humanoid_00000050.pth playback/checkpoints/llc_00000050.pth
```

导出文件保留网络和归一化参数，完整训练 checkpoint 另含 optimizer。第 50 轮完整文件 211.4 MiB，部署文件 78.1 MiB。原版模型权重所在路径见配置文件。

## 数字人 ONNX 导出

从项目根目录运行。以下命令使用原版发布的 LLC 和 HLC。传入 `--checkpoint` 可改用复现的低层权重。单独导出低层时省略 `--hierarchical`。

```bash
uv pip install --target playback/.deps/onnx --python .venv/bin/python -r playback/requirements-onnx.txt
PYTHONPATH=playback/.deps/onnx .venv/bin/python scripts/export_onnx.py \
  --profile playback/pretrained.yaml --hierarchical --output runs/onnx-export/published
```

| 模型 | FP32 输入 | FP32 输出 |
| --- | --- | --- |
| `encoder.onnx` | `history` [批量, 8400]，按最近帧优先展开 60 帧 × 140 维 AMP 观测 | `latent` [批量, 64] |
| `llc.onnx` | `observation` [批量, 253] 与 `latent` [批量, 64] | `action` [批量, 31] |
| `hlc.onnx` | 精度训练的 `observation` [批量, 256]，含 253 维本体观测及 3 维任务观测 | `latent` [批量, 64] |

ONNX 图已包含权重中的输入归一化。有 HLC 时，每五个低层控制步更新一次 latent，并在回合重置后重新计算；低层在 30 Hz 下用最近的 latent 和当前观测计算动作。用 `metadata.json` 的关节顺序以及 `pd_offset_rad + pd_scale_rad * action` 还原 PD 目标。

导出时用 ONNX Runtime CPU 核对批量 1 和 16，并记录输入输出维度、权重哈希和数值误差。用原版 HLC/LLC 和第 200 轮复现 LLC 在 OvPhysX、MuJoCo 各采集 90 步后，将观测送入导出的推理链路。动作最大绝对误差为 `7.45e-7`，PD 目标最大绝对误差为 `1.91e-6 rad`。原版模型在本机单线程 CPU 的批量 1 推理中位数为 Encoder 0.79 ms、LLC 0.08 ms、HLC 0.03 ms，耗时只含 ONNX Runtime 调用。逐步对照摘要位于本机 `runs/onnx-export/playback-parity.json`。

在 MuJoCo 中直接加载这套 ONNX 权重做闭环回放。回放 YAML 提供资产、动作参考和任务设置，策略权重及高层采样间隔从 ONNX 目录读取。加 `--viewer` 可打开回放窗口。

```bash
PYTHONPATH=playback/.deps:playback/.deps/onnx .venv/bin/python scripts/sim2sim.py \
  --profile playback/pretrained.yaml --onnx-bundle runs/onnx-export/published \
  --hierarchical --steps 90 --trace runs/onnx-export/closed-loop-published.npz
```

去掉 `--hierarchical` 可用 ONNX Encoder 从参考轨迹生成低层 latent，同样支持 YAML 中的 `latent_transition`。原版高低层、第 200 轮复现 LLC 和线性插值三种模式各跑 90 步，所有回放数值有限。原版高低层与 PyTorch 的首步动作最大分量差为 `2.24e-7`，90 步内分别触发了 1 次和 2 次回合结束。单独集成时可导入 `calm_isaaclab.deployment.onnx_policy.OnnxCalmPolicy`，它只依赖 NumPy 和 ONNX Runtime。闭环记录位于 `runs/onnx-export/closed-loop-comparison.json`。

`heading-local-00000003.yaml` 的 `heading_deg`、`facing_deg` 与 `speed` 共同控制移动和朝向。同一配置可以通过两个入口加载。

```bash
uv run --no-sync python scripts/export_playback.py \
  runs/hlc_heading_local_check/nn/Humanoid.pth playback/checkpoints/hlc_heading_00000003.pth
uv run --no-sync python scripts/play.py --visualizer headless \
  --profile playback/heading-local-00000003.yaml --hierarchical --steps 30
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py \
  --profile playback/heading-local-00000003.yaml --hierarchical --steps 30
```

使用 `reach-local-00000002.yaml` 或 `location-local-00000002.yaml` 可从相同入口回放位置任务。`target_position` 使用各环境的局部坐标，`reach` 填 `[x, y, z]`，`location` 填 `[x, y]`。两份回放配置在本机分别通过 OvPhysX 和 MuJoCo 的 30 步闭环检查。

## 本地实测

第 1,500 轮 LLC 从走路 01 的首帧开始，在 OvPhysX 和 MuJoCo 各完成 90 步回放。两边首帧的 17 个刚体与原始轨迹之间，最大旋转误差约为 0.067°，位置误差约为 0.434 mm。首步动作的最大分量差为 `1.91e-6`。两边均无自动重置，报告和截图位于本机 `runs/amp-physics-guard/epoch1500/`。

第 1,600 轮沿用同一初态，两边各完成 90 步且均无自动重置。首帧刚体旋转最大误差约为 0.067°，首步动作最大分量差为 `1.76e-6`。逐步记录和离屏截图位于本机 `runs/amp-physics-guard/epoch1600/`。

第 1,700 轮从同一轨迹首帧出发，OvPhysX 与 MuJoCo 各完成 90 步且均无自动重置。首帧刚体旋转最大误差约为 0.067°，首步动作最大分量差为 `1.33e-6`。逐步记录和离屏截图位于本机 `runs/amp-physics-guard/epoch1700/`。

第 1,800 轮以走路 01 首帧起步，两端各完成 90 步，均无自动重置。两端的 17 个刚体与原动作首帧的最大旋转误差均约为 0.067°，最大位置误差均约为 0.434 mm。首步动作最大分量差为 `1.67e-6`。报告与离屏截图位于本机 `runs/amp-physics-guard/epoch1800/`。

```bash
uv run --no-sync python scripts/play.py --profile playback/4090-amp-guard-00002000.yaml --visualizer headless --steps 90
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py --profile playback/4090-amp-guard-00002000.yaml --steps 90
```

上面的第 2,000 轮在两端各完成 90 步，均无回合结束。对照走路 01 的原始首帧，根旋转误差约 0.040°，17 个刚体的最大旋转和位置误差约为 0.067° 和 0.434 mm。首步动作最大分量差为 `1.58e-6`。机器可读报告与离屏截图分别位于本机 `runs/amp-physics-guard/epoch2000/replay-comparison.json` 和 `headless-walk-comparison.png`。

换用 `4090-amp-guard-00002050.yaml`，两端同样各完成 90 步且无回合结束。首帧的源轨迹对照误差相同，首步动作最大分量差为 `1.76e-6`。报告与离屏截图位于本机 `runs/amp-physics-guard/epoch2050/`。

第 2,200 轮的走路回放在两端各完成 90 步，数值均有限且无回合结束。首帧相对原始动作的 17 个刚体最大旋转误差为 0.0671°，首步策略动作最大分量差为 `1.68e-6`。截图和报告位于本机 `runs/amp-physics-guard/epoch2200/`。[走路回放配置](4090-amp-guard-00002200.yaml)

第 2,300 轮的两端走路回放也各完成 90 步，数值均有限且无回合结束。首帧最大旋转误差为 0.0671°，首步策略动作最大分量差为 `1.74e-6`。离屏截图和报告位于本机 `runs/amp-physics-guard/epoch2300/`。[走路回放配置](4090-amp-guard-00002300.yaml)

第 2,350 轮用同一走路参考在 `play.py` 和 `sim2sim.py` 各运行 90 步，数值均有限且无回合结束。首帧相对原始动作的最大刚体旋转误差为 0.0671°，两个入口的首步动作最大分量差为 `1.51e-6`。离屏截图和逐项报告位于本机 `runs/amp-physics-guard/epoch2350/`。[走路回放配置](4090-amp-guard-00002350.yaml)

第 2,400 轮走路回放在两端各执行 90 步，无回合结束。首帧最大刚体旋转误差为 0.0671°，首步动作最大分量差为 `2.10e-6`。参考 HLC 第 900 轮也在两端各执行 90 步，OvPhysX 无回合结束，MuJoCo 结束 1 次并在下一步更新 latent。两端均每五个低层步更新一次，间隔内保持 latent。[LLC 回放配置](4090-amp-guard-00002400.yaml) · [参考 HLC 回放配置](4090-published-llc-hlc900.yaml)

第 2,450 轮的 OvPhysX 和 MuJoCo 走路回放各完成 90 步，期间无回合结束。首帧最大刚体旋转误差为 0.0671°，首步动作最大分量差为 `2.07e-6`。离屏截图与对照位于本机 `runs/amp-physics-guard/epoch2450/`。[LLC 回放配置](4090-amp-guard-00002450.yaml)

参考 HLC 第 950 轮配套发布版 LLC，在 OvPhysX 和 MuJoCo 各回放 90 步。OvPhysX 无回合结束且执行 18 次高层更新，MuJoCo 结束 1 次并执行 19 次高层更新。逐步核实每五个低层步和每次重置后首步更新，其他步保持 latent。[参考 HLC 回放配置](4090-published-llc-hlc950.yaml)

第 2,500 轮 LLC、参考 HLC 第 1,000 轮分别在 OvPhysX 和 MuJoCo 各回放 90 步。LLC 回放均无回合结束，首帧最大刚体旋转误差 0.0671°，首步动作最大分量差为 `2.01e-6`。HLC 回放在 OvPhysX 和 MuJoCo 分别结束 0、2 次，逐步核实五步更新与重置后首步更新。报告和离屏截图位于本机 `runs/amp-physics-guard/epoch2500/`，高层记录位于 `runs/hlc-published-reference/epoch1000/`。[LLC 回放配置](4090-amp-guard-00002500.yaml) · [参考 HLC 回放配置](4090-published-llc-hlc1000.yaml)

`4090-llc1400-hlc50.yaml` 加载配套的复现高低层权重。加 `--hierarchical` 运行，OvPhysX、MuJoCo PyTorch 和 MuJoCo ONNX 各完成 90 个 LLC 控制步，各在第 0、5、…、85 步更新 HLC latent。更新之间 latent 逐元素相同，三个回放均无自动重置，跨后端首步动作最大分量差小于 `3.0e-6`。ONNX 权重和逐步对照位于本机 `runs/amp-physics-guard/epoch1400/hlc-preflight/reproduced/`。

`4090-published-llc-hlc100.yaml` 加 `--hierarchical` 后在 OvPhysX 与 MuJoCo PyTorch 各完成 90 个 LLC 控制步，分别更新 HLC latent 18 次，均无自动重置。首步动作的最大分量差为 `4.64e-6`。训练和回放报告位于本机 `runs/hlc-published-reference/epoch100/`。

`4090-published-llc-hlc400.yaml` 在 OvPhysX、MuJoCo PyTorch 和 MuJoCo ONNX 各执行 90 步。OvPhysX 完成同一回合，MuJoCo 的 PyTorch 与 ONNX 分别发生 1 次和 2 次自动重置。三路均验证每 5 步及重置后首步更新 latent，更新之间保持同一 latent。把两端 PyTorch 的真实回放输入直接送给 ONNX，LLC 动作和 HLC latent 最大分量误差分别为 `5.37e-7` 和 `1.63e-7`。配置与同输入对照可用于回放验收，MuJoCo 闭环稳定性仍需分场景验证。记录和 ONNX 包位于本机 `runs/hlc-published-reference/epoch400/`。

`4090-published-llc-hlc500.yaml` 三路也各执行 90 步并核对五步调度。OvPhysX 无回合结束，MuJoCo 的 PyTorch 与 ONNX 均在第 32、56、80 步结束当前回合。使用两端各自的真实回放输入时，ONNX 的动作与 latent 最大分量差分别为 `4.77e-7` 与 `1.64e-7`。记录和 ONNX 包位于本机 `runs/hlc-published-reference/epoch500/`。

第 700 轮的参考 HLC 和发布 LLC 在 OvPhysX、MuJoCo PyTorch 各执行 90 个 LLC 步，分别更新 18、19 次 latent，回合结束分别为 0、1 次。两边均验证每 5 步更新、重置后首步更新及其余步保持 latent，首步动作最大分量差为 `3.16e-6`。报告位于本机 `runs/hlc-published-reference/epoch700/`。[高低层回放配置](4090-published-llc-hlc700.yaml)

`4090-llc1400-hlc100.yaml` 以同样的参数运行，两个后端各执行 90 步、更新 18 次 latent，均无自动重置。首步动作最大分量差为 `2.67e-6`。回放记录位于本机 `runs/amp-physics-guard/epoch1400/hlc-preflight/reproduced/epoch100/`。

`4090-llc1400-hlc150.yaml` 同样在两种后端各执行 90 步、更新 18 次 latent，均无自动重置。首步动作最大分量差为 `2.30e-6`。回放记录位于本机 `runs/amp-physics-guard/epoch1400/hlc-preflight/reproduced/epoch150/`。

```bash
profile=playback/4090-amp-guard-00001500.yaml
uv run --no-sync python scripts/play.py --profile "$profile" --visualizer headless --steps 90
PYTHONPATH=playback/.deps uv run --no-sync python scripts/sim2sim.py --profile "$profile" --steps 90
```

第 50 轮 LLC 同一走路片段起步，两种引擎都完成 30 个控制步。纯推理初始状态误差最大为身体位置 0.32 µm、关节位置 0.12 µrad、观测分量 5.7e-7、动作分量 5.7e-7。之后两种引擎的轨迹及回合终止出现分叉。原版 LLC/HLC 组合也各执行了 30 步，核对到每 5 个 LLC 步刷新一次单位 latent，遇回合重置时立即刷新。

### 四元数对照

原版 CALM 的 Poselib 轨迹、Isaac Gym 和 Isaac Lab 3.0 的状态使用 `xyzw`。下列命令以原版左转 90° 轨迹驱动 OvPhysX，在写入姿态后读取实际刚体状态。对照脚本独立从原始数据插值并计算骨架位姿，再将两者用同一相机离屏渲染。

```bash
motion=calm/data/motions/reallusion_sword_shield/RL_Avatar_TurnLeft90_Motion.npy
humanoid=calm/data/cfg/humanoid_calm_sword_shield_getup.yaml
uv run --no-sync python scripts/play.py --visualizer headless \
  --motion "$motion" --humanoid "$humanoid" --steps 60 \
  --trace playback/verification/turn-left-ovphysx.npz
MUJOCO_GL=egl PYTHONPATH=playback/.deps uv run --no-sync python scripts/check_playback_quaternions.py \
  --motion "$motion" --humanoid "$humanoid" --trace playback/verification/turn-left-ovphysx.npz \
  --output playback/verification/quaternion-check.png
```

左转片段覆盖 49 帧、17 个刚体，根节点与各刚体的最大旋转误差分别为 0.000022° 和 0.059°，最大位置误差为 0.759 mm。训练清单的 87 条动作每条抽取 5 帧，共 435 帧，最大刚体旋转偏差为 0.110°，最大位置偏差为 1.30 mm。另用原版 LLC 训练环境执行 64 个重置槽位，包含 27 个来自 18 条动作的参考重置。在这些参考重置中，最大刚体旋转误差为 0.070°，最大刚体位置误差为 0.601 mm。训练 reset 的 policy 和 AMP 观测均为有限值。

[轨迹截图对照](verification/quaternion-check.png) · [轨迹误差报告](verification/quaternion-check.json) · [87 条动作逐条误差](verification/dataset-quaternion-check.json) · [训练重置与第 50 轮回放报告](verification/training-quaternion-check.json) · [第 50 轮策略回放截图](verification/llc-00000050-headless.png)
