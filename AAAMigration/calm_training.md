# CALM 高层任务训练

高层使用原版 HRL PPO，训练期间加载并冻结 LLC 的 actor、encoder、判别器和归一化状态。每个 6 Hz 的 HLC 动作裁剪并归一化为 64 维 latent，连续保持 5 个 30 Hz 的 LLC 步。每个 LLC 步从最新的 253 维数字人观测输出 31 个 PD 动作。超时时用自动重置前的末帧计算下一状态价值，并阻止已结束回合从后续子步获得奖励。

风格奖励沿用原版 HRL 的输入与时序。用裁剪前的 HLC 采样动作与最后一个有效 LLC 步的风格参考计算余弦相似度，终止步用自动重置前的目标。位置或速度奖励仍按每个有效 LLC 步累加。定时换风格和自动重置的回归测试覆盖同一 HLC 决策内同时发生两种事件的情况。[回归测试](../tests/digital_human/test_heading.py)

| `--task` | 原版任务 | HLC 观测 | PPO 配置 |
| --- | --- | ---: | --- |
| `heading-conditioned` | `HumanoidHeadingConditioned` | 256，含局部前进方向和风格编号 | `hrl_humanoid_style_control.yaml` |
| `heading` | `HumanoidHeading` | 258，含局部前进方向、目标速度、局部朝向 | `hrl_humanoid.yaml` |
| `reach` | `HumanoidReach` | 256，含朝向坐标下的环境内三维目标位置 | `hrl_humanoid.yaml` |
| `location` | `HumanoidLocation` | 255，含朝向坐标下相对角色根节点的二维目标位移 | `hrl_humanoid.yaml` |

`heading` 从原版场景 YAML 读取重采样区间及目标速度范围，使用 `RL_Avatar_Idle_Ready_Motion.npy` 作为默认参考。任务奖励沿用原版移动与朝向奖励，权重为 0.7 和 0.3。原版 `hrl_humanoid.yaml` 的判别和风格项权重均为 0。

`reach` 在每个环境内采样固定三维目标，以原版 `reachBodyName` 选定的刚体位置计算距离奖励。`location` 以角色当前根节点为中心采样二维目标，保留原版的位置、速度和朝向奖励以及近距离阈值。两者沿用各自原版 YAML 的目标刷新周期，默认参考动作与 `heading` 相同。

## 本地训练和续跑

```bash
uv run --no-sync python -u scripts/train.py --level hlc --task heading \
  --llc-checkpoint playback/checkpoints/llc_00000050.pth \
  --num-envs 8 --minibatch-size 256 --max-iterations 3 --name hlc_heading_local_check
```

加上 `--resume runs/hlc_heading_local_check/nn/Humanoid.pth` 并设置更大的 `--max-iterations` 后，会从已保存的轮次继续。生产训练用经过技能评估的 LLC checkpoint。原版 HLC 配置是 4096 个环境和 10000 次迭代。

本机 `heading` 从第 50 轮 LLC 起步完成 3 轮，随后从 HLC 第 3 轮续到第 4 轮。`heading-conditioned` 完成回归试跑。两个任务试跑的 `invalid` 计数均为 0。`heading` 第 3 轮 checkpoint 经导出后在 OvPhysX 与 MuJoCo 各完成 30 步闭环回放。两者首步的 HLC latent、LLC 动作最大分量差分别为 `4.99e-7`、`5.03e-8`，回放后续各自推进物理状态。冒烟结果用于验证训练和部署入口。

`reach` 和 `location` 各使用 8 个环境完成 2 轮 HLC 冒烟训练，`invalid` 计数均为 0。两个第 2 轮 checkpoint 已导出，两种物理后端各运行 30 步闭环回放。两个任务的跨后端首步 LLC 动作最大分量差均为 `4.10e-8`。

[回放配置与命令](../playback/README.md) · [Heading 回归测试](../tests/digital_human/test_heading.py) · [位置任务回归测试](../tests/digital_human/test_position_tasks.py)

## 高层风格评估

`evaluate_heading.py` 用原生 `HumanoidHeadingConditioned` 环境运行指定 LLC/HLC。报告按决策开始时的目标风格统计任务、风格和判别奖励，并记录回合结束和非有限物理状态。风格矩阵的三行依次对应 HLC 收到的三个风格编号。每行固定同一角色状态与目标朝向，仅改变风格编号，测量动作与跑步、走路 01、走路 02 的编码相似度。

移动指标用每次 HLC 决策内五个 LLC 步的实际根节点位移计算。报告给出平面速度、朝目标方向的速度分量及移动方向与目标方向的余弦。统计只纳入目标保持且未结束回合的决策，并记录样本数。有限 AMP 特征越界与非有限物理转移各自计数。

```bash
uv run --no-sync python scripts/evaluate_heading.py --num-envs 32 --steps 120 --seed 42 \
  --output runs/hlc-heading-evaluation/target-42.json
```

用 `--llc-checkpoint` 和 `--hlc-checkpoint` 指定复现权重。加上 `--shift-style` 在运行期间将输入风格编号循环加一，环境仍按自己的目标计算任务与风格奖励。

原版发布的 LLC/HLC 分别用种子 42 和 43 运行 32 环境 × 120 次 HLC 决策。每次测试均完成 3,840 次决策和 64 个回合，未出现非有限物理终止。

| 种子 | HLC 风格输入 | 平均任务奖励 | 平均风格奖励 | 提前终止 |
| --- | --- | ---: | ---: | ---: |
| 42 | 目标编号 | 0.683 | 0.554 | 4 |
| 42 | 循环偏移 | 0.647 | 0.649 | 1 |
| 43 | 目标编号 | 0.674 | 0.551 | 4 |
| 43 | 循环偏移 | 0.651 | 0.640 | 4 |

同一状态下给出风格编号 1 时，发布 HLC 的输出对跑步编码的平均相似度为 0.820 和 0.825，高于对两个走路编码的相似度。闭环中使用目标编号时，两个种子的速度与方向综合奖励均更高。后续复现权重用这两类指标分别评估风格匹配和实际运动表现。四份 JSON 位于 `runs/hlc-heading-evaluation/{target,shifted}-{42,43}.json`。

固定原版 HLC，分别接原版 LLC 和修复版第 250、300、350 轮 LLC。每组风格输入合计 7,680 次 HLC 决策。各组均未记录非有限物理转移或 AMP 越界。

| LLC | HLC 风格输入 | 任务奖励 | 平面速度 | 目标方向速度 | 方向余弦 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原版发布 | 目标编号 | 0.679 | 2.749 m/s | 2.463 m/s | 0.833 |
| 原版发布 | 循环偏移 | 0.649 | 2.896 m/s | 2.621 m/s | 0.850 |
| 修复版第 250 轮 | 目标编号 | 0.099 | 0.029 m/s | 0.001 m/s | −0.011 |
| 修复版第 250 轮 | 循环偏移 | 0.101 | 0.029 m/s | 0.001 m/s | 0.018 |
| 修复版第 300 轮 | 目标编号 | 0.112 | 0.196 m/s | −0.001 m/s | 0.015 |
| 修复版第 350 轮 | 目标编号 | 0.112 | 0.129 m/s | 0.003 m/s | 0.003 |

原版 HLC 训练时固定原版 LLC，直接接入复现 LLC 会同时测到技能成熟度和 latent 坐标不匹配。补充试验从同一默认站姿出发，用每个 LLC 自己的 encoder 分别编码跑步和两条走路参考。每条选前 60% 时长内等距的 8 个起点，保持 latent 90 步。第 250 轮三种参考的平面速度中位数为 0.046、0.058、0.055 m/s，原版分别为 1.680、0.700、0.053 m/s。第 250 轮在这个条件下仍主要维持站姿，正式 HLC 等后续 LLC 的技能评估。

用相同站姿和参考起点复测第 300 轮，三种参考的平面速度中位数为 0.057、0.062、0.063 m/s。逐种子结果和补充试验命令位于本机 `runs/hlc-heading-evaluation/` 下的 `closed-loop-*.json` 和 `reference_skill_from_standing*.py`。

第 350 轮同条件完成全部 24 条 90 步 rollout。三种参考的平面速度中位数为 0.052、0.053、0.064 m/s，向前速度中位数分别为 −0.046、−0.053、−0.053 m/s。正式 HLC 仍待低层从站姿稳定执行移动技能。逐项结果位于 `runs/hlc-heading-evaluation/reference-skill-from-standing-epoch350.json`。

第 400 轮再次跑满 24 条 rollout。三种参考的平面速度中位数为 0.046、0.043、0.064 m/s，向前速度中位数为 −0.040、−0.044、−0.053 m/s。逐项结果位于 `runs/hlc-heading-evaluation/standing-cli-epoch400.json`。

第 500 轮跑满全部 24 条 rollout。三种参考的向前速度中位数为 −0.031、−0.040、−0.048 m/s。逐项结果位于 `runs/amp-physics-guard/epoch500/standing.json`。

第 550 轮跑满全部 24 条 rollout。三种参考的向前速度中位数为 −0.029、−0.042、−0.048 m/s。逐项结果位于 `runs/amp-physics-guard/epoch550/standing.json`。

使用相同的发布 HLC，分别在两个种子上重测原版 LLC 和复现 LLC 第 1,200 轮。每组 32 环境、120 次高层决策，累计 7,680 次决策。诊断组用 70 条原版轨迹的成对编码拟合正交变换，将发布 HLC 的 latent 转到复现 LLC 容易识别的坐标。拟合后成对编码平均余弦为 0.785，未参与拟合的 14 条轨迹为 0.265，三个高层风格命令对应的保留轨迹为 0.211。

| LLC 与发布 HLC 的连接 | 任务奖励 | 平面速度 | 目标方向速度 | 提前终止 |
| --- | ---: | ---: | ---: | ---: |
| 发布 LLC | 0.679 | 2.749 m/s | 2.463 m/s | 8 |
| 第 1,200 轮 LLC 直接连接 | 0.094 | 0.042 m/s | −0.003 m/s | 0 |
| 第 1,200 轮 LLC 加正交变换 | 0.114 | 0.339 m/s | 0.002 m/s | 22 |

变换增加了角色移动量，目标方向的进展仍接近零。三组均无非有限物理转移或 AMP 越界。变换只用于本地评估，正式 HLC 仍等待复现 LLC 的技能验收。拟合脚本、留出名单和两种子结果位于 `runs/amp-physics-guard/standing-yaw/`。

用同样的 32 环境、120 次高层决策及两个种子复测第 1,500 轮 LLC，直接连接发布 HLC 后的目标方向速度为 0.002 m/s，平面速度为 0.069 m/s。两次均记录 0 次非有限转移和 AMP 越界。逐种子报告位于本机 `runs/amp-physics-guard/standing-yaw/epoch1500-hlc-direct-{42,43}.json`。

在 4090 上分别冻结原版发布 LLC 和复现第 1,400 轮 LLC，从头训练两个对应的 `HumanoidHeadingConditioned` HLC。每组以 4,096 个环境训练 50 轮，累计采样 6,553,600 条高层转移，均通过 checkpoint 与 TensorBoard 有限值检查。冻结第 1,400 轮 LLC 的 HLC 在两种子评估中的平均目标方向速度为 0.118 m/s，使用发布 LLC 的 HLC 为 0.291 m/s。每份 HLC 评估 7,680 次决策，均无非有限物理转移或 AMP 越界。训练评估使用与各 HLC 配套的 LLC。[远端训练记录](training_4090_todos.md#hlc-规模预检)

使用 `evaluate.py --from-standing` 可以复测这三条参考。去掉 `--checkpoint` 会使用发布的 LLC。每条参考取前 60% 时长内 8 个等距起点编码 latent。角色从同一默认站姿开始，在整段测试中保持 latent。报告记录跑满的回放次数和各参考沿世界坐标 +X 的速度中位数。

```bash
uv run --no-sync python scripts/evaluate.py --from-standing 0 1 2 \
  --motion calm/data/motions/reallusion_sword_shield/dataset_reallusion_sword_shield_fsm_movements.yaml \
  --checkpoint playback/checkpoints/llc_guard_4090_00000500.pth \
  --output runs/amp-physics-guard/epoch500/standing.json
```

`--keep-checkpoints N` 在周期保存及最后一轮生成带轮次的权重，保留最近 N 份，并更新用于续训的 `nn/Humanoid.pth`。直接使用原版参数时，编号权重由训练 YAML 的 `save_intermediate` 决定。

## TensorBoard 与 Weights & Biases

LLC、HLC 和 AMP 的训练指标默认写入 `<output>/<name>/summaries/`，现有 TensorBoard 启动方式适用于三者。在对应的训练命令上加 `--track`，W&B 会录制同一份 TensorBoard 指标，并附上环境数、horizon、minibatch、种子和设备等训练参数。默认离线，记录保存在 `<output>/wandb/offline-run-*/`。

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True uv run --no-sync python -u scripts/train.py \
  --level llc --num-envs 128 --minibatch-size 4096 --max-iterations 2 --low-memory \
  --output runs/wandb-offline-check --name llc --track
```

`--wandb-project-name` 默认为原版的 `amp_training`。`--wandb-run-name` 可覆盖 W&B 上显示的名字。`--track --wandb-mode online` 使用已配置的 W&B 登录信息同步指标。继续训练时，`--resume` 恢复 CALM checkpoint，W&B 会记录一次新的训练运行。[W&B 的 TensorBoard 集成](https://forge.coreweave.com/wandb/wandb_fc/articles/reports/Visualize-Models-in-TensorBoard-with-Weights-and-Biases--Vmlldzo1NDI3ODYy)

本地离线测试中，LLC、HLC、AMP 各完成两轮，HLC 另从第 2 轮恢复到第 3 轮。W&B 归档中分别核对了 35、29、34 组标量，续跑核对了 23 组，数值全部与对应的 TensorBoard 事件一致。同种子的 LLC 开关对照中，模型、优化器和三个归一化状态逐元素一致。记录保存在本机 `runs/wandb-offline-check/`。
