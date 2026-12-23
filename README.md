# CALM on Isaac Lab 3.0 + OvPhysX

本项目将 NVlabs CALM 的数字人训练、回放和任务推理迁移到 Isaac Lab 3.0，采用原生 `DirectRLEnv` 和 OvPhysX。低层沿用 CALM 的 Encoder、Actor、判别器和原版 checkpoint 格式，高层以 6 Hz 下发 64 维 latent，低层以 30 Hz 输出关节动作。[CALM 论文与项目](https://research.nvidia.com/labs/par/calm/) · [NVlabs 原版仓库](https://github.com/NVlabs/CALM)

## Isaac Lab 3.0 / OvPhysX 回放对比

左侧为 NVlabs 发布版 LLC，右侧为 4090 复现 LLC 第 3,250 轮。两边使用第 1,200 轮参考 HLC、相同初态和 0° 方向指令，依次执行 `Walk 01` 和 `Run` 各 6 秒。画面来自 OvPhysX headless 回放的刚体状态。

![同一个 HLC 调度 NVlabs LLC 与 4090 复现 LLC 的并排回放](images/calm-llc-comparison.gif)

[原视频（MP4，30 FPS）](images/calm-llc-comparison.mp4) · [本地验收与实测](AAAMigration/v1_evaluation.md)

## 安装与数据

按 Linux x86-64 环境说明准备同级的 Isaac Lab 3.0 checkout，并用 `uv.lock` 安装 Python 3.12 和 OvPhysX 依赖。[详细安装步骤](AAAMigration/environment_setup.md)

在仓库根目录拉取发布权重，并从固定的 NVlabs 提交恢复原始动作数据。动作清单和 Reallusion 来源说明随仓库保留。

```bash
git lfs pull
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/NVlabs/CALM.git ../NVlabs-CALM
git -C ../NVlabs-CALM archive 4f6bdb9d6536d3075b83bcfc8e066c331700faa0 calm/data/motions \
  | tar --extract --exclude='.DS_Store' --directory=.
```

[原版动作清单与用法](AAAMigration/motion_data.md) · [Reallusion 数据来源](calm/data/motions/reallusion_sword_shield/README.txt)

## 回放与任务推理

```bash
uv run --no-sync python scripts/play.py --interactive --task HumanoidHeadingConditioned
```

打开本地 Viser 后，可独立选择 HLC 和 LLC 并对当前场景热切换。关闭 HLC 可直接选技能。面板显示实际速度、参考动作速度和下发给 LLC 的 latent。[Viser](http://127.0.0.1:8080/) · [Headless、任务和 MuJoCo 部署回放](playback/README.md)

| 回放配置 | LLC | HLC |
| --- | --- | --- |
| [原版预设](playback/pretrained.yaml) | NVlabs 发布版 | NVlabs 发布版 |
| [参考 HLC 1200](playback/4090-published-llc-hlc1200.yaml) | NVlabs 发布版 | 4090 参考第 1,200 轮 |
| [复现 LLC 3250](playback/4090-amp-guard-00003250-full.yaml) | 4090 第 3,250 轮 | — |
| [默认直控](playback/4090-amp-guard-00002500-full.yaml) | 4090 第 2,500 轮 | — |
| [复现配对](playback/4090-llc1400-hlc150.yaml) | 4090 第 1,400 轮 | 冻结该 LLC 训练的第 150 轮 |

发布还包括 Heading、Location、Reach、Strike 和 Block 的冒烟权重，Location FSM 和 Strike FSM 使用原版配对。第 3,250 轮 LLC 用于回放与跨配对诊断，评估结果见迁移文档。

## 训练

数字人 LLC 冒烟训练及冻结原版 LLC 的 HLC 冒烟训练可用以下命令启动。

```bash
uv run --no-sync python scripts/train.py --level llc \
  --num-envs 128 --minibatch-size 4096 --max-iterations 2 --low-memory
uv run --no-sync python scripts/train.py --level hlc --task heading-conditioned \
  --llc-checkpoint calm/data/models/calm_llc_reallusion_sword_shield.pth \
  --num-envs 128 --minibatch-size 4096 --max-iterations 2 --low-memory
```

[LLC、HLC 与 AMP 训练和指标](AAAMigration/calm_training.md) · [4090 训练记录](AAAMigration/training_4090_todos.md) · [迁移文档索引](AAAMigration/README.md)

## 许可

项目沿用 NVlabs CALM 的 NVIDIA License，适用于非商业研究或评估。原版 CALM 基于 Adversarial Skill Embeddings。[许可原文](License.txt) · [ASE 项目](https://github.com/nv-tlabs/ASE)
